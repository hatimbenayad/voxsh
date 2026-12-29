use crate::config::{self, Config};
use crate::model;
use crate::stt::{CandleWhisperEngine, SttEngine, TranscriptResult};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Hard ceiling on framed PCM payload (~120s of 16 kHz f32 mono = ~7.6 MB; 32 MB is ample).
const MAX_PCM_BYTES: usize = 32 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonState {
    pub pid: u32,
    pub port: u16,
    pub token: String,
    pub model: String,
    pub backend: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum DaemonOp {
    Ping,
    Transcribe,
    Shutdown,
}

#[derive(Debug, Serialize, Deserialize)]
struct DaemonRequest {
    token: String,
    op: DaemonOp,
    initial_prompt: Option<String>,
    num_samples: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct DaemonResponse {
    ok: bool,
    text: Option<String>,
    inference_ms: u128,
    backend: Option<String>,
    model: Option<String>,
    error: Option<String>,
}

/// Path to the local daemon runtime descriptor (`<data_local_dir>/daemon.json`).
pub fn daemon_state_path() -> Result<PathBuf> {
    let models_dir = config::models_dir()?;
    let base = models_dir
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or(models_dir);
    Ok(base.join("daemon.json"))
}

struct StateFileGuard {
    path: PathBuf,
    expected_pid: u32,
}

impl Drop for StateFileGuard {
    fn drop(&mut self) {
        if let Ok(raw) = fs::read_to_string(&self.path) {
            if let Ok(state) = serde_json::from_str::<DaemonState>(&raw) {
                if state.pid == self.expected_pid {
                    let _ = fs::remove_file(&self.path);
                }
            }
        }
    }
}

/// Start the warm local STT daemon bound strictly to `127.0.0.1`.
///
/// Keeps the selected Candle Whisper model resident in RAM so `voxsh listen`
/// invocations skip GGUF/safetensors disk load overhead.
pub fn run_daemon(
    cfg: &Config,
    model_override: Option<&str>,
    idle_secs: Option<u64>,
) -> Result<()> {
    let alias = model_override.unwrap_or(&cfg.model.name);
    let spec = model::find_model(alias)?;
    let paths = model::resolve_model_paths(spec)?;

    if !paths.exists_all() {
        bail!(
            "local model '{}' is not installed (expected in {}). Run `voxsh init --model {}` first.",
            spec.alias,
            paths.dir.display(),
            spec.alias
        );
    }

    eprintln!(
        "[voxsh daemon] loading '{}' into memory...",
        spec.display_name
    );
    let load_start = Instant::now();
    let mut engine = CandleWhisperEngine::load(
        &paths,
        &cfg.model.language,
        cfg.model.threads,
        cfg.model.adaptive_window,
    )?;
    let load_ms = load_start.elapsed().as_millis();

    let listener =
        TcpListener::bind("127.0.0.1:0").context("failed to bind loopback daemon socket")?;
    listener
        .set_nonblocking(true)
        .context("failed to configure non-blocking daemon listener")?;

    let port = listener.local_addr()?.port();
    let pid = std::process::id();
    let token = generate_session_token(pid, port);
    let state = DaemonState {
        pid,
        port,
        token: token.clone(),
        model: spec.alias.to_string(),
        backend: engine.backend_name().to_string(),
    };

    let state_path = daemon_state_path()?;
    write_state_file(&state_path, &state)?;
    let _guard = StateFileGuard {
        path: state_path.clone(),
        expected_pid: pid,
    };

    let shutdown_flag = Arc::new(AtomicBool::new(false));
    {
        let flag = Arc::clone(&shutdown_flag);
        let _ = ctrlc::set_handler(move || {
            flag.store(true, Ordering::SeqCst);
        });
    }

    eprintln!(
        "[voxsh daemon] ready in {} ms | model={} | backend={} | loopback=127.0.0.1:{} | pid={}",
        load_ms, state.model, state.backend, port, pid
    );

    let mut last_activity = Instant::now();
    let idle_limit = idle_secs.filter(|&s| s > 0).map(Duration::from_secs);

    while !shutdown_flag.load(Ordering::SeqCst) {
        if let Some(limit) = idle_limit {
            if last_activity.elapsed() >= limit {
                eprintln!("[voxsh daemon] idle timeout reached; shutting down cleanly.");
                break;
            }
        }

        match listener.accept() {
            Ok((mut stream, _peer)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
                last_activity = Instant::now();

                match handle_connection(&mut stream, &token, &state.model, &mut engine) {
                    Ok(should_stop) => {
                        if should_stop {
                            eprintln!("[voxsh daemon] received shutdown request; exiting.");
                            break;
                        }
                    }
                    Err(err) => {
                        eprintln!("[voxsh daemon] client request error: {err}");
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(err) => {
                eprintln!("[voxsh daemon] accept error: {err}");
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }

    Ok(())
}

fn handle_connection<E: SttEngine>(
    stream: &mut TcpStream,
    expected_token: &str,
    model_alias: &str,
    engine: &mut E,
) -> Result<bool> {
    let req: DaemonRequest = read_framed_json(stream, MAX_HEADER_BYTES)?;

    if req.token != expected_token {
        let resp = DaemonResponse {
            ok: false,
            text: None,
            inference_ms: 0,
            backend: None,
            model: None,
            error: Some("unauthorized daemon token".to_string()),
        };
        write_framed_json(stream, &resp)?;
        return Ok(false);
    }

    match req.op {
        DaemonOp::Ping => {
            let resp = DaemonResponse {
                ok: true,
                text: None,
                inference_ms: 0,
                backend: Some(engine.backend_name().to_string()),
                model: Some(model_alias.to_string()),
                error: None,
            };
            write_framed_json(stream, &resp)?;
            Ok(false)
        }
        DaemonOp::Shutdown => {
            let resp = DaemonResponse {
                ok: true,
                text: None,
                inference_ms: 0,
                backend: Some(engine.backend_name().to_string()),
                model: Some(model_alias.to_string()),
                error: None,
            };
            let _ = write_framed_json(stream, &resp);
            Ok(true)
        }
        DaemonOp::Transcribe => {
            let byte_len = req
                .num_samples
                .checked_mul(4)
                .ok_or_else(|| anyhow!("sample length overflow"))?;
            if byte_len > MAX_PCM_BYTES {
                let resp = DaemonResponse {
                    ok: false,
                    text: None,
                    inference_ms: 0,
                    backend: None,
                    model: None,
                    error: Some("audio payload exceeds maximum daemon size".to_string()),
                };
                write_framed_json(stream, &resp)?;
                return Ok(false);
            }

            let mut raw = vec![0u8; byte_len];
            stream.read_exact(&mut raw)?;
            let samples: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();

            match engine.transcribe(&samples, req.initial_prompt.as_deref()) {
                Ok(tr) => {
                    let resp = DaemonResponse {
                        ok: true,
                        text: Some(tr.text),
                        inference_ms: tr.inference_ms,
                        backend: Some(format!("{} [warm daemon]", tr.backend)),
                        model: Some(model_alias.to_string()),
                        error: None,
                    };
                    write_framed_json(stream, &resp)?;
                }
                Err(err) => {
                    let resp = DaemonResponse {
                        ok: false,
                        text: None,
                        inference_ms: 0,
                        backend: None,
                        model: Some(model_alias.to_string()),
                        error: Some(err.to_string()),
                    };
                    write_framed_json(stream, &resp)?;
                }
            }
            Ok(false)
        }
    }
}

/// Attempt to transcribe via an already-running warm local daemon for `model_alias`.
/// Returns `None` if no daemon is running or if it serves a different model.
pub fn try_transcribe_via_daemon(
    model_alias: &str,
    samples_16k: &[f32],
    initial_prompt: Option<&str>,
) -> Option<TranscriptResult> {
    let state = read_state_file().ok()??;
    if !state.model.eq_ignore_ascii_case(model_alias) {
        return None;
    }

    let addr: SocketAddr = format!("127.0.0.1:{}", state.port).parse().ok()?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(250)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

    let req = DaemonRequest {
        token: state.token,
        op: DaemonOp::Transcribe,
        initial_prompt: initial_prompt.map(|s| s.to_string()),
        num_samples: samples_16k.len(),
    };
    write_framed_json(&mut stream, &req).ok()?;

    let mut raw = Vec::with_capacity(samples_16k.len() * 4);
    for &s in samples_16k {
        raw.extend_from_slice(&s.to_le_bytes());
    }
    stream.write_all(&raw).ok()?;
    stream.flush().ok()?;

    let resp: DaemonResponse = read_framed_json(&mut stream, MAX_HEADER_BYTES).ok()?;
    if !resp.ok {
        return None;
    }

    Some(TranscriptResult {
        text: resp.text.unwrap_or_default(),
        inference_ms: resp.inference_ms,
        backend: resp.backend.unwrap_or_else(|| "warm daemon".to_string()),
    })
}

/// Probe whether a healthy local warm daemon is currently running.
pub fn check_daemon_status() -> Option<DaemonState> {
    let state = read_state_file().ok()??;
    let addr: SocketAddr = format!("127.0.0.1:{}", state.port).parse().ok()?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(200)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

    let req = DaemonRequest {
        token: state.token.clone(),
        op: DaemonOp::Ping,
        initial_prompt: None,
        num_samples: 0,
    };
    write_framed_json(&mut stream, &req).ok()?;
    let resp: DaemonResponse = read_framed_json(&mut stream, MAX_HEADER_BYTES).ok()?;
    if resp.ok {
        Some(state)
    } else {
        None
    }
}

/// Request graceful shutdown of a running local daemon.
pub fn stop_daemon() -> Result<bool> {
    let Some(state) = read_state_file()? else {
        return Ok(false);
    };

    let addr: SocketAddr = format!("127.0.0.1:{}", state.port).parse()?;
    let stopped = match TcpStream::connect_timeout(&addr, Duration::from_millis(300)) {
        Ok(mut stream) => {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
            let req = DaemonRequest {
                token: state.token,
                op: DaemonOp::Shutdown,
                initial_prompt: None,
                num_samples: 0,
            };
            let _ = write_framed_json(&mut stream, &req);
            let _: Result<DaemonResponse> = read_framed_json(&mut stream, MAX_HEADER_BYTES);
            true
        }
        Err(_) => {
            // Stale state file from a killed process; clean it up.
            if let Ok(path) = daemon_state_path() {
                let _ = fs::remove_file(path);
            }
            false
        }
    };

    Ok(stopped)
}

/// Spawn a detached background `voxsh daemon` process and wait up to `wait_secs` for it to become ready.
pub fn spawn_background_daemon(
    model_alias: &str,
    idle_secs: Option<u64>,
    wait_secs: u64,
) -> Result<DaemonState> {
    if let Some(existing) = check_daemon_status() {
        if existing.model.eq_ignore_ascii_case(model_alias) {
            return Ok(existing);
        }
        let _ = stop_daemon();
    }

    spawn_detached_process(model_alias, idle_secs)?;

    let deadline = Instant::now() + Duration::from_secs(wait_secs.max(5));
    while Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(120));
        if let Some(st) = check_daemon_status() {
            if st.model.eq_ignore_ascii_case(model_alias) {
                return Ok(st);
            }
        }
    }

    bail!("timed out waiting for background voxsh daemon to load '{model_alias}'")
}

/// Non-blocking fire-and-forget spawn used when `[daemon].auto_start = true`.
pub fn trigger_auto_start_async(model_alias: &str, idle_secs: u64) {
    if check_daemon_status().is_some() {
        return;
    }
    let _ = spawn_detached_process(model_alias, Some(idle_secs));
}

fn spawn_detached_process(model_alias: &str, idle_secs: Option<u64>) -> Result<()> {
    let exe = std::env::current_exe().context("failed to locate current voxsh executable")?;
    let mut cmd = Command::new(exe);
    cmd.arg("daemon")
        .arg("--model")
        .arg(model_alias)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    if let Some(secs) = idle_secs {
        if secs > 0 {
            cmd.arg("--idle-secs").arg(secs.to_string());
        }
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        cmd.creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS);
    }

    cmd.spawn()
        .context("failed to spawn detached voxsh daemon process")?;
    Ok(())
}

fn read_state_file() -> Result<Option<DaemonState>> {
    let path = daemon_state_path()?;
    if !path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&path)?;
    let state: DaemonState = serde_json::from_str(&raw)?;
    Ok(Some(state))
}

fn write_state_file(path: &PathBuf, state: &DaemonState) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(state)?;
    fs::write(path, json)?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }

    Ok(())
}

fn read_framed_json<T: for<'de> Deserialize<'de>>(
    stream: &mut TcpStream,
    max_len: usize,
) -> Result<T> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > max_len {
        bail!("invalid daemon frame size: {len}");
    }
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload)?;
    let parsed = serde_json::from_slice(&payload)?;
    Ok(parsed)
}

fn write_framed_json<T: Serialize>(stream: &mut TcpStream, value: &T) -> Result<()> {
    let bytes = serde_json::to_vec(value)?;
    let len = u32::try_from(bytes.len()).context("daemon frame exceeds u32")?;
    stream.write_all(&len.to_le_bytes())?;
    stream.write_all(&bytes)?;
    stream.flush()?;
    Ok(())
}

fn generate_session_token(pid: u32, port: u16) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut hasher = Sha256::new();
    hasher.update(pid.to_le_bytes());
    hasher.update(port.to_le_bytes());
    hasher.update(nanos.to_le_bytes());
    hasher.update((&nanos as *const u128 as usize).to_le_bytes());
    let digest = hasher.finalize();
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockEngine;

    impl SttEngine for MockEngine {
        fn backend_name(&self) -> &str {
            "mock-cpu"
        }

        fn transcribe(
            &mut self,
            samples_16k: &[f32],
            initial_prompt: Option<&str>,
        ) -> Result<TranscriptResult> {
            Ok(TranscriptResult {
                text: format!(
                    "samples={} prompt={}",
                    samples_16k.len(),
                    initial_prompt.unwrap_or("")
                ),
                inference_ms: 7,
                backend: "mock-cpu".to_string(),
            })
        }
    }

    #[test]
    fn daemon_protocol_handles_auth_ping_transcribe_and_shutdown() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let token = "secret-session-token".to_string();
        let server_token = token.clone();

        let server = std::thread::spawn(move || {
            let mut engine = MockEngine;
            for _ in 0..4 {
                let (mut stream, _) = listener.accept().unwrap();
                let stop = handle_connection(&mut stream, &server_token, "tiny-en-q4", &mut engine)
                    .unwrap();
                if stop {
                    break;
                }
            }
        });

        // 1. Unauthorized token rejected
        {
            let mut s = TcpStream::connect(addr).unwrap();
            write_framed_json(
                &mut s,
                &DaemonRequest {
                    token: "wrong".into(),
                    op: DaemonOp::Ping,
                    initial_prompt: None,
                    num_samples: 0,
                },
            )
            .unwrap();
            let resp: DaemonResponse = read_framed_json(&mut s, MAX_HEADER_BYTES).unwrap();
            assert!(!resp.ok);
        }

        // 2. Authorized Ping
        {
            let mut s = TcpStream::connect(addr).unwrap();
            write_framed_json(
                &mut s,
                &DaemonRequest {
                    token: token.clone(),
                    op: DaemonOp::Ping,
                    initial_prompt: None,
                    num_samples: 0,
                },
            )
            .unwrap();
            let resp: DaemonResponse = read_framed_json(&mut s, MAX_HEADER_BYTES).unwrap();
            assert!(resp.ok);
            assert_eq!(resp.model.as_deref(), Some("tiny-en-q4"));
        }

        // 3. Authorized Transcribe with PCM payload
        {
            let mut s = TcpStream::connect(addr).unwrap();
            let pcm = [0.25f32, -0.25, 0.5, -0.5];
            write_framed_json(
                &mut s,
                &DaemonRequest {
                    token: token.clone(),
                    op: DaemonOp::Transcribe,
                    initial_prompt: Some("repo voxsh".into()),
                    num_samples: pcm.len(),
                },
            )
            .unwrap();
            let mut bytes = Vec::new();
            for sample in pcm {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
            s.write_all(&bytes).unwrap();
            s.flush().unwrap();

            let resp: DaemonResponse = read_framed_json(&mut s, MAX_HEADER_BYTES).unwrap();
            assert!(resp.ok);
            assert_eq!(resp.text.as_deref(), Some("samples=4 prompt=repo voxsh"));
        }

        // 4. Shutdown
        {
            let mut s = TcpStream::connect(addr).unwrap();
            write_framed_json(
                &mut s,
                &DaemonRequest {
                    token,
                    op: DaemonOp::Shutdown,
                    initial_prompt: None,
                    num_samples: 0,
                },
            )
            .unwrap();
            let resp: DaemonResponse = read_framed_json(&mut s, MAX_HEADER_BYTES).unwrap();
            assert!(resp.ok);
        }

        server.join().unwrap();
    }
}
