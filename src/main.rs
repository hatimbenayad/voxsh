use anyhow::{bail, Result};
use clap::Parser;
use directories::BaseDirs;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;
use voxsh::audio;
use voxsh::cli::{Cli, Commands, ListenMode};
use voxsh::config;
use voxsh::context::{self, RepoContext, ScanOptions};
use voxsh::daemon;
use voxsh::model;
use voxsh::safety;
use voxsh::shell;
use voxsh::stt::{self, CandleWhisperEngine, SttEngine};

fn main() {
    if let Err(err) = run() {
        eprintln!("\r\x1b[2K[voxsh error] {err:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let (cfg, cfg_path, cfg_exists) = config::load_config()?;

    match cli.command {
        Commands::Init { model, force, list } => {
            if list {
                model::print_model_table()?;
                return Ok(());
            }
            let alias = model.as_deref().unwrap_or(&cfg.model.name);
            let spec = model::find_model(alias)?;
            model::download_model(spec, force)?;
            Ok(())
        }

        Commands::Listen {
            mode,
            max_seconds,
            no_context,
            model,
            device,
            input_wav,
            beep,
            adaptive_window: adaptive_window_flag,
            verbose,
        } => {
            let effective_mode = mode.unwrap_or(cfg.shell.default_mode);
            let model_alias = model.as_deref().unwrap_or(&cfg.model.name);
            let spec = model::find_model(model_alias)?;
            let model_paths = model::resolve_model_paths(spec)?;

            if !model_paths.exists_all() {
                bail!(
                    "local model '{}' is not installed (expected in {}). Run `voxsh init --model {}` first.",
                    spec.alias,
                    model_paths.dir.display(),
                    spec.alias
                );
            }

            // 1. Spawn repo context scan concurrently with audio capture/loading -> ~0ms perceived latency
            let ctx_handle = if !no_context && cfg.context.enabled {
                let cwd = std::env::current_dir().ok();
                let opts = ScanOptions {
                    extract_symbols: cfg.context.extract_symbols,
                    custom_vocab: cfg.context.custom_vocab.clone(),
                };
                cwd.map(|dir| {
                    std::thread::spawn(move || RepoContext::scan_with_options(&dir, &opts))
                })
            } else {
                None
            };

            // 2. Capture microphone audio or load WAV file
            let samples_16k = if let Some(wav_path) = input_wav {
                eprint!("\r\x1b[2K[voxsh] loading {}...", wav_path.display());
                let _ = io::stderr().flush();
                audio::load_wav_mono_16k(&wav_path)?
            } else {
                let capture = audio::capture_audio(
                    &cfg.audio,
                    &cfg.vad,
                    device.as_deref(),
                    max_seconds,
                    beep,
                )?;
                if capture.samples_16k.is_empty() {
                    clear_stderr_line();
                    eprintln!("[voxsh] no speech captured ({}).", capture.stop_reason);
                    return Ok(());
                }
                capture.samples_16k
            };

            let repo_ctx = ctx_handle.and_then(|h| h.join().ok());
            let initial_prompt = repo_ctx
                .as_ref()
                .map(|c| c.build_initial_prompt(cfg.context.max_prompt_chars))
                .filter(|p| !p.is_empty());

            // 3. Local Whisper STT inference (100% offline — prefer warm loopback daemon if active)
            eprint!(
                "\r\x1b[2K[voxsh] transcribing {:.1}s locally ({})...",
                samples_16k.len() as f32 / audio::TARGET_SAMPLE_RATE as f32,
                spec.alias
            );
            let _ = io::stderr().flush();

            let adaptive_window = cfg.model.adaptive_window || adaptive_window_flag;
            let result = if !adaptive_window_flag {
                if let Some(daemon_res) = daemon::try_transcribe_via_daemon(
                    spec.alias,
                    &samples_16k,
                    initial_prompt.as_deref(),
                ) {
                    daemon_res
                } else {
                    if cfg.daemon.auto_start {
                        daemon::trigger_auto_start_async(spec.alias, cfg.daemon.idle_secs);
                    }
                    let mut engine = CandleWhisperEngine::load(
                        &model_paths,
                        &cfg.model.language,
                        cfg.model.threads,
                        adaptive_window,
                    )?;
                    engine.transcribe(&samples_16k, initial_prompt.as_deref())?
                }
            } else {
                let mut engine = CandleWhisperEngine::load(
                    &model_paths,
                    &cfg.model.language,
                    cfg.model.threads,
                    true,
                )?;
                engine.transcribe(&samples_16k, initial_prompt.as_deref())?
            };
            clear_stderr_line();

            if verbose {
                let scan_ms = repo_ctx.as_ref().map(|c| c.scan_ms).unwrap_or(0);
                let sym_count = repo_ctx.as_ref().map(|c| c.symbols.len()).unwrap_or(0);
                eprintln!(
                    "[voxsh] stats: model={} | backend={} | adaptive_win={} | inference={}ms | context_scan={}ms | symbols={}",
                    spec.alias,
                    result.backend,
                    adaptive_window,
                    result.inference_ms,
                    scan_ms,
                    sym_count
                );
            }

            if result.text.is_empty() {
                eprintln!(
                    "[voxsh] no speech recognized ({} ms on {}).",
                    result.inference_ms, result.backend
                );
                return Ok(());
            }

            // 4. Post-process: filler removal + homophones + spoken symbol/repo token snapping
            let cleaned = context::post_process_transcript(
                &result.text,
                repo_ctx.as_ref(),
                cfg.context.fuzzy_threshold,
            );

            // 5. Mode routing + deterministic safety guard
            let final_output = match effective_mode {
                ListenMode::Agent => cleaned,
                ListenMode::Shell => {
                    let translation =
                        shell::translate_to_shell_command(&cleaned, repo_ctx.as_ref(), &cfg);
                    let guarded = safety::guard_shell_command(&translation.command);
                    if guarded.is_destructive {
                        eprintln!(
                            "[voxsh WARNING] Destructive command detected ({}). Prefixed as comment so it cannot blind-execute.",
                            guarded.reasons.join(", ")
                        );
                    }
                    guarded.output
                }
            };

            // STRICT CONTRACT: stdout receives ONLY the final clean string.
            if !final_output.is_empty() {
                println!("{final_output}");
            }
            Ok(())
        }

        Commands::Daemon {
            model,
            background,
            stop,
            status,
            idle_secs,
        } => {
            if status {
                match daemon::check_daemon_status() {
                    Some(st) => {
                        println!(
                            "running (pid={}, loopback=127.0.0.1:{}, model={}, backend={})",
                            st.pid, st.port, st.model, st.backend
                        );
                    }
                    None => {
                        println!("not running");
                    }
                }
                return Ok(());
            }
            if stop {
                if daemon::stop_daemon()? {
                    eprintln!("[voxsh daemon] stopped.");
                } else {
                    eprintln!("[voxsh daemon] not running.");
                }
                return Ok(());
            }

            let alias = model.as_deref().unwrap_or(&cfg.model.name);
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

            if background {
                let effective_idle = idle_secs.or(Some(cfg.daemon.idle_secs));
                let st = daemon::spawn_background_daemon(spec.alias, effective_idle, 25)?;
                eprintln!(
                    "[voxsh daemon] started in background (pid={}, loopback=127.0.0.1:{}, model={}, backend={})",
                    st.pid, st.port, st.model, st.backend
                );
                return Ok(());
            }

            daemon::run_daemon(&cfg, Some(spec.alias), idle_secs)
        }

        Commands::Hook {
            shell,
            key,
            mode,
            dual,
            shell_key,
        } => {
            let chord = key.as_deref().unwrap_or(&cfg.shell.hotkey);
            let script = if dual || shell_key.is_some() {
                let s_chord = shell_key.as_deref().unwrap_or(&cfg.shell.shell_hotkey);
                shell::generate_dual_hook(shell, chord, s_chord)
            } else {
                let effective_mode = mode.unwrap_or(cfg.shell.default_mode);
                shell::generate_hook(shell, chord, effective_mode)
            };
            print!("{script}");
            Ok(())
        }

        Commands::Doctor { mic_test, seconds } => {
            run_doctor(&cfg, &cfg_path, cfg_exists, mic_test, seconds)
        }

        Commands::Config { init, path, reset } => {
            if path {
                println!("{}", cfg_path.display());
                return Ok(());
            }
            if init || reset {
                let wrote = config::write_default_config(&cfg_path, reset)?;
                if wrote {
                    eprintln!("[voxsh] wrote default config to {}", cfg_path.display());
                } else {
                    eprintln!(
                        "[voxsh] config already exists at {} (pass --reset to overwrite)",
                        cfg_path.display()
                    );
                }
                return Ok(());
            }

            eprintln!(
                "# Config path: {} ({})",
                cfg_path.display(),
                if cfg_exists { "loaded" } else { "defaults" }
            );
            let rendered = toml::to_string_pretty(&cfg)?;
            print!("{rendered}");
            Ok(())
        }
    }
}

fn run_doctor(
    cfg: &config::Config,
    cfg_path: &Path,
    cfg_exists: bool,
    mic_test: bool,
    seconds: u64,
) -> Result<()> {
    println!("voxsh doctor (v{})", env!("CARGO_PKG_VERSION"));
    println!("============================================================");
    println!(
        "Platform   : {} / {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!(
        "Config     : {} ({})",
        cfg_path.display(),
        if cfg_exists {
            "exists"
        } else {
            "using defaults — run `voxsh config --init`"
        }
    );
    println!("Models dir : {}", config::models_dir()?.display());

    // 1. Audio Input Devices
    println!("\n[1/5] Audio Input Devices");
    match audio::list_input_devices() {
        Ok(devices) if !devices.is_empty() => {
            for dev in devices {
                let mark = if dev.is_default { "* " } else { "  " };
                println!(
                    "  {mark}{} ({} Hz, {} ch)",
                    dev.name, dev.default_sample_rate, dev.channels
                );
            }
        }
        Ok(_) => println!("  [warn] No audio input devices detected."),
        Err(err) => println!("  [fail] Could not enumerate audio devices: {err}"),
    }

    if mic_test {
        println!("\n  Running live microphone calibration ({seconds}s — speak normally or stay quiet for noise floor)...");
        match audio::calibrate_microphone(cfg.audio.device.as_deref(), seconds) {
            Ok(cal) => {
                println!(
                    "  [ok] Device: {} ({} Hz, {} ch, captured {:.2}s)",
                    cal.device_name, cal.sample_rate, cal.channels, cal.duration_secs
                );
                println!(
                    "  [ok] RMS avg={:.4} | peak={:.4} | max Silero speech prob={:.2} ({}/{} speech frames)",
                    cal.avg_rms, cal.peak_rms, cal.max_vad_prob, cal.speech_frames, cal.total_frames
                );
                println!(
                    "  [tip] Recommended [vad] min_rms = {:.4} (current: {:.4})",
                    cal.recommended_min_rms, cfg.vad.min_rms
                );
            }
            Err(err) => println!("  [fail] Microphone calibration failed: {err}"),
        }
    }

    // 2. Silero VAD v5
    println!("\n[2/5] Voice Activity Detection (Silero VAD v5)");
    match audio::check_vad_ready() {
        Ok(()) => println!(
            "  [ok] Bundled pure-Rust Silero VAD v5 ready (threshold={:.2}, silence={}ms, min_rms={:.4})",
            cfg.vad.threshold, cfg.vad.silence_ms, cfg.vad.min_rms
        ),
        Err(err) => println!("  [fail] {err}"),
    }

    // 3. Downloaded Local Models
    println!(
        "\n[3/5] Local STT Models (default: {}, adaptive_window={})",
        cfg.model.name, cfg.model.adaptive_window
    );
    let statuses = model::inspect_installed_models()?;
    let mut any_installed = false;
    for (spec, paths, installed) in statuses {
        let is_default = spec.alias == cfg.model.name;
        let tag = if is_default { " (default)" } else { "" };
        if installed {
            any_installed = true;
            let integrity = if is_default {
                match spec.weights.sha256 {
                    Some(expected) => match model::sha256_file(&paths.weights_path) {
                        Ok(actual) if actual.eq_ignore_ascii_case(expected) => "sha256 ok",
                        Ok(_) => "SHA-256 MISMATCH",
                        Err(_) => "unreadable",
                    },
                    None => "present",
                }
            } else {
                "installed"
            };
            println!(
                "  [ok] {:<20} {:<10} [{}]{}",
                spec.alias,
                model::format_bytes(spec.total_approx_bytes()),
                integrity,
                tag
            );
        } else {
            println!(
                "  [--] {:<20} {:<10} [not downloaded]{}",
                spec.alias,
                model::format_bytes(spec.total_approx_bytes()),
                tag
            );
        }
    }
    if !any_installed {
        println!(
            "  [hint] Download the default model with: `voxsh init --model {}`",
            cfg.model.name
        );
    }

    // 4. Compute / GPU Acceleration
    println!("\n[4/5] Compute & GPU Acceleration");
    let compute = stt::diagnose_compute();
    println!("  Active backend   : {}", compute.active_backend);
    println!(
        "  Compiled features: {}",
        compute.compiled_features.join(", ")
    );
    println!("  CPU threads      : {}", compute.cpu_threads);
    if compute.detected_gpus.is_empty() {
        println!("  Detected GPUs    : none (CPU inference active)");
    } else {
        for gpu in &compute.detected_gpus {
            println!("  Detected GPU     : {gpu}");
        }
    }
    if let Some(hint) = compute.acceleration_hint {
        println!("  [tip] {hint}");
    }

    // 5. Optional Local LLM & Shell Integration
    println!("\n[5/5] Shell Integration, Warm Daemon & Local LLM (shell mode)");
    match cfg.llm.endpoint.as_deref() {
        Some(ep) if !ep.trim().is_empty() => {
            let status = probe_endpoint(ep);
            println!("  Local LLM ({ep}): {status}");
        }
        _ => {
            println!(
                "  Local LLM        : not configured (shell mode uses deterministic offline translator)"
            );
        }
    }

    let hooks = detect_shell_hooks();
    if hooks.is_empty() {
        println!(
            "  Shell hooks      : none detected (run `voxsh hook powershell|zsh|bash|fish --dual`)"
        );
    } else {
        for h in hooks {
            println!("  Shell hook       : [ok] found in {h}");
        }
    }

    match daemon::check_daemon_status() {
        Some(st) => println!(
            "  Warm daemon      : [ok] running (pid={}, model={}, 127.0.0.1:{})",
            st.pid, st.model, st.port
        ),
        None => println!(
            "  Warm daemon      : not running (auto_start={}, run `voxsh daemon --background`)",
            cfg.daemon.auto_start
        ),
    }

    // Quick repo context smoke check
    if let Ok(cwd) = std::env::current_dir() {
        let opts = ScanOptions {
            extract_symbols: cfg.context.extract_symbols,
            custom_vocab: cfg.context.custom_vocab.clone(),
        };
        let ctx = RepoContext::scan_with_options(&cwd, &opts);
        println!(
            "\nRepo Context (cwd): branch={}, files={}, symbols={}, stack=[{}] ({} ms)",
            ctx.branch.as_deref().unwrap_or("none"),
            ctx.project_files.len(),
            ctx.symbols.len(),
            ctx.stack_keywords
                .iter()
                .take(6)
                .cloned()
                .collect::<Vec<_>>()
                .join(", "),
            ctx.scan_ms
        );
    }

    Ok(())
}

fn probe_endpoint(endpoint: &str) -> &'static str {
    let base = endpoint
        .split("/v1/")
        .next()
        .unwrap_or(endpoint)
        .trim_end_matches('/');
    let tls = ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::NativeTls)
        .build();
    let agent = ureq::Agent::config_builder()
        .tls_config(tls)
        .timeout_global(Some(Duration::from_secs(2)))
        .build()
        .new_agent();
    match agent.get(base).call() {
        Ok(_) => "reachable",
        Err(ureq::Error::StatusCode(_)) => "reachable",
        Err(_) => "unreachable (will fall back to deterministic translator)",
    }
}

fn detect_shell_hooks() -> Vec<String> {
    let mut found = Vec::new();
    let Some(base) = BaseDirs::new() else {
        return found;
    };
    let home = base.home_dir();

    let mut candidates: Vec<PathBuf> = vec![
        home.join(".zshrc"),
        home.join(".bashrc"),
        home.join(".bash_profile"),
        home.join(".config").join("fish").join("config.fish"),
    ];

    if cfg!(windows) {
        candidates.push(
            home.join("Documents")
                .join("PowerShell")
                .join("Microsoft.PowerShell_profile.ps1"),
        );
        candidates.push(
            home.join("Documents")
                .join("WindowsPowerShell")
                .join("Microsoft.PowerShell_profile.ps1"),
        );
    }

    for p in candidates {
        if let Ok(content) = fs::read_to_string(&p) {
            if content.contains("voxsh") {
                found.push(p.display().to_string());
            }
        }
    }
    found
}

fn clear_stderr_line() {
    eprint!("\r\x1b[2K");
    let _ = io::stderr().flush();
}
