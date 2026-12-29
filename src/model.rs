use crate::config;
use anyhow::{bail, Context, Result};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    Gguf,
    Safetensors,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelFileSpec {
    pub filename: &'static str,
    pub url: &'static str,
    /// Verified SHA-256 hex digest for large binary weights (when known).
    pub sha256: Option<&'static str>,
    pub approx_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub alias: &'static str,
    pub display_name: &'static str,
    pub description: &'static str,
    pub format: ModelFormat,
    pub multilingual: bool,
    pub weights: ModelFileSpec,
    pub config_file: ModelFileSpec,
    pub tokenizer_file: ModelFileSpec,
}

impl ModelSpec {
    pub fn files(&self) -> [ModelFileSpec; 3] {
        [self.config_file, self.tokenizer_file, self.weights]
    }

    pub fn total_approx_bytes(&self) -> u64 {
        self.weights.approx_bytes + self.config_file.approx_bytes + self.tokenizer_file.approx_bytes
    }
}

/// Built-in registry of verified local Whisper models compatible with Candle (GGUF & Safetensors).
pub const MODEL_REGISTRY: &[ModelSpec] = &[
    ModelSpec {
        alias: "large-v3-turbo-q4",
        display_name: "Whisper Large-v3-Turbo (GGUF Q4_0)",
        description: "Default: fast 4-decoder-layer multilingual turbo quantized to Q4_0 (~441 MB)",
        format: ModelFormat::Gguf,
        multilingual: true,
        weights: ModelFileSpec {
            filename: "whisper-large-v3-turbo-q4_0.gguf",
            url: "https://huggingface.co/oxide-lab/whisper-large-v3-turbo-GGUF/resolve/main/whisper-large-v3-turbo-q4_0.gguf",
            sha256: Some("0491b6f2cb3e60b1406db4f5f155638a8e1e4a92fbfaba4d3c5e7fa59346e33d"),
            approx_bytes: 462_920_256,
        },
        config_file: ModelFileSpec {
            filename: "config.json",
            url: "https://huggingface.co/oxide-lab/whisper-large-v3-turbo-GGUF/resolve/main/config.json",
            sha256: None,
            approx_bytes: 1_256,
        },
        tokenizer_file: ModelFileSpec {
            filename: "tokenizer.json",
            url: "https://huggingface.co/oxide-lab/whisper-large-v3-turbo-GGUF/resolve/main/tokenizer.json",
            sha256: None,
            approx_bytes: 2_710_337,
        },
    },
    ModelSpec {
        alias: "large-v3-turbo-q8",
        display_name: "Whisper Large-v3-Turbo (GGUF Q8_0)",
        description: "Near-lossless Q8_0 Whisper Large-v3-Turbo (~825 MB)",
        format: ModelFormat::Gguf,
        multilingual: true,
        weights: ModelFileSpec {
            filename: "whisper-large-v3-turbo-q8_0.gguf",
            url: "https://huggingface.co/oxide-lab/whisper-large-v3-turbo-GGUF/resolve/main/whisper-large-v3-turbo-q8_0.gguf",
            sha256: Some("c4f5e26fa0ea7dc7c8e2bdceaed015cd1d9dab3c41930084a8561f69835cedd8"),
            approx_bytes: 864_655_936,
        },
        config_file: ModelFileSpec {
            filename: "config.json",
            url: "https://huggingface.co/oxide-lab/whisper-large-v3-turbo-GGUF/resolve/main/config.json",
            sha256: None,
            approx_bytes: 1_256,
        },
        tokenizer_file: ModelFileSpec {
            filename: "tokenizer.json",
            url: "https://huggingface.co/oxide-lab/whisper-large-v3-turbo-GGUF/resolve/main/tokenizer.json",
            sha256: None,
            approx_bytes: 2_710_337,
        },
    },
    ModelSpec {
        alias: "small-q4",
        display_name: "Whisper Small (GGUF Q4_0)",
        description: "Balanced multilingual CPU-friendly Q4_0 model (~135 MB)",
        format: ModelFormat::Gguf,
        multilingual: true,
        weights: ModelFileSpec {
            filename: "whisper-small-q4_0.gguf",
            url: "https://huggingface.co/oxide-lab/whisper-small-GGUF/resolve/main/whisper-small-q4_0.gguf",
            sha256: Some("e447ed0d9ea0ff79f3964029e48bf6c60f778e5458647050fefad7d317eeaa79"),
            approx_bytes: 138_891_040,
        },
        config_file: ModelFileSpec {
            filename: "config.json",
            url: "https://huggingface.co/openai/whisper-small/resolve/main/config.json",
            sha256: None,
            approx_bytes: 1_967,
        },
        tokenizer_file: ModelFileSpec {
            filename: "tokenizer.json",
            url: "https://huggingface.co/openai/whisper-small/resolve/main/tokenizer.json",
            sha256: None,
            approx_bytes: 2_480_466,
        },
    },
    ModelSpec {
        alias: "base-q8",
        display_name: "Whisper Base (GGUF Q8_0)",
        description: "High-accuracy fast multilingual Q8_0 model (~77 MB)",
        format: ModelFormat::Gguf,
        multilingual: true,
        weights: ModelFileSpec {
            filename: "whisper-base-q8_0.gguf",
            url: "https://huggingface.co/oxide-lab/whisper-base-GGUF/resolve/main/whisper-base-q8_0.gguf",
            sha256: Some("7073e51db7ab02b38cc4fceeac39adc2d7a19beb98badf66aa708f4f0ac71aa9"),
            approx_bytes: 78_067_328,
        },
        config_file: ModelFileSpec {
            filename: "config.json",
            url: "https://huggingface.co/oxide-lab/whisper-base-GGUF/resolve/main/config.json",
            sha256: None,
            approx_bytes: 1_983,
        },
        tokenizer_file: ModelFileSpec {
            filename: "tokenizer.json",
            url: "https://huggingface.co/oxide-lab/whisper-base-GGUF/resolve/main/tokenizer.json",
            sha256: None,
            approx_bytes: 2_480_466,
        },
    },
    ModelSpec {
        alias: "base-q4",
        display_name: "Whisper Base (GGUF Q4_0)",
        description: "Fast multilingual CPU sweet-spot Q4_0 model (~43 MB)",
        format: ModelFormat::Gguf,
        multilingual: true,
        weights: ModelFileSpec {
            filename: "whisper-base-q4_0.gguf",
            url: "https://huggingface.co/oxide-lab/whisper-base-GGUF/resolve/main/whisper-base-q4_0.gguf",
            sha256: Some("22809041141b46886636a0fc7797c4c0115b511813d587c9d5173648807498d3"),
            approx_bytes: 42_225_024,
        },
        config_file: ModelFileSpec {
            filename: "config.json",
            url: "https://huggingface.co/oxide-lab/whisper-base-GGUF/resolve/main/config.json",
            sha256: None,
            approx_bytes: 1_983,
        },
        tokenizer_file: ModelFileSpec {
            filename: "tokenizer.json",
            url: "https://huggingface.co/oxide-lab/whisper-base-GGUF/resolve/main/tokenizer.json",
            sha256: None,
            approx_bytes: 2_480_466,
        },
    },
    ModelSpec {
        alias: "tiny-en-q8",
        display_name: "Whisper Tiny.en (GGUF Q8_0)",
        description: "Sub-second CPU-friendly English model (~40 MB)",
        format: ModelFormat::Gguf,
        multilingual: false,
        weights: ModelFileSpec {
            filename: "model-tiny-en-q80.gguf",
            url: "https://huggingface.co/lmz/candle-whisper/resolve/main/model-tiny-en-q80.gguf",
            sha256: Some("07997efe0b8d3577fc45d9b307ef578a01346f4088a5da4bd92377aaa3f72986"),
            approx_bytes: 41_841_216,
        },
        config_file: ModelFileSpec {
            filename: "config.json",
            url: "https://huggingface.co/lmz/candle-whisper/resolve/main/config-tiny-en.json",
            sha256: None,
            approx_bytes: 1_937,
        },
        tokenizer_file: ModelFileSpec {
            filename: "tokenizer.json",
            url: "https://huggingface.co/lmz/candle-whisper/resolve/main/tokenizer-tiny-en.json",
            sha256: None,
            approx_bytes: 2_405_679,
        },
    },
    ModelSpec {
        alias: "tiny-en-q4",
        display_name: "Whisper Tiny.en (GGUF Q4_0)",
        description: "Ultra-compact quantized English model (~22 MB), ideal for low-RAM laptops & CI",
        format: ModelFormat::Gguf,
        multilingual: false,
        weights: ModelFileSpec {
            filename: "model-tiny-en-q40.gguf",
            url: "https://huggingface.co/lmz/candle-whisper/resolve/main/model-tiny-en-q40.gguf",
            sha256: Some("71822f27635e77a62376b751363f32b81eb36cb02d3c5e13d7c7375e68aebfce"),
            approx_bytes: 23_251_776,
        },
        config_file: ModelFileSpec {
            filename: "config.json",
            url: "https://huggingface.co/lmz/candle-whisper/resolve/main/config-tiny-en.json",
            sha256: None,
            approx_bytes: 1_937,
        },
        tokenizer_file: ModelFileSpec {
            filename: "tokenizer.json",
            url: "https://huggingface.co/lmz/candle-whisper/resolve/main/tokenizer-tiny-en.json",
            sha256: None,
            approx_bytes: 2_405_679,
        },
    },
    ModelSpec {
        alias: "base-en",
        display_name: "Whisper Base.en (Safetensors)",
        description: "OpenAI official English base model (~277 MB)",
        format: ModelFormat::Safetensors,
        multilingual: false,
        weights: ModelFileSpec {
            filename: "model.safetensors",
            url: "https://huggingface.co/openai/whisper-base.en/resolve/main/model.safetensors",
            sha256: Some("d4dd5542fd6a1d35639e21384238f3bfe6c557c849d392b5905d33ee29e71db5"),
            approx_bytes: 290_401_888,
        },
        config_file: ModelFileSpec {
            filename: "config.json",
            url: "https://huggingface.co/openai/whisper-base.en/resolve/main/config.json",
            sha256: None,
            approx_bytes: 1_937,
        },
        tokenizer_file: ModelFileSpec {
            filename: "tokenizer.json",
            url: "https://huggingface.co/openai/whisper-base.en/resolve/main/tokenizer.json",
            sha256: None,
            approx_bytes: 2_405_679,
        },
    },
    ModelSpec {
        alias: "small-en",
        display_name: "Whisper Small.en (Safetensors)",
        description: "OpenAI official English small model (~922 MB)",
        format: ModelFormat::Safetensors,
        multilingual: false,
        weights: ModelFileSpec {
            filename: "model.safetensors",
            url: "https://huggingface.co/openai/whisper-small.en/resolve/main/model.safetensors",
            sha256: Some("6014ac49b506df900f66f4aca6b0801eed7245594ace97bcaf73e0ae5b863066"),
            approx_bytes: 966_992_008,
        },
        config_file: ModelFileSpec {
            filename: "config.json",
            url: "https://huggingface.co/openai/whisper-small.en/resolve/main/config.json",
            sha256: None,
            approx_bytes: 1_943,
        },
        tokenizer_file: ModelFileSpec {
            filename: "tokenizer.json",
            url: "https://huggingface.co/openai/whisper-small.en/resolve/main/tokenizer.json",
            sha256: None,
            approx_bytes: 2_405_679,
        },
    },
];

#[derive(Debug, Clone)]
pub struct LocalModelPaths {
    pub spec: &'static ModelSpec,
    pub dir: PathBuf,
    pub weights_path: PathBuf,
    pub config_path: PathBuf,
    pub tokenizer_path: PathBuf,
}

impl LocalModelPaths {
    pub fn exists_all(&self) -> bool {
        self.weights_path.is_file() && self.config_path.is_file() && self.tokenizer_path.is_file()
    }
}

/// Look up a model specification by alias (case-insensitive).
pub fn find_model(alias: &str) -> Result<&'static ModelSpec> {
    let needle = alias.trim().to_ascii_lowercase();
    MODEL_REGISTRY
        .iter()
        .find(|m| m.alias.eq_ignore_ascii_case(&needle))
        .ok_or_else(|| {
            let valid: Vec<&str> = MODEL_REGISTRY.iter().map(|m| m.alias).collect();
            anyhow::anyhow!(
                "unknown model '{alias}'. Available models: {}",
                valid.join(", ")
            )
        })
}

/// Compute local file paths for a model under `<models_dir>/<alias>/`.
pub fn resolve_model_paths(spec: &'static ModelSpec) -> Result<LocalModelPaths> {
    let dir = config::models_dir()?.join(spec.alias);
    Ok(LocalModelPaths {
        spec,
        weights_path: dir.join(spec.weights.filename),
        config_path: dir.join(spec.config_file.filename),
        tokenizer_path: dir.join(spec.tokenizer_file.filename),
        dir,
    })
}

/// Download all artifacts for `spec` with `indicatif` progress bars (on `stderr`) and
/// verify SHA-256 digests atomically.
pub fn download_model(spec: &'static ModelSpec, force: bool) -> Result<LocalModelPaths> {
    let paths = resolve_model_paths(spec)?;
    fs::create_dir_all(&paths.dir)
        .with_context(|| format!("failed to create model directory {}", paths.dir.display()))?;

    eprintln!(
        "[voxsh] initializing {} ({}) -> {}",
        spec.display_name,
        format_bytes(spec.total_approx_bytes()),
        paths.dir.display()
    );

    let tls = ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::NativeTls)
        .build();
    let agent = ureq::Agent::config_builder()
        .tls_config(tls)
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_body(Some(Duration::from_secs(3600)))
        .user_agent(concat!("voxsh/", env!("CARGO_PKG_VERSION")))
        .build()
        .new_agent();

    for file_spec in spec.files() {
        let target = paths.dir.join(file_spec.filename);
        if !force && target.is_file() {
            if let Some(expected) = file_spec.sha256 {
                let actual = sha256_file(&target)?;
                if actual.eq_ignore_ascii_case(expected) {
                    eprintln!("  [ok] {} (verified SHA-256)", file_spec.filename);
                    continue;
                }
                eprintln!(
                    "  [warn] {} failed SHA-256 check; re-downloading...",
                    file_spec.filename
                );
            } else if fs::metadata(&target).map(|m| m.len() > 0).unwrap_or(false) {
                eprintln!("  [ok] {} (cached)", file_spec.filename);
                continue;
            }
        }

        download_single_file(&agent, &file_spec, &target)?;
    }

    eprintln!(
        "[voxsh] model '{}' is ready (100% offline capable; Silero VAD v5 bundled).",
        spec.alias
    );
    Ok(paths)
}

fn download_single_file(agent: &ureq::Agent, spec: &ModelFileSpec, dest: &Path) -> Result<()> {
    let tmp_path = dest.with_extension(format!(
        "{}.part",
        dest.extension().and_then(|e| e.to_str()).unwrap_or("bin")
    ));

    let mut response = agent
        .get(spec.url)
        .call()
        .with_context(|| format!("failed to download {}", spec.url))?;

    let total_size = response
        .body()
        .content_length()
        .unwrap_or(spec.approx_bytes);

    let pb = ProgressBar::with_draw_target(Some(total_size), ProgressDrawTarget::stderr());
    pb.set_style(
        ProgressStyle::with_template(
            "  {msg:<36} [{bar:28.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, eta {eta})",
        )
        .unwrap()
        .progress_chars("=> "),
    );
    pb.set_message(spec.filename.to_string());

    let mut reader = response.body_mut().as_reader();
    let mut out = File::create(&tmp_path)
        .with_context(|| format!("failed to create temporary file {}", tmp_path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];

    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("network read failed while downloading {}", spec.filename))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        pb.inc(n as u64);
    }
    out.flush()?;
    drop(out);

    let digest = encode_hex(&hasher.finalize());
    if let Some(expected) = spec.sha256 {
        if !digest.eq_ignore_ascii_case(expected) {
            let _ = fs::remove_file(&tmp_path);
            pb.abandon_with_message(format!("{} SHA-256 mismatch", spec.filename));
            bail!(
                "SHA-256 verification failed for {}: expected {}, got {}",
                spec.filename,
                expected,
                digest
            );
        }
        pb.finish_with_message(format!("{} (sha256 ok)", spec.filename));
    } else {
        pb.finish_with_message(format!("{} (ok)", spec.filename));
    }

    if dest.exists() {
        let _ = fs::remove_file(dest);
    }
    fs::rename(&tmp_path, dest).with_context(|| {
        format!(
            "failed to move downloaded artifact {} -> {}",
            tmp_path.display(),
            dest.display()
        )
    })?;

    Ok(())
}

/// Compute lowercase hex SHA-256 digest of a local file.
pub fn sha256_file(path: &Path) -> Result<String> {
    let file = File::open(path)
        .with_context(|| format!("failed to open {} for SHA-256 check", path.display()))?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(encode_hex(&hasher.finalize()))
}

pub fn format_bytes(bytes: u64) -> String {
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = MB * 1024.0;
    if bytes as f64 >= GB {
        format!("{:.2} GB", bytes as f64 / GB)
    } else if bytes as f64 >= MB {
        format!("{:.1} MB", bytes as f64 / MB)
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

/// Return status summary of every model in the registry (downloaded vs missing).
pub fn inspect_installed_models() -> Result<Vec<(&'static ModelSpec, LocalModelPaths, bool)>> {
    let mut out = Vec::with_capacity(MODEL_REGISTRY.len());
    for spec in MODEL_REGISTRY {
        let paths = resolve_model_paths(spec)?;
        let installed = paths.exists_all();
        out.push((spec, paths, installed));
    }
    Ok(out)
}

pub fn print_model_table() -> io::Result<()> {
    let mut stderr = io::stderr().lock();
    writeln!(stderr, "Available local Whisper models:\n")?;
    writeln!(
        stderr,
        "  {:<20} {:<12} {:<10} DESCRIPTION",
        "ALIAS", "FORMAT", "SIZE"
    )?;
    writeln!(stderr, "  {}", "-".repeat(78))?;
    for m in MODEL_REGISTRY {
        let fmt = match m.format {
            ModelFormat::Gguf => "GGUF",
            ModelFormat::Safetensors => "Safetensors",
        };
        writeln!(
            stderr,
            "  {:<20} {:<12} {:<10} {}",
            m.alias,
            fmt,
            format_bytes(m.total_approx_bytes()),
            m.description
        )?;
    }
    Ok(())
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_known_models_and_rejects_unknown() {
        let turbo = find_model("large-v3-turbo-q4").unwrap();
        assert_eq!(turbo.format, ModelFormat::Gguf);
        assert!(turbo.weights.sha256.is_some());

        let tiny = find_model("tiny-en-q4").unwrap();
        assert!(!tiny.multilingual);

        assert!(find_model("nonexistent-model").is_err());
    }

    #[test]
    fn sha256_file_matches_known_digest() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("hello.txt");
        fs::write(&p, b"voxsh").unwrap();
        let got = sha256_file(&p).unwrap();
        // Known sha256("voxsh")
        assert_eq!(got.len(), 64);
        assert_eq!(got, encode_hex(&Sha256::digest(b"voxsh")));
    }
}
