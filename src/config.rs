use crate::cli::ListenMode;
use anyhow::{Context, Result};
use directories::{BaseDirs, ProjectDirs};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_MODEL_ALIAS: &str = "large-v3-turbo-q4";
pub const DEFAULT_HOTKEY: &str = "Ctrl+G";
pub const DEFAULT_SHELL_HOTKEY: &str = "Alt+G";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub model: ModelConfig,
    pub audio: AudioConfig,
    pub vad: VadConfig,
    pub context: ContextConfig,
    pub shell: ShellConfig,
    pub daemon: DaemonConfig,
    pub llm: LlmConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelConfig {
    /// Model alias from `voxsh init --list` (default: `large-v3-turbo-q4`).
    pub name: String,
    /// ISO-639-1 language code (e.g. `"en"`) or `"auto"` for multilingual models.
    pub language: String,
    /// Optional CPU thread count override for inference.
    pub threads: Option<usize>,
    /// Experimental: trim Whisper encoder mel window on short clips (faster on CPU, may reduce accuracy on some models).
    pub adaptive_window: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    /// Optional substring matching a specific microphone device name.
    pub device: Option<String>,
    /// Maximum capture duration in seconds before auto-stopping.
    pub max_seconds: u64,
    /// Emit a subtle terminal bell (`\x07` on stderr) on recording start and finish.
    pub beep: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VadConfig {
    /// Enable neural Silero VAD v5 end-of-speech detection.
    pub enabled: bool,
    /// Speech probability threshold in `[0.0, 1.0]`.
    pub threshold: f32,
    /// Trailing silence duration (ms) after speech before automatically stopping.
    pub silence_ms: u64,
    /// Minimum speech duration (ms) before silence can trigger auto-stop.
    pub min_speech_ms: u64,
    /// Pre-roll audio (ms) retained before speech onset so first phonemes aren't clipped.
    pub pre_roll_ms: u64,
    /// Minimum RMS amplitude gate to suppress low-level electrical hum.
    pub min_rms: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ContextConfig {
    /// Enable fast cwd git, manifest, and symbol scanning.
    pub enabled: bool,
    /// Extract top-level symbol names (`fn`, `struct`, `class`, `def`, `func`) from source files.
    pub extract_symbols: bool,
    /// Approximate character budget for the STT initial prompt bias.
    pub max_prompt_chars: usize,
    /// Minimum Jaro-Winkler similarity threshold for fuzzy repo token snapping.
    pub fuzzy_threshold: f64,
    /// User-defined custom jargon / acronyms biased in Whisper and snapped in post-processing.
    pub custom_vocab: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ShellConfig {
    /// Default mode when `voxsh listen` is called without `--mode`.
    pub default_mode: ListenMode,
    /// Default primary hotkey emitted by `voxsh hook`.
    pub hotkey: String,
    /// Secondary hotkey bound to `shell` mode when `voxsh hook --dual` is used.
    pub shell_hotkey: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DaemonConfig {
    /// Automatically spawn a detached warm loopback daemon on `voxsh listen` if none is active.
    pub auto_start: bool,
    /// Idle shutdown timeout in seconds for auto-started daemons (default: 600s = 10 min).
    pub idle_secs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmConfig {
    /// Optional local OpenAI-compatible chat completions URL (e.g. Ollama `http://127.0.0.1:11434/v1/chat/completions`).
    pub endpoint: Option<String>,
    /// Local model identifier passed to the OpenAI-compatible endpoint.
    pub model: String,
    /// Optional Bearer token if the local server enforces one.
    pub api_key: Option<String>,
    /// HTTP timeout in seconds for local shell-mode translation.
    pub timeout_secs: u64,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            name: DEFAULT_MODEL_ALIAS.to_string(),
            language: "en".to_string(),
            threads: None,
            adaptive_window: false,
        }
    }
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            device: None,
            max_seconds: 30,
            beep: false,
        }
    }
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: 0.50,
            silence_ms: 1200,
            min_speech_ms: 200,
            pre_roll_ms: 300,
            min_rms: 0.008,
        }
    }
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            extract_symbols: true,
            max_prompt_chars: 180,
            fuzzy_threshold: 0.86,
            custom_vocab: Vec::new(),
        }
    }
}

impl Default for ShellConfig {
    fn default() -> Self {
        Self {
            default_mode: ListenMode::Agent,
            hotkey: DEFAULT_HOTKEY.to_string(),
            shell_hotkey: DEFAULT_SHELL_HOTKEY.to_string(),
        }
    }
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            auto_start: false,
            idle_secs: 600,
        }
    }
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            endpoint: None,
            model: "qwen2.5-coder:3b".to_string(),
            api_key: None,
            timeout_secs: 8,
        }
    }
}

/// Resolve OS-standard project directories (`directories::ProjectDirs`).
pub fn project_dirs() -> Result<ProjectDirs> {
    ProjectDirs::from("dev", "voxsh", "voxsh")
        .context("failed to resolve OS application directories for voxsh")
}

/// Resolve the active configuration file path.
///
/// Precedence:
/// 1. `VOXSH_CONFIG` environment variable if set.
/// 2. `~/.config/voxsh/config.toml` if it exists (or on Unix platforms).
/// 3. OS standard `ProjectDirs::config_dir()/config.toml`.
pub fn config_path() -> Result<PathBuf> {
    if let Ok(override_path) = std::env::var("VOXSH_CONFIG") {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }

    if let Some(base) = BaseDirs::new() {
        let dot_config = base
            .home_dir()
            .join(".config")
            .join("voxsh")
            .join("config.toml");
        if dot_config.exists() || cfg!(unix) {
            return Ok(dot_config);
        }
    }

    Ok(project_dirs()?.config_dir().join("config.toml"))
}

/// Resolve the local directory where downloaded STT models are stored.
///
/// Honors `VOXSH_DATA_DIR` for custom storage locations or CI/testing.
pub fn models_dir() -> Result<PathBuf> {
    if let Ok(override_dir) = std::env::var("VOXSH_DATA_DIR") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed).join("models"));
        }
    }

    Ok(project_dirs()?.data_local_dir().join("models"))
}

/// Load `Config` from disk, falling back to `Config::default()` if the file does not exist.
pub fn load_config() -> Result<(Config, PathBuf, bool)> {
    let path = config_path()?;
    if !path.exists() {
        return Ok((Config::default(), path, false));
    }

    let raw = fs::read_to_string(&path)
        .with_context(|| format!("failed to read config file at {}", path.display()))?;
    let cfg: Config = toml::from_str(&raw)
        .with_context(|| format!("failed to parse TOML config at {}", path.display()))?;
    Ok((cfg, path, true))
}

/// Write a well-commented default TOML config file to `path`.
pub fn write_default_config(path: &Path, overwrite: bool) -> Result<bool> {
    if path.exists() && !overwrite {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create config directory {}", parent.display()))?;
    }
    let content = render_commented_default_toml();
    fs::write(path, content)
        .with_context(|| format!("failed to write config file to {}", path.display()))?;
    Ok(true)
}

pub fn render_commented_default_toml() -> String {
    format!(
        r#"# voxsh configuration — 100% local voice-to-terminal CLI
# Edit values below or run `voxsh doctor` to inspect your environment.

[model]
# Available aliases (`voxsh init --list`):
#   large-v3-turbo-q4 (default), large-v3-turbo-q8, small-q4, base-q8, base-q4,
#   tiny-en-q8, tiny-en-q4, base-en, small-en
name = "{model}"
# Language code ("en", "fr", "es", ...) or "auto" for multilingual models
language = "en"
# Optional CPU thread count override (unset = auto)
# threads = 4
# Experimental: trim encoder mel window on short clips (default false for maximum accuracy)
adaptive_window = false

[audio]
# Optional substring matching a specific microphone device name (unset = system default)
# device = "Blue Yeti"
max_seconds = 30
# Subtle terminal bell on listen start/stop
beep = false

[vad]
# Neural Silero VAD v5 (bundled in binary — zero external download)
enabled = true
threshold = 0.50
silence_ms = 1200
min_speech_ms = 200
pre_roll_ms = 300
min_rms = 0.008

[context]
# Fast cwd scan for git branch, modified files, manifests, and source symbols
enabled = true
extract_symbols = true
max_prompt_chars = 180
fuzzy_threshold = 0.86
# Extra project/team jargon to bias Whisper and snap in post-processing:
# custom_vocab = ["PSReadLine", "kubectl", "PostgreSQL"]
custom_vocab = []

[shell]
# Default listen mode: "agent" or "shell"
default_mode = "agent"
# Primary hotkey emitted by `voxsh hook`
hotkey = "{hotkey}"
# Secondary hotkey bound to `shell` mode when using `voxsh hook --dual`
shell_hotkey = "{shell_hotkey}"

[daemon]
# Set to true to auto-spawn a detached warm daemon on the first `voxsh listen`
auto_start = false
# Auto-exit idle daemon after this many seconds (600 = 10 minutes)
idle_secs = 600

[llm]
# Optional local OpenAI-compatible endpoint for `voxsh listen --mode shell`
# Example (Ollama): endpoint = "http://127.0.0.1:11434/v1/chat/completions"
# Example (llama.cpp server): endpoint = "http://127.0.0.1:8080/v1/chat/completions"
# If unset or offline, voxsh falls back to its deterministic NL-to-shell translator.
model = "qwen2.5-coder:3b"
timeout_secs = 8
"#,
        model = DEFAULT_MODEL_ALIAS,
        hotkey = DEFAULT_HOTKEY,
        shell_hotkey = DEFAULT_SHELL_HOTKEY,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_commented_toml_parses_cleanly() {
        let raw = render_commented_default_toml();
        let parsed: Config = toml::from_str(&raw).expect("default TOML must parse");
        assert_eq!(parsed.model.name, DEFAULT_MODEL_ALIAS);
        assert!(!parsed.model.adaptive_window);
        assert_eq!(parsed.shell.hotkey, DEFAULT_HOTKEY);
        assert_eq!(parsed.shell.shell_hotkey, DEFAULT_SHELL_HOTKEY);
        assert_eq!(parsed.shell.default_mode, ListenMode::Agent);
        assert!(parsed.vad.enabled);
        assert!(parsed.context.extract_symbols);
        assert!(!parsed.daemon.auto_start);
        assert_eq!(parsed.daemon.idle_secs, 600);
        assert!(parsed.llm.endpoint.is_none());
    }

    #[test]
    fn partial_toml_fills_defaults() {
        let raw = r#"
[model]
name = "tiny-en-q8"

[context]
custom_vocab = ["PSReadLine", "kubectl"]

[daemon]
auto_start = true

[llm]
endpoint = "http://127.0.0.1:11434/v1/chat/completions"
"#;
        let parsed: Config = toml::from_str(raw).expect("partial TOML must parse");
        assert_eq!(parsed.model.name, "tiny-en-q8");
        assert_eq!(parsed.audio.max_seconds, 30);
        assert_eq!(parsed.context.custom_vocab, vec!["PSReadLine", "kubectl"]);
        assert!(parsed.daemon.auto_start);
        assert_eq!(
            parsed.llm.endpoint.as_deref(),
            Some("http://127.0.0.1:11434/v1/chat/completions")
        );
    }

    #[test]
    fn write_default_config_respects_overwrite() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg_path = tmp.path().join("voxsh").join("config.toml");
        assert!(write_default_config(&cfg_path, false).unwrap());
        assert!(!write_default_config(&cfg_path, false).unwrap());
        assert!(write_default_config(&cfg_path, true).unwrap());
    }
}
