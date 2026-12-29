use clap::{Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;

/// 100% local, cross-platform voice-to-terminal CLI with repo-aware dictation
/// and live shell-buffer injection.
#[derive(Debug, Parser)]
#[command(
    name = "voxsh",
    version,
    about = "100% local, cross-platform voice-to-terminal CLI with repo-aware dictation and shell-buffer injection",
    long_about = None,
    propagate_version = true
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Download and verify a local quantized STT model into the OS data directory.
    Init {
        /// Model alias to download (default from config: large-v3-turbo-q4).
        #[arg(long, short)]
        model: Option<String>,

        /// Re-download files even if they already exist and pass SHA-256 verification.
        #[arg(long)]
        force: bool,

        /// List all available models in the built-in registry without downloading.
        #[arg(long)]
        list: bool,
    },

    /// Capture speech from microphone (or WAV file), transcribe locally, and emit clean text to stdout.
    Listen {
        /// Output mode: `agent` (clean prose for coding agents) or `shell` (guarded shell one-liner).
        #[arg(long, short, value_enum)]
        mode: Option<ListenMode>,

        /// Maximum recording duration in seconds (overrides config).
        #[arg(long)]
        max_seconds: Option<u64>,

        /// Disable repo-aware cwd scanning, prompt biasing, and fuzzy token snapping.
        #[arg(long)]
        no_context: bool,

        /// Override the local STT model alias for this invocation.
        #[arg(long)]
        model: Option<String>,

        /// Override the audio input device name substring.
        #[arg(long)]
        device: Option<String>,

        /// Transcribe a local 16-bit PCM or 32-bit float WAV file instead of capturing from the microphone.
        #[arg(long, value_name = "PATH")]
        input_wav: Option<PathBuf>,

        /// Emit a subtle terminal bell (`\x07` on stderr) on recording start and stop.
        #[arg(long)]
        beep: bool,

        /// Experimental: trim the Whisper encoder mel window for short clips.
        #[arg(long)]
        adaptive_window: bool,

        /// Print latency diagnostics (repo scan, inference backend, timing) to stderr.
        #[arg(long, short)]
        verbose: bool,
    },

    /// Run an optional local loopback daemon keeping the Whisper model warm in memory for sub-second dictation.
    Daemon {
        /// Model alias to keep resident in memory (defaults to config `model.name`).
        #[arg(long, short)]
        model: Option<String>,

        /// Spawn the warm daemon detached in the background and return once ready.
        #[arg(long, short)]
        background: bool,

        /// Stop an already-running local voxsh daemon.
        #[arg(long)]
        stop: bool,

        /// Print whether a local warm daemon is currently running.
        #[arg(long)]
        status: bool,

        /// Automatically exit after this many idle seconds (default: stay running until Ctrl+C or `--stop`).
        #[arg(long)]
        idle_secs: Option<u64>,
    },

    /// Print a copy-pasteable shell integration script that binds a hotkey to live buffer injection.
    Hook {
        /// Target shell for the generated hotkey binding script.
        #[arg(value_enum)]
        shell: ShellKind,

        /// Primary key chord to bind (e.g. `Ctrl+G`, `Alt+V`). Defaults to config `shell.hotkey` (`Ctrl+G`).
        #[arg(long, short)]
        key: Option<String>,

        /// Default mode invoked by the primary hotkey (`agent` or `shell`).
        #[arg(long, short, value_enum)]
        mode: Option<ListenMode>,

        /// Emit dual bindings: primary chord (`Ctrl+G`) for `agent` mode + secondary chord (`Alt+G`) for `shell` mode.
        #[arg(long)]
        dual: bool,

        /// Custom secondary key chord for `shell` mode (implies `--dual`, default from config: `Alt+G`).
        #[arg(long)]
        shell_key: Option<String>,
    },

    /// Inspect audio devices, downloaded models, GPU acceleration, local LLM, and shell status.
    Doctor {
        /// Record a short live microphone calibration sample to measure noise floor RMS and Silero VAD probability.
        #[arg(long)]
        mic_test: bool,

        /// Duration in seconds for `--mic-test` (default: 2).
        #[arg(long, default_value_t = 2)]
        seconds: u64,
    },

    /// Print, locate, or initialize the voxsh TOML configuration file.
    Config {
        /// Write default configuration file if it does not already exist.
        #[arg(long)]
        init: bool,

        /// Print only the resolved configuration file path.
        #[arg(long)]
        path: bool,

        /// Overwrite existing configuration file with clean defaults.
        #[arg(long)]
        reset: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ListenMode {
    /// Clean, filler-free dictation optimized for AI coding agents (Claude Code, Codex, OpenCode).
    Agent,
    /// Translates spoken intent into a shell one-liner with deterministic destructive-command guarding.
    Shell,
}

impl fmt::Display for ListenMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ListenMode::Agent => write!(f, "agent"),
            ListenMode::Shell => write!(f, "shell"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ShellKind {
    Powershell,
    Zsh,
    Bash,
    Fish,
}

impl fmt::Display for ShellKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ShellKind::Powershell => write!(f, "powershell"),
            ShellKind::Zsh => write!(f, "zsh"),
            ShellKind::Bash => write!(f, "bash"),
            ShellKind::Fish => write!(f, "fish"),
        }
    }
}
