# voxsh

[![CI](https://github.com/hatimbenayad/voxsh/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hatimbenayad/voxsh/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/hatimbenayad/voxsh?color=2563eb)](https://github.com/hatimbenayad/voxsh/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **100% local, cross-platform voice-to-terminal CLI with repo-aware dictation and live shell-buffer injection.**

![voxsh local Whisper voice-to-terminal prompt buffer injection](docs/demo.png)

`voxsh` lets developers press a hotkey in **PowerShell, Zsh, Bash, or Fish**, speak naturally, and inject clean, developer-jargon-aware text or shell commands straight into the active shell line buffer — with **zero cloud APIs**, **zero blind execution**, and **repo-aware context**.

---

## Core Guarantees

- **100% Local-First:** Runs completely offline after `voxsh init`. Powered by pure-Rust [Candle](https://github.com/huggingface/candle) Whisper (GGUF quantized + Safetensors) and bundled pure-Rust Silero VAD v5.
- **Never Blind-Execute:** `voxsh listen` writes **only** the final sanitized string to `stdout` (all spinners, VAD status, and warnings go strictly to `stderr`). Shell hooks insert the text into your live editable command line — you always review and press `Enter` yourself.
- **Anti-Bloat Single Binary:** ~11 MB standalone pure-Rust binary. No Electron, no Tauri, no Node.js, no Python, and no C++/LLVM/ONNX Runtime install required.
- **Cross-Platform:** Compiles and runs natively on **Windows (MSVC)**, **Linux**, and **macOS**.

---

## Quickstart

### 1. Install Prebuilt Binary (Fastest — No Rust Build Needed)

**Windows (PowerShell x64):**
```powershell
irm https://github.com/hatimbenayad/voxsh/releases/latest/download/voxsh-v0.2.0-x86_64-pc-windows-msvc.zip -OutFile voxsh.zip
Expand-Archive voxsh.zip -DestinationPath "C:\Users\hatim\AppData\Local\voxsh" -Force
```

**macOS (Apple Silicon):**
```sh
curl -fsSL https://github.com/hatimbenayad/voxsh/releases/latest/download/voxsh-v0.2.0-aarch64-apple-darwin.tar.gz | tar -xz
sudo mv voxsh /usr/local/bin/voxsh
```

**Linux (x86_64):**
```sh
curl -fsSL https://github.com/hatimbenayad/voxsh/releases/latest/download/voxsh-v0.2.0-x86_64-unknown-linux-gnu.tar.gz | tar -xz
sudo mv voxsh /usr/local/bin/voxsh
```

Or build from source:

```bash
cargo install --path .
```

Optional GPU / BLAS acceleration builds:

```bash
# NVIDIA CUDA (Windows / Linux)
cargo build --release --features cuda

# Apple Silicon Metal (macOS)
cargo build --release --features metal

# Apple Accelerate / Intel MKL CPU acceleration
cargo build --release --features accelerate
cargo build --release --features mkl
```

### 2. Download a Local Model

```bash
# Default: Whisper Large-v3-Turbo Q4_0 GGUF (~441 MB, SHA-256 verified)
voxsh init

# Or choose a smaller CPU-friendly model (e.g. ~40 MB or ~22 MB)
voxsh init --list
voxsh init --model tiny-en-q8
```

### 3. Check & Calibrate Your Setup

```bash
voxsh doctor

# Live 2-second microphone noise-floor & Silero VAD calibration
voxsh doctor --mic-test
```

### 4. Bind Your Shell Hotkeys (Single or Dual Mode)

Bind **both** `Ctrl+G` (`agent` dictation) and `Alt+G` (`shell` guarded one-liners) at once with `--dual` (or omit `--dual` for a single hotkey):

**PowerShell** (`$PROFILE`):
```powershell
voxsh hook powershell --dual | Out-String | Invoke-Expression
```

**Zsh** (`~/.zshrc`):
```zsh
eval "$(voxsh hook zsh --dual)"
```

**Bash** (`~/.bashrc`):
```bash
eval "$(voxsh hook bash --dual)"
```

**Fish** (`~/.config/fish/config.fish`):
```fish
voxsh hook fish --dual | source
```

> Customize hotkeys with `--key Ctrl+G --shell-key Alt+G`, or bind a single chord with `voxsh hook <shell> --key Alt+V --mode shell`.

### 5. Optional: Detached & Auto-Start Warm-Model Daemon

By default `voxsh listen` runs standalone with zero background processes. To eliminate model-load latency across repeated hotkey presses, run the pure-Rust loopback daemon (`127.0.0.1`, per-session random auth token):

```bash
# Start detached in the background (auto-exits after 10 min idle by default)
voxsh daemon --background --model base-q4

# Inspect or stop from any terminal
voxsh daemon --status
voxsh daemon --stop
```

Or enable automatic startup in `config.toml`:

```toml
[daemon]
auto_start = true
idle_secs = 600
```

`voxsh listen` automatically routes to the warm daemon when serving the requested model and falls back transparently to in-process inference otherwise. Pass `--beep` for subtle start/stop cues or `-v` / `--verbose` to inspect timing stats on `stderr`.

---

## Modes & Key Features

### Dual Mode: `agent` vs `shell`

- **`--mode agent` (default):** Strips speech fillers (`um`, `uh`, `erm`), fixes developer homophones (`get status` → `git status`), and snaps spoken filenames/branches (`cargo dot toml` → `Cargo.toml`, `source slash safety dot rs` → `src/safety.rs`) for terminal coding agents like Claude Code, Codex, and OpenCode.
- **`--mode shell`:** Translates spoken intent into a shell one-liner using an optional local OpenAI-compatible LLM endpoint (Ollama / `llama.cpp` server configured in `config.toml`), with a fast deterministic offline fallback when no local LLM is running.

### Repo-Aware Jargon, Symbols & Custom Vocabulary

While opening the microphone (zero added latency via background scanning), `voxsh` inspects `cwd` for the current Git branch, `git status --short` modified paths, top-level files, manifest dependencies (`Cargo.toml`, `package.json`, `pyproject.toml`, `go.mod`, `Makefile`), and top-level source symbols (`fn`, `struct`, `enum`, `trait`, `class`, `def`, `function`, `interface`, `func`). It biases Whisper's `<|startofprev|>` prompt and snaps spoken phrases (`"guard shell command"` → `guard_shell_command`, `"cargo dot toml"` → `Cargo.toml`, `"safety rs"` → `src/safety.rs`). You can also define team/domain terms in `[context].custom_vocab`. Pass `--no-context` to disable.

### Deterministic Safety Guard (`shell` mode)

Every command emitted in `shell` mode is scanned for destructive patterns (`rm -rf`, `Remove-Item -Recurse -Force`, `git push --force` / `-f`, `git reset --hard`, `git clean -fdx`, `dd if=`, `mkfs`, `DROP TABLE`, `chmod -R 777`, block-device overwrites, fork bombs). If triggered, `voxsh` prints a warning to `stderr` and prefixes the injected command with:

```sh
# [voxsh WARNING: destructive] rm -rf target
```

so accidental `Enter` becomes a harmless comment across PowerShell, Zsh, Bash, and Fish.

---

## Model Registry

| Alias | Format | Size | Description |
|---|---|---|---|
| `large-v3-turbo-q4` *(default)* | GGUF Q4_0 | ~444 MB | Fast 4-decoder-layer multilingual Whisper Large-v3-Turbo |
| `large-v3-turbo-q8` | GGUF Q8_0 | ~827 MB | Near-lossless Q8_0 Whisper Large-v3-Turbo |
| `small-q4` | GGUF Q4_0 | ~135 MB | Balanced multilingual CPU-friendly Q4_0 model |
| `base-q8` | GGUF Q8_0 | ~77 MB | High-accuracy fast multilingual Q8_0 model |
| `base-q4` | GGUF Q4_0 | ~43 MB | Fast multilingual CPU sweet-spot Q4_0 model |
| `tiny-en-q8` | GGUF Q8_0 | ~42 MB | Sub-second CPU-friendly English model |
| `tiny-en-q4` | GGUF Q4_0 | ~24 MB | Ultra-compact English model for low-RAM laptops & CI |
| `base-en` | Safetensors | ~279 MB | OpenAI official English base model |
| `small-en` | Safetensors | ~924 MB | OpenAI official English small model |

---

## Configuration

Initialize or inspect your configuration file:

```bash
voxsh config --init
voxsh config
```

Example local Ollama wiring in `config.toml`:

```toml
[llm]
endpoint = "http://127.0.0.1:11434/v1/chat/completions"
model = "qwen2.5-coder:3b"
timeout_secs = 8
```

---

## Architecture & Contributing

See [SPEC.md](SPEC.md) for the full technical architecture, module layout, and design constraints.

- **Branching model:** GitFlow (`develop` is the default branch; `main` is reserved for tagged releases).
- **Commits:** [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `chore:`, `test:`).
- **Verification:**
  ```bash
  cargo clippy --all-targets -- -D warnings
  cargo test --all-targets
  ```

## License

MIT — see [LICENSE](LICENSE).
