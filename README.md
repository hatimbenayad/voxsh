# voxsh

> **100% local, cross-platform voice-to-terminal CLI with repo-aware dictation and live shell-buffer injection.**

`voxsh` lets developers press a hotkey in **PowerShell, Zsh, Bash, or Fish**, speak naturally, and inject clean, developer-jargon-aware text or shell commands straight into the active shell line buffer — with **zero cloud APIs**, **zero blind execution**, and **repo-aware context**.

---

## Core Guarantees

- **100% Local-First:** Runs completely offline after `voxsh init`. Powered by pure-Rust [Candle](https://github.com/huggingface/candle) Whisper (GGUF quantized + Safetensors) and bundled pure-Rust Silero VAD v5.
- **Never Blind-Execute:** `voxsh listen` writes **only** the final sanitized string to `stdout` (all spinners, VAD status, and warnings go strictly to `stderr`). Shell hooks insert the text into your live editable command line — you always review and press `Enter` yourself.
- **Anti-Bloat Single Binary:** ~11 MB standalone pure-Rust binary. No Electron, no Tauri, no Node.js, no Python, and no C++/LLVM/ONNX Runtime install required.
- **Cross-Platform:** Compiles and runs natively on **Windows (MSVC)**, **Linux**, and **macOS**.

---

## Quickstart

### 1. Build & Install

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

### 3. Check Your Setup

```bash
voxsh doctor
```

### 4. Bind Your Shell Hotkey (Default: `Ctrl+G`)

**PowerShell** (`$PROFILE`):
```powershell
voxsh hook powershell --key Ctrl+G | Out-String | Invoke-Expression
```

**Zsh** (`~/.zshrc`):
```zsh
eval "$(voxsh hook zsh --key Ctrl+G)"
```

**Bash** (`~/.bashrc`):
```bash
eval "$(voxsh hook bash --key Ctrl+G)"
```

**Fish** (`~/.config/fish/config.fish`):
```fish
voxsh hook fish --key Ctrl+G | source
```

> Prefer `Alt+V` or default `shell` mode? Pass `--key Alt+V --mode shell` to `voxsh hook`.

### 5. Optional: Warm-Model Daemon for Zero-Reload Latency

By default `voxsh listen` runs standalone with zero background processes. To eliminate model-load latency across repeated hotkey presses, run the pure-Rust loopback daemon (`127.0.0.1`, per-session random auth token):

```bash
# Keep your configured model (or a fast CPU model like tiny-en-q8) warm in RAM
voxsh daemon --model tiny-en-q8

# Inspect or stop from another terminal
voxsh daemon --status
voxsh daemon --stop
```

`voxsh listen` automatically detects the warm daemon when serving the requested model and falls back transparently to in-process inference otherwise. Pass `-v` / `--verbose` to `voxsh listen` to inspect inference timing on `stderr`.

---

## Modes & Key Features

### Dual Mode: `agent` vs `shell`

- **`--mode agent` (default):** Strips speech fillers (`um`, `uh`, `erm`), fixes developer homophones (`get status` → `git status`), and snaps spoken filenames/branches (`cargo dot toml` → `Cargo.toml`, `source slash safety dot rs` → `src/safety.rs`) for terminal coding agents like Claude Code, Codex, and OpenCode.
- **`--mode shell`:** Translates spoken intent into a shell one-liner using an optional local OpenAI-compatible LLM endpoint (Ollama / `llama.cpp` server configured in `config.toml`), with a fast deterministic offline fallback when no local LLM is running.

### Repo-Aware Jargon & Context

Before transcription, `voxsh` performs a lightweight scan of `cwd` (current Git branch, `git status --short` modified paths, top-level files, and `Cargo.toml` / `package.json` / `pyproject.toml` / `Makefile` keywords). It passes those identifiers into Whisper's `<|startofprev|>` initial prompt window and snaps mangled tokens back to exact repo matches. Pass `--no-context` to disable.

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
