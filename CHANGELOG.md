# Changelog

All notable changes to `voxsh` are documented in this file.

## [v0.2.0] - 2026-12-29

Inaugural public release combining the complete MVP architecture with v0.2 ergonomics, repo symbol intelligence, and warm-daemon performance.

### Highlights
- **100% Local Pure-Rust CLI & Daemon (~11 MB binary):** Zero cloud APIs, zero telemetry, zero mandatory C++/LLVM/`libclang`/ONNX Runtime dependencies; compiles and runs natively on Windows (MSVC), Linux, and macOS.
- **Local Whisper Inference (`src/stt.rs`, `src/model.rs`):**
  - Pure-Rust Candle Whisper supporting quantized GGUF (`large-v3-turbo-q4`, `large-v3-turbo-q8`, `small-q4`, `base-q8`, `base-q4`, `tiny-en-q8`, `tiny-en-q4`) and Safetensors (`base-en`, `small-en`) models with `indicatif` progress bars and SHA-256 verification.
  - Exact 80/128-bin Slaney mel filterbanks, `<|startoftranscript|>` no-speech calibration, multi-token repetition-loop trimming, and optional GPU/BLAS feature flags (`cuda`, `metal`, `accelerate`, `mkl`).
- **Audio Capture, Neural VAD & Calibration (`src/audio.rs`):**
  - Cross-platform `cpal` capture, `rubato` 16 kHz resampling, bundled pure-Rust Silero VAD v5 end-of-speech detection, manual `Enter`/`Ctrl+C` stop, `--beep` cues, `--input-wav` offline mode, and `voxsh doctor --mic-test`.
- **Optional Warm-Model Loopback Daemon (`src/daemon.rs`):**
  - `voxsh daemon [--background] [--status] [--stop] [--idle-secs N]` and `[daemon].auto_start` keep Whisper resident on `127.0.0.1` with a per-session random SHA-256 token for sub-second dictation turnaround.
- **Repo-Aware Jargon, Symbols & Custom Vocab (`src/context.rs`):**
  - Parallel background scanning of Git branch, `git status --short`, top-level manifests (`Cargo.toml`, `package.json`, `pyproject.toml`, `go.mod`, `Makefile`), and up to 250 top-level source symbols.
  - Filler stripping, CLI homophone correction (`git`, `kubectl`, `pytest`, `rustfmt`, `node_modules`), multi-word spoken symbol snapping (`"guard shell command"` -> `guard_shell_command`), fuzzy path snapping, and `[context].custom_vocab`.
- **Dual Mode, Live Shell Buffer Hooks & Deterministic Safety Guard (`src/shell/*`, `src/safety.rs`):**
  - Non-executing single (`Ctrl+G`) and dual (`--dual`: `Ctrl+G` agent + `Alt+G` shell) hooks for PowerShell, Zsh, Bash, and Fish with strict `stdout`/`stderr` isolation.
  - Optional local OpenAI-compatible LLM (`shell` mode) with deterministic offline NL-to-shell fallback.
  - Destructive-command guard (`rm -rf`, `Remove-Item -Recurse -Force`, `git push --force`/`-f`, `git reset --hard`, `git clean -fdx`, `dd if=`, `mkfs`, `DROP TABLE`, `chmod -R 777`, block-device redirects, fork bombs) prefixing commands with `# [voxsh WARNING: destructive] `.
