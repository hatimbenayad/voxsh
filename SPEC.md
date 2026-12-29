# `voxsh` — Technical Specification & Architecture (`SPEC.md`)

> **100% local, cross-platform, sub-second Voice-to-Terminal CLI with repo-aware dictation and live shell-buffer injection.**

---

## 1. Core Design Principles (Non-Negotiable)

1. **100% Local-First:** Zero mandatory paid APIs, zero cloud telemetry, zero network calls during transcription. Runs completely offline after `voxsh init`.
2. **Never Blind-Execute:** `voxsh` MUST ONLY inject text into the user's active shell line buffer. The user always visually inspects, optionally edits, and manually presses `Enter`.
3. **Anti-Bloat Single Binary:** Pure Rust CLI binary. No Electron, no Tauri, no Node.js runtime, no Python runtime, and no external C++/LLVM/ONNX Runtime installation required to compile or run.
4. **Cross-Platform First:** Compiles cleanly and runs natively on **Windows (MSVC)**, **Linux**, and **macOS**.
5. **Strict `stdout` / `stderr` Isolation:** During `voxsh listen`, `stdout` is strictly reserved for the final clean injected text (no ANSI escape sequences, no logs, no spinners). Every status line, recording indicator, VAD state, and safety warning goes exclusively to `stderr`.

---

## 2. CLI Interface (`clap` Derive)

```text
voxsh <COMMAND>
```

| Command | Arguments / Flags | Behavior |
|---|---|---|
| `voxsh init` | `[--model <name>]` `[--force]` `[--list]` | Downloads the selected local quantized STT model (GGUF or safetensors + `config.json` + `tokenizer.json`) into the OS data directory (`directories::ProjectDirs`) with an `indicatif` progress bar and SHA-256 verification. Default model: `large-v3-turbo-q4` (Whisper Large-v3-Turbo Q4_0 GGUF, ~441 MB). Neural Silero VAD v5 weights are embedded directly in the binary. |
| `voxsh listen` | `[--mode agent\|shell]` `[--max-seconds <n>]` `[--no-context]` `[--model <name>]` `[--input-wav <path>]` `[--verbose]` | Captures 16 kHz mono `f32` audio via `cpal` + `rubato`, auto-stops on end-of-speech via Silero VAD (or manual stop on `Enter`/`Ctrl+C`), transcribes locally (using the warm loopback daemon if running, or direct in-process inference), applies repo-aware prompt biasing and fuzzy token snapping, optionally translates to a guarded shell one-liner (`shell` mode), and prints **only** the final text to `stdout`. |
| `voxsh daemon` | `[--model <name>]` `[--status]` `[--stop]` `[--idle-secs <n>]` | Optional pure-Rust loopback daemon (`127.0.0.1`, per-session random auth token) that keeps the Whisper model warm in memory so repeated hotkey presses eliminate disk-load latency. |
| `voxsh hook` | `<powershell\|zsh\|bash\|fish>` `[--key <chord>]` `[--mode agent\|shell]` | Prints a copy-pasteable shell integration script that binds a non-conflicting hotkey (default: `Ctrl+G`, configurable e.g. `Alt+V`) to invoke `voxsh listen` and insert `stdout` directly into the live editable shell line buffer without executing it. |
| `voxsh doctor` | — | Audits audio input devices (`cpal`), downloaded models and SHA-256 integrity, Silero VAD readiness, compute/GPU acceleration backend (CUDA / Metal / Accelerate / MKL / CPU + detected GPU hardware), optional local LLM endpoint reachability, and shell integration status. |
| `voxsh config` | `[--init]` `[--path]` `[--reset]` | Prints the active TOML configuration, shows the config file path, or writes a documented default config file (`~/.config/voxsh/config.toml` or OS standard `ProjectDirs` config path). |

---

## 3. Data Flow & Pipeline

```text
  [Hotkey: Ctrl+G / Alt+V]
             │
             ▼
  ┌──────────────────────────┐     ┌──────────────────────────────────┐
  │ 1. Repo Context Scanner  │     │ 2. Audio Capture + Silero VAD    │
  │    (src/context.rs)      │     │    (src/audio.rs)                │
  │    <20 ms cwd scan:      │     │    cpal -> mono -> 16kHz rubato  │
  │    git branch, status,   │     │    Silero VAD v5 auto-stop +     │
  │    manifest keywords     │     │    Enter / Ctrl+C manual stop    │
  └────────────┬─────────────┘     └────────────────┬─────────────────┘
               │ initial_prompt + lexicon           │ Vec<f32> (16 kHz)
               ▼                                    ▼
  ┌───────────────────────────────────────────────────────────────────┐
  │ 3. Local STT Inference (src/stt.rs)                               │
  │    Pure-Rust Candle Whisper (GGUF quantized & safetensors)        │
  │    Slaney Mel Filterbank (80 / 128 bins) + <|startofprev|> bias   │
  └──────────────────────────────┬────────────────────────────────────┘
                                 │ raw transcript
                                 ▼
  ┌───────────────────────────────────────────────────────────────────┐
  │ 4. Post-Processing & Mode Routing                                 │
  │    - Filler removal ("um", "uh", "er")                            │
  │    - Fuzzy repo token snapper (filenames, branches, crates)       │
  │    - agent mode: clean developer prompt                           │
  │    - shell mode: local OpenAI-compatible LLM (Ollama / llama.cpp) │
  │                  or deterministic NL -> shell fallback            │
  └──────────────────────────────┬────────────────────────────────────┘
                                 │ candidate text
                                 ▼
  ┌───────────────────────────────────────────────────────────────────┐
  │ 5. Deterministic Safety Guard (src/safety.rs — shell mode)        │
  │    Detects destructive patterns (rm -rf, git push --force, etc.)  │
  │    -> stderr warning + `# [voxsh WARNING: destructive] ` prefix   │
  └──────────────────────────────┬────────────────────────────────────┘
                                 │ clean text -> stdout
                                 ▼
  [Shell Hook inserts into live line buffer — cursor stays active]
```

---

## 4. Key Differentiators

### 4.1 Repo-Aware Jargon & Context (`src/context.rs`)
- Runs a fast, bounded (<20 ms target) inspection of the current working directory (`cwd`):
  - Active Git branch (`git rev-parse --abbrev-ref HEAD`, or direct `.git/HEAD` read to avoid process overhead when possible)
  - Modified/untracked paths (`git status --porcelain`)
  - Top-level manifest & project signals (`Cargo.toml`, `package.json`, `pyproject.toml`, `go.mod`, `Makefile`, `docker-compose.yml`, etc.), extracting dependency/package names and stack keywords (e.g., `cargo`, `tokio`, `pytest`, `pnpm`).
- Feeds extracted identifiers into Whisper's `<|startofprev|>` initial prompt window for decoding bias.
- Applies a deterministic post-processor using normalized edit / Jaro-Winkler similarity (`strsim`) plus spoken-punctuation normalization (e.g., `"source slash safety dot rs"` -> `src/safety.rs`, `"cargo dot toml"` -> `Cargo.toml`) to snap mangled tokens to exact repository matches.

### 4.2 Dual Mode (`agent` vs `shell`)
- **`agent` mode (default):** Strips conversational fillers (`um`, `uh`, `erm`, `ah`), normalizes whitespace, snaps repo paths/symbols, and emits clean prose ready to paste into terminal AI coding agents (Claude Code, Codex, OpenCode, Aider).
- **`shell` mode:** Converts spoken intent into a single shell command:
  1. If `llm.endpoint` is configured and reachable (e.g. `http://127.0.0.1:11434/v1/chat/completions` for Ollama or `llama-server`), queries the local OpenAI-compatible chat endpoint with OS/shell/repo context and extracts the bare command.
  2. If no local LLM is configured or running, transparently falls back to a fast, deterministic natural-language-to-shell pattern translator covering common `git`, `cargo`, `npm`/`pnpm`, `pytest`, `docker`, filesystem, and search workflows.

### 4.3 Deterministic Safety Guard (`src/safety.rs`)
- Always executes in `shell` mode before `stdout` emission (even if the command originated from a local LLM).
- Matches destructive patterns across POSIX shells and PowerShell:
  - `rm -rf`, `rm -fr`, `rm -r -f`, `Remove-Item ... -Recurse -Force`
  - `git push --force`, `git push -f`, `git push --force-with-lease` (note: `--force` / `-f` flagged)
  - `git reset --hard`, `git clean -fd` / `-fdx`
  - `dd if=`
  - `mkfs` (`mkfs.ext4`, `mkfs.*`)
  - `DROP TABLE`, `DROP DATABASE`, `TRUNCATE TABLE`
  - `chmod -R 777`
  - Raw block-device overwrites (`> /dev/sd*`, `> /dev/nvme*`), fork bombs (`:(){:|:&};:`), Windows `format` / `diskpart`
- On match:
  - Emits a high-visibility warning with matched rule name(s) to `stderr`.
  - Prefixes the emitted command with `# [voxsh WARNING: destructive] ` so that even an accidental `Enter` is a no-op comment in PowerShell, Zsh, Bash, and Fish.

---

## 5. Tech Stack & Module Layout

### Crate Selection Rationale
- **STT Engine:** `candle-core`, `candle-nn`, `candle-transformers` (v0.11), `tokenizers` (v1.0) — 100% pure Rust Whisper inference supporting both quantized GGUF (`whisper-large-v3-turbo-q4_0.gguf`, `model-tiny-en-q80.gguf`) and safetensors models, with optional `cuda`, `metal`, `accelerate`, and `mkl` Cargo features. Eliminates LLVM/`libclang`/CMake build friction on Windows MSVC.
- **Audio & VAD:** `cpal` (cross-platform audio I/O), `rubato` (high-quality resampling to 16 kHz mono `f32`), `rustvani-vad` (pure-Rust Silero VAD v5 with bundled weights and SIMD acceleration).
- **CLI & UX:** `clap` (derive), `indicatif` (progress bars on `stderr`), `directories` (XDG / macOS / Windows standard paths), `ctrlc` (graceful manual stop).
- **Networking & Integrity:** `ureq` with OS `native-tls` (SChannel / Security.framework / OpenSSL) for small binary footprint, `sha2` for SHA-256 verification.
- **Config, Context & Safety:** `serde`, `serde_json`, `toml`, `strsim`, `regex`, `anyhow`.

### Module Layout

```text
src/
├── main.rs         # CLI entrypoint & command dispatch
├── lib.rs          # Library re-exports for unit & integration tests
├── cli.rs          # clap derive CLI definitions
├── config.rs       # TOML config schema, loading, defaults, ProjectDirs paths
├── audio.rs        # cpal mic capture, mono downmix, 16kHz resampling, Silero VAD, WAV loader
├── daemon.rs       # Optional loopback warm-model daemon (127.0.0.1 + session token)
├── model.rs        # Model registry, streaming download with indicatif, SHA-256 verification
├── stt.rs          # SttEngine trait, Candle Whisper (GGUF & safetensors), Slaney mel filterbank
├── context.rs      # Sub-20ms repo scanner (git + manifests) + filler stripper + fuzzy token snapper
├── safety.rs       # Deterministic destructive-command scanner & comment-prefix guard
└── shell/
    ├── mod.rs      # Shell enum, hook dispatch, and shell-mode translator (local LLM + deterministic fallback)
    ├── powershell.rs
    ├── zsh.rs
    ├── bash.rs
    └── fish.rs
```

---

## 6. Model Registry

| Alias | Upstream Repo | Format | Mel Bins | Size | Notes |
|---|---|---|---|---|---|
| `large-v3-turbo-q4` *(default)* | `oxide-lab/whisper-large-v3-turbo-GGUF` | GGUF Q4_0 | 128 | ~441 MB | Best speed/accuracy balance (4 decoder layers, multilingual) |
| `large-v3-turbo-q8` | `oxide-lab/whisper-large-v3-turbo-GGUF` | GGUF Q8_0 | 128 | ~825 MB | Highest accuracy quantized Whisper Turbo |
| `tiny-en-q8` | `lmz/candle-whisper` | GGUF Q8_0 | 80 | ~40 MB | Ultra-fast CPU-friendly English model |
| `tiny-en-q4` | `lmz/candle-whisper` | GGUF Q4_0 | 80 | ~22 MB | Minimal footprint, great for CI & low-RAM laptops |
| `base-en` | `openai/whisper-base.en` | Safetensors | 80 | ~277 MB | OpenAI official English base model |
| `small-en` | `openai/whisper-small.en` | Safetensors | 80 | ~922 MB | OpenAI official English small model |

---

## 7. Shell Hook Specification

All hooks MUST:
1. Invoke `voxsh listen` while preserving `stderr` on the terminal (so the user sees recording/VAD status and safety warnings in real time) and capturing only `stdout`.
2. Insert the captured text at the current cursor position in the live line buffer without submitting the command.
3. Redraw the prompt cleanly and handle empty output or `Ctrl+C` cancellation gracefully.

- **PowerShell:** `Set-PSReadLineKeyHandler -Chord <key>` using `[Microsoft.PowerShell.PSConsoleReadLine]::Insert($text)`.
- **Zsh:** ZLE widget (`zle -N _voxsh_widget`) appending to `LBUFFER` and calling `zle redisplay`, bound via `bindkey`.
- **Bash:** `bind -x` function mutating `READLINE_LINE` and advancing `READLINE_POINT`.
- **Fish:** Function invoking `commandline -i -- $text` and `commandline -f repaint`, bound via `bind`.
