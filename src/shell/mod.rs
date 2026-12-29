pub mod bash;
pub mod fish;
pub mod powershell;
pub mod zsh;

use crate::cli::{ListenMode, ShellKind};
use crate::config::Config;
use crate::context::RepoContext;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use std::time::Duration;

/// Normalized hotkey chord parsed from strings like `Ctrl+G`, `Alt+V`, `C-g`, `M-v`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyChord {
    pub modifier: Modifier,
    pub key: char,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modifier {
    Ctrl,
    Alt,
}

impl KeyChord {
    pub fn parse(raw: &str) -> Self {
        let cleaned = raw.trim();
        let lower = cleaned.to_ascii_lowercase();

        if let Some(rest) = lower
            .strip_prefix("ctrl+")
            .or_else(|| lower.strip_prefix("ctrl-"))
            .or_else(|| lower.strip_prefix("c-"))
            .or_else(|| lower.strip_prefix('^'))
        {
            if let Some(ch) = rest.chars().find(|c| c.is_ascii_alphabetic()) {
                return Self {
                    modifier: Modifier::Ctrl,
                    key: ch.to_ascii_lowercase(),
                };
            }
        }

        if let Some(rest) = lower
            .strip_prefix("alt+")
            .or_else(|| lower.strip_prefix("alt-"))
            .or_else(|| lower.strip_prefix("m-"))
        {
            if let Some(ch) = rest.chars().find(|c| c.is_ascii_alphabetic()) {
                return Self {
                    modifier: Modifier::Alt,
                    key: ch.to_ascii_lowercase(),
                };
            }
        }

        Self {
            modifier: Modifier::Ctrl,
            key: 'g',
        }
    }

    pub fn display_label(&self) -> String {
        let m = match self.modifier {
            Modifier::Ctrl => "Ctrl",
            Modifier::Alt => "Alt",
        };
        format!("{m}+{}", self.key.to_ascii_uppercase())
    }
}

/// Generate a copy-pasteable shell integration script that binds `key` to invoke
/// `voxsh listen` and insert `stdout` into the live shell buffer without executing it.
pub fn generate_hook(shell: ShellKind, key: &str, mode: ListenMode) -> String {
    let chord = KeyChord::parse(key);
    match shell {
        ShellKind::Powershell => powershell::render_hook(&chord, mode),
        ShellKind::Zsh => zsh::render_hook(&chord, mode),
        ShellKind::Bash => bash::render_hook(&chord, mode),
        ShellKind::Fish => fish::render_hook(&chord, mode),
    }
}

/// Generate a dual-hotkey shell integration script binding `agent_key` to `--mode agent`
/// and `shell_key` to `--mode shell` simultaneously.
pub fn generate_dual_hook(shell: ShellKind, agent_key: &str, shell_key: &str) -> String {
    let agent_chord = KeyChord::parse(agent_key);
    let shell_chord = KeyChord::parse(shell_key);
    match shell {
        ShellKind::Powershell => powershell::render_dual_hook(&agent_chord, &shell_chord),
        ShellKind::Zsh => zsh::render_dual_hook(&agent_chord, &shell_chord),
        ShellKind::Bash => bash::render_dual_hook(&agent_chord, &shell_chord),
        ShellKind::Fish => fish::render_dual_hook(&agent_chord, &shell_chord),
    }
}

/// Result of translating spoken intent into a shell one-liner (`--mode shell`).
#[derive(Debug, Clone)]
pub struct ShellTranslation {
    pub command: String,
    pub source: &'static str,
}

/// Translate spoken text to a shell command using an optional local OpenAI-compatible
/// endpoint (e.g. Ollama or `llama.cpp` server), falling back cleanly to deterministic
/// natural-language patterns when no local LLM is configured or reachable.
pub fn translate_to_shell_command(
    spoken: &str,
    ctx: Option<&RepoContext>,
    config: &Config,
) -> ShellTranslation {
    let trimmed = spoken.trim();
    if trimmed.is_empty() {
        return ShellTranslation {
            command: String::new(),
            source: "empty",
        };
    }

    if let Some(ref endpoint) = config.llm.endpoint {
        if !endpoint.trim().is_empty() {
            match query_local_llm(
                endpoint,
                &config.llm.model,
                config.llm.api_key.as_deref(),
                config.llm.timeout_secs,
                trimmed,
                ctx,
            ) {
                Ok(cmd) if !cmd.is_empty() => {
                    return ShellTranslation {
                        command: cmd,
                        source: "local-llm",
                    };
                }
                Ok(_) => {}
                Err(err) => {
                    eprintln!(
                        "[voxsh] local LLM unavailable ({err}); using deterministic fallback"
                    );
                }
            }
        }
    }

    ShellTranslation {
        command: deterministic_nl_to_shell(trimmed),
        source: "deterministic",
    }
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    temperature: f32,
    messages: Vec<ChatMessage<'a>>,
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: String,
}

fn query_local_llm(
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    timeout_secs: u64,
    spoken: &str,
    ctx: Option<&RepoContext>,
) -> anyhow::Result<String> {
    let os = std::env::consts::OS;
    let repo_hint = ctx.map(|c| c.build_initial_prompt(220)).unwrap_or_default();

    let system_prompt = format!(
        "You translate developer voice requests into a single concise shell command for {os}. \
         Output ONLY the raw single-line command with no markdown fences, no commentary, and no leading `$ `. \
         Context: {repo_hint}"
    );

    let payload = ChatRequest {
        model,
        temperature: 0.0,
        messages: vec![
            ChatMessage {
                role: "system",
                content: &system_prompt,
            },
            ChatMessage {
                role: "user",
                content: spoken,
            },
        ],
    };

    let tls = ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::NativeTls)
        .build();
    let agent = ureq::Agent::config_builder()
        .tls_config(tls)
        .timeout_global(Some(Duration::from_secs(timeout_secs.max(1))))
        .build()
        .new_agent();

    let mut req = agent.post(endpoint);
    if let Some(key) = api_key {
        if !key.trim().is_empty() {
            req = req.header("Authorization", &format!("Bearer {}", key.trim()));
        }
    }

    let mut resp = req.send_json(&payload)?;
    let body: ChatResponse = resp.body_mut().read_json()?;
    let raw = body
        .choices
        .into_iter()
        .next()
        .map(|c| c.message.content)
        .unwrap_or_default();

    Ok(clean_llm_command(&raw))
}

fn clean_llm_command(raw: &str) -> String {
    let mut lines: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("```"))
        .collect();
    if lines.is_empty() {
        return String::new();
    }
    let first = lines.remove(0);
    first
        .trim_matches('`')
        .trim_start_matches("$ ")
        .trim()
        .to_string()
}

/// Deterministic offline natural-language -> shell command mapper.
///
/// If the input already starts with a recognized CLI binary (e.g. `git`, `cargo`, `rm`),
/// it is normalized cleanly rather than mangled.
pub fn deterministic_nl_to_shell(input: &str) -> String {
    let trimmed = input.trim().trim_end_matches(['.', '!', '?']).trim();
    if trimmed.is_empty() {
        return String::new();
    }

    // Normalize spoken flags like "dash dash release" -> "--release", "dash rf" -> "-rf"
    let normalized = normalize_spoken_flags(trimmed);
    let lower = normalized.to_ascii_lowercase();

    // Direct CLI passthrough when user spoke an actual command verbatim
    if starts_with_known_command(&lower) {
        return normalized;
    }

    // Git patterns
    if matches!(
        lower.as_str(),
        "show git status" | "check git status" | "status" | "what changed"
    ) {
        return "git status".into();
    }
    if matches!(
        lower.as_str(),
        "show git diff" | "show diff" | "check diff" | "diff"
    ) {
        return "git diff".into();
    }
    if lower == "show staged diff" || lower == "staged diff" {
        return "git diff --staged".into();
    }
    if lower.contains("git log") || lower == "show recent commits" || lower == "recent commits" {
        return "git log --oneline -n 10".into();
    }
    if let Some(rest) = strip_any_prefix(
        &normalized,
        &[
            "create branch ",
            "create a new branch ",
            "new branch ",
            "checkout new branch ",
            "switch to new branch ",
        ],
    ) {
        let slug = rest.trim().replace(' ', "-");
        return format!("git checkout -b {slug}");
    }
    if let Some(rest) = strip_any_prefix(
        &normalized,
        &["switch to branch ", "checkout branch ", "switch to "],
    ) {
        return format!("git checkout {}", rest.trim());
    }
    if let Some(rest) = strip_any_prefix(
        &normalized,
        &[
            "commit with message ",
            "commit all with message ",
            "git commit message ",
        ],
    ) {
        let escaped = rest.trim().replace('"', "\\\"");
        return format!("git commit -m \"{escaped}\"");
    }
    if matches!(
        lower.as_str(),
        "stage everything" | "stage all" | "stage all changes" | "add all changes"
    ) {
        return "git add -A".into();
    }
    if matches!(
        lower.as_str(),
        "force push" | "force push current branch" | "git force push"
    ) {
        return "git push --force".into();
    }
    if matches!(
        lower.as_str(),
        "push changes" | "push to origin" | "push current branch"
    ) {
        return "git push".into();
    }
    if matches!(
        lower.as_str(),
        "pull latest" | "pull changes" | "pull from origin"
    ) {
        return "git pull".into();
    }
    if matches!(
        lower.as_str(),
        "hard reset" | "reset hard" | "discard all changes"
    ) {
        return "git reset --hard".into();
    }

    // Cargo / Rust patterns
    if matches!(
        lower.as_str(),
        "run tests" | "run cargo tests" | "run all tests" | "test everything"
    ) {
        return "cargo test".into();
    }
    if matches!(
        lower.as_str(),
        "build release" | "release build" | "compile release"
    ) {
        return "cargo build --release".into();
    }
    if matches!(lower.as_str(), "build project" | "build" | "compile") {
        return "cargo build".into();
    }
    if matches!(lower.as_str(), "run clippy" | "lint" | "check lints") {
        return "cargo clippy --all-targets".into();
    }
    if matches!(lower.as_str(), "format code" | "run rustfmt") {
        return "cargo fmt".into();
    }

    // Search & Filesystem patterns
    if let Some(rest) = strip_any_prefix(
        &normalized,
        &["search for ", "grep for ", "find occurrences of "],
    ) {
        let escaped = rest.trim().replace('"', "\\\"");
        return format!("rg \"{escaped}\"");
    }
    if let Some(rest) = strip_any_prefix(&normalized, &["find files named ", "find file "]) {
        return format!("find . -name \"*{}*\"", rest.trim());
    }
    if let Some(rest) = strip_any_prefix(
        &normalized,
        &[
            "force delete ",
            "force-delete ",
            "force remove ",
            "force-remove ",
            "recursively delete ",
        ],
    ) {
        return format!("rm -rf {}", rest.trim());
    }
    if let Some(rest) = strip_any_prefix(&normalized, &["delete file ", "remove file "]) {
        return format!("rm {}", rest.trim());
    }
    if let Some(rest) = strip_any_prefix(&normalized, &["create directory ", "make directory "]) {
        return format!("mkdir -p {}", rest.trim());
    }
    if matches!(
        lower.as_str(),
        "list files" | "list all files" | "show files"
    ) {
        return "ls -la".into();
    }

    // Docker / Python / JS quick patterns
    if matches!(
        lower.as_str(),
        "list docker containers" | "show running containers"
    ) {
        return "docker ps".into();
    }
    if matches!(lower.as_str(), "run pytest" | "run python tests") {
        return "pytest".into();
    }

    normalized
}

fn normalize_spoken_flags(input: &str) -> String {
    static DOUBLE_DASH_RE: OnceLock<Regex> = OnceLock::new();
    static SINGLE_DASH_RE: OnceLock<Regex> = OnceLock::new();

    let dd = DOUBLE_DASH_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:dash\s+dash|double\s+dash)\s+([a-z0-9-]+)\b").unwrap()
    });
    let sd = SINGLE_DASH_RE
        .get_or_init(|| Regex::new(r"(?i)\b(?:dash|minus)\s+([a-z]{1,3})\b").unwrap());

    let step1 = dd.replace_all(input, "--$1");
    let step2 = sd.replace_all(&step1, "-$1");
    step2.into_owned()
}

fn starts_with_known_command(lower: &str) -> bool {
    let first = lower.split_whitespace().next().unwrap_or("");
    matches!(
        first,
        "git"
            | "cargo"
            | "rustc"
            | "npm"
            | "pnpm"
            | "yarn"
            | "bun"
            | "npx"
            | "python"
            | "python3"
            | "pytest"
            | "uv"
            | "pip"
            | "docker"
            | "kubectl"
            | "make"
            | "cmake"
            | "rg"
            | "grep"
            | "find"
            | "fd"
            | "ls"
            | "cd"
            | "cat"
            | "rm"
            | "mv"
            | "cp"
            | "mkdir"
            | "chmod"
            | "chown"
            | "dd"
            | "mkfs"
            | "curl"
            | "ssh"
            | "gh"
            | "go"
            | "remove-item"
            | "get-childitem"
    )
}

fn strip_any_prefix<'a>(s: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    let lower = s.to_ascii_lowercase();
    for p in prefixes {
        if lower.starts_with(p) {
            return Some(&s[p.len()..]);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_key_chords() {
        assert_eq!(
            KeyChord::parse("Ctrl+G"),
            KeyChord {
                modifier: Modifier::Ctrl,
                key: 'g'
            }
        );
        assert_eq!(
            KeyChord::parse("Alt+V"),
            KeyChord {
                modifier: Modifier::Alt,
                key: 'v'
            }
        );
        assert_eq!(
            KeyChord::parse("M-x"),
            KeyChord {
                modifier: Modifier::Alt,
                key: 'x'
            }
        );
    }

    #[test]
    fn translates_common_nl_intents() {
        assert_eq!(deterministic_nl_to_shell("show git status."), "git status");
        assert_eq!(
            deterministic_nl_to_shell("create branch feat/audio-vad"),
            "git checkout -b feat/audio-vad"
        );
        assert_eq!(
            deterministic_nl_to_shell("commit with message fix audio capture"),
            "git commit -m \"fix audio capture\""
        );
        assert_eq!(deterministic_nl_to_shell("run tests"), "cargo test");
        assert_eq!(
            deterministic_nl_to_shell("force delete target"),
            "rm -rf target"
        );
        assert_eq!(
            deterministic_nl_to_shell("git push dash dash force origin main"),
            "git push --force origin main"
        );
    }

    #[test]
    fn cleans_llm_markdown_fence() {
        let raw = "```bash\n$ git status --short\n```";
        assert_eq!(clean_llm_command(raw), "git status --short");
    }

    #[test]
    fn generates_hooks_for_all_shells() {
        for shell in [
            ShellKind::Powershell,
            ShellKind::Zsh,
            ShellKind::Bash,
            ShellKind::Fish,
        ] {
            let script = generate_hook(shell, "Alt+V", ListenMode::Agent);
            assert!(script.contains("voxsh listen"));
            assert!(script.contains("--mode agent"));

            let dual = generate_dual_hook(shell, "Ctrl+G", "Alt+G");
            assert!(dual.contains("voxsh listen"));
            assert!(dual.contains("agent"));
            assert!(dual.contains("shell"));
        }
    }
}
