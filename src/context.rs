use regex::Regex;
use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;
use std::time::Instant;
use strsim::jaro_winkler;

/// Lightweight repository metadata scanned from `cwd` in <20ms.
#[derive(Debug, Clone, Default)]
pub struct RepoContext {
    pub repo_name: Option<String>,
    pub branch: Option<String>,
    pub modified_files: Vec<String>,
    pub project_files: Vec<String>,
    pub stack_keywords: Vec<String>,
    pub identifiers: Vec<String>,
    pub scan_ms: u128,
}

impl RepoContext {
    /// Scan `dir` for git branch, modified files, top-level project files, and manifest keywords.
    pub fn scan(dir: &Path) -> Self {
        let start = Instant::now();
        let mut ctx = Self::default();

        if let Some(name) = dir.file_name().and_then(|n| n.to_str()) {
            if !name.is_empty() {
                ctx.repo_name = Some(name.to_string());
            }
        }

        let has_git = find_git_dir(dir).is_some();
        if let Some(branch) = read_git_branch_fast(dir) {
            ctx.branch = Some(branch);
        }

        if has_git {
            ctx.modified_files = read_git_status_files(dir, 40);
        }

        let mut files = BTreeSet::new();
        let mut keywords = BTreeSet::new();
        let mut idents = BTreeSet::new();

        collect_dir_files(dir, "", 0, 2, 80, &mut files);
        for m in &ctx.modified_files {
            files.insert(m.clone());
        }

        inspect_manifests(dir, &mut keywords, &mut idents);

        if let Some(ref repo) = ctx.repo_name {
            idents.insert(repo.clone());
        }
        if let Some(ref br) = ctx.branch {
            idents.insert(br.clone());
            for part in br.split(['/', '-', '_']).filter(|s| s.len() >= 3) {
                idents.insert(part.to_string());
            }
        }
        for f in &files {
            idents.insert(f.clone());
            if let Some(base) = Path::new(f).file_name().and_then(|s| s.to_str()) {
                idents.insert(base.to_string());
            }
        }
        for kw in &keywords {
            idents.insert(kw.clone());
        }

        ctx.project_files = files.into_iter().collect();
        ctx.stack_keywords = keywords.into_iter().collect();
        ctx.identifiers = idents.into_iter().collect();
        ctx.scan_ms = start.elapsed().as_millis();
        ctx
    }

    /// Format a compact Whisper `<|startofprev|>` initial prompt biasing the decoder
    /// toward active repository branch names, modified paths, and stack terminology.
    pub fn build_initial_prompt(&self, max_chars: usize) -> String {
        if max_chars == 0 {
            return String::new();
        }

        let mut parts = Vec::new();
        if let Some(ref repo) = self.repo_name {
            parts.push(format!("Repository {repo}"));
        }
        if let Some(ref branch) = self.branch {
            parts.push(format!("branch {branch}"));
        }
        if !self.stack_keywords.is_empty() {
            let stack = self
                .stack_keywords
                .iter()
                .take(12)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            parts.push(format!("stack: {stack}"));
        }

        let mut prioritized_files = Vec::new();
        for f in &self.modified_files {
            if !prioritized_files.contains(f) {
                prioritized_files.push(f.clone());
            }
        }
        for f in &self.project_files {
            if prioritized_files.len() >= 14 {
                break;
            }
            if !prioritized_files.contains(f) {
                prioritized_files.push(f.clone());
            }
        }
        if !prioritized_files.is_empty() {
            parts.push(format!("files: {}", prioritized_files.join(", ")));
        }

        let joined = parts.join(". ");
        if joined.len() <= max_chars {
            joined
        } else {
            let mut end = max_chars;
            while !joined.is_char_boundary(end) && end > 0 {
                end -= 1;
            }
            joined[..end].trim_end_matches([',', ' ', '.']).to_string()
        }
    }
}

/// Strip speech fillers, normalize spoken filenames/paths, and deterministically snap
/// mangled tokens to exact repository matches.
pub fn post_process_transcript(
    raw: &str,
    ctx: Option<&RepoContext>,
    fuzzy_threshold: f64,
) -> String {
    let mut text = strip_fillers(raw);
    if text.is_empty() {
        return text;
    }

    text = normalize_spoken_paths(&text);
    text = fix_dev_homophones(&text);

    if let Some(repo) = ctx {
        text = snap_repo_tokens(&text, repo, fuzzy_threshold);
    }

    collapse_whitespace(&text)
}

/// Remove common spoken disfluencies ("um", "uh", "erm", "uhh") without harming code identifiers.
pub fn strip_fillers(input: &str) -> String {
    static FILLER_RE: OnceLock<Regex> = OnceLock::new();
    let re = FILLER_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:^|[\s,]+)\b(?:u+h+m*|u+m+|e+r+m*|a+h+|h+m+)\b(?:[,.]+)?(?:\s+|$)")
            .expect("valid filler regex")
    });

    let mut current = input.to_string();
    for _ in 0..3 {
        let next = re.replace_all(&current, " ").to_string();
        if next == current {
            break;
        }
        current = next;
    }
    collapse_whitespace(&current)
}

/// Convert spoken developer path patterns such as `cargo dot toml` or `source slash safety dot rs`
/// into idiomatic filenames (`cargo.toml`, `src/safety.rs`).
fn normalize_spoken_paths(input: &str) -> String {
    static SPOKEN_SLASH_RE: OnceLock<Regex> = OnceLock::new();
    static SPOKEN_DOT_EXT_RE: OnceLock<Regex> = OnceLock::new();

    let slash_re = SPOKEN_SLASH_RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(src|source|tests|test|lib|bin|docs|scripts|shell|feat|fix|chore|release)\s+slash\s+([a-z0-9._-]+)\b",
        )
        .expect("valid spoken slash regex")
    });

    let dot_ext_re = SPOKEN_DOT_EXT_RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b([a-z0-9_/-]+)\s+dot\s+(rs|toml|md|json|yaml|yml|py|ts|tsx|js|jsx|sh|ps1|zsh|bash|fish|lock|txt|env|go|cpp|hpp|c|h)\b",
        )
        .expect("valid spoken dot ext regex")
    });

    let step1 = slash_re.replace_all(input, |caps: &regex::Captures| {
        let dir = &caps[1];
        let rest = &caps[2];
        let norm_dir = if dir.eq_ignore_ascii_case("source") {
            "src"
        } else {
            dir
        };
        format!("{norm_dir}/{rest}")
    });

    let step2 = dot_ext_re.replace_all(&step1, |caps: &regex::Captures| {
        format!("{}.{}", &caps[1], caps[2].to_ascii_lowercase())
    });

    step2.into_owned()
}

/// Correct common STT dev-jargon homophones (e.g., smaller Whisper models frequently
/// transcribe spoken `git <subcommand>` as `get <subcommand>`).
fn fix_dev_homophones(input: &str) -> String {
    static GIT_HOMOPHONE_RE: OnceLock<Regex> = OnceLock::new();
    let re = GIT_HOMOPHONE_RE.get_or_init(|| {
        Regex::new(
            r"(?i)\bget\s+(status|diff|push|pull|commit|checkout|log|reset|branch|rebase|merge|stash|add|clone|fetch|clean|init|tag|cherry-pick)\b",
        )
        .expect("valid git homophone regex")
    });
    re.replace_all(input, "git $1").into_owned()
}

fn snap_repo_tokens(input: &str, ctx: &RepoContext, threshold: f64) -> String {
    if ctx.identifiers.is_empty() {
        return input.to_string();
    }

    let stopwords = common_english_words();

    // First pass: check bigrams for split branch/file names like "mvp core" -> "feat/mvp-core"
    // or "cargo toml" -> "Cargo.toml" or "safety rs" -> "src/safety.rs".
    let raw_tokens: Vec<&str> = input.split_whitespace().collect();
    let mut out_tokens: Vec<String> = Vec::with_capacity(raw_tokens.len());
    let mut i = 0;

    while i < raw_tokens.len() {
        if i + 1 < raw_tokens.len() {
            let (lead1, core1, trail1) = split_punct(raw_tokens[i]);
            let (lead2, core2, trail2) = split_punct(raw_tokens[i + 1]);
            if trail1.is_empty() && lead2.is_empty() && !core1.is_empty() && !core2.is_empty() {
                let dot_join = format!("{core1}.{core2}");
                let dash_join = format!("{core1}-{core2}");
                let slash_join = format!("{core1}/{core2}");

                // Prefer exact full repo path for spoken `stem ext` (e.g. "safety rs" -> "src/safety.rs")
                if is_code_extension(core2) {
                    if let Some(matched) = find_by_basename(&dot_join, ctx) {
                        out_tokens.push(format!("{lead1}{matched}{trail2}"));
                        i += 2;
                        continue;
                    }
                }

                if let Some(matched) = find_exact_case_insensitive(&dot_join, ctx)
                    .or_else(|| find_exact_case_insensitive(&slash_join, ctx))
                    .or_else(|| find_exact_case_insensitive(&dash_join, ctx))
                {
                    out_tokens.push(format!("{lead1}{matched}{trail2}"));
                    i += 2;
                    continue;
                }
            }
        }

        let (lead, core, trail) = split_punct(raw_tokens[i]);
        let snapped = snap_single_token(core, ctx, &stopwords, threshold);
        out_tokens.push(format!("{lead}{snapped}{trail}"));
        i += 1;
    }

    out_tokens.join(" ")
}

fn snap_single_token(
    token: &str,
    ctx: &RepoContext,
    stopwords: &HashSet<&'static str>,
    threshold: f64,
) -> String {
    if token.is_empty() {
        return String::new();
    }

    // 1. Basename match for spoken bare filename with extension (e.g. `Safety.rs` / `safety.rs`
    //    -> `src/safety.rs` when uniquely present in the repo, or `Cargo.toml` for top-level files).
    if token.contains('.') && !token.contains('/') && !token.contains('\\') {
        if let Some(exact_path) = find_by_basename(token, ctx) {
            return exact_path.to_string();
        }
    }

    // 2. Exact case-insensitive match against repo paths/branch/manifest names.
    if let Some(exact) = find_exact_case_insensitive(token, ctx) {
        if (looks_technical(token) || looks_technical(exact) || exact.eq_ignore_ascii_case(token))
            && exact != token
            && (exact.contains('.')
                || exact.contains('/')
                || exact.contains('-')
                || exact.contains('_')
                || exact.chars().any(|c| c.is_uppercase()))
        {
            return exact.to_string();
        }
    }

    // 3. Fuzzy snap for technical-looking tokens (length >= 5, not a stopword).
    let lower = token.to_ascii_lowercase();
    if lower.len() < 5 || stopwords.contains(lower.as_str()) {
        return token.to_string();
    }

    let token_is_tech = looks_technical(token);
    let effective_threshold = if token_is_tech {
        threshold
    } else {
        threshold.max(0.92)
    };

    let mut best: Option<(&str, f64)> = None;
    for candidate in &ctx.identifiers {
        // Only fuzzily snap to distinctively repo-specific tokens (paths, hyphenated/underscored
        // identifiers, branch names, crate names) — never short generic words.
        if candidate.len() < 5 || !looks_technical(candidate) {
            continue;
        }
        let cand_lower = candidate.to_ascii_lowercase();
        let len_diff = (cand_lower.len() as isize - lower.len() as isize).unsigned_abs();
        if len_diff > 4 {
            continue;
        }

        let score = jaro_winkler(&lower, &cand_lower);
        if score >= effective_threshold && best.is_none_or(|(_, prev)| score > prev) {
            best = Some((candidate.as_str(), score));
        }
    }

    if let Some((matched, _)) = best {
        if matched.contains('.') && !matched.contains('/') && !matched.contains('\\') {
            if let Some(full_path) = find_by_basename(matched, ctx) {
                return full_path.to_string();
            }
        }
        matched.to_string()
    } else {
        token.to_string()
    }
}

fn find_exact_case_insensitive<'a>(needle: &str, ctx: &'a RepoContext) -> Option<&'a str> {
    if let Some(ref branch) = ctx.branch {
        if branch.eq_ignore_ascii_case(needle) {
            return Some(branch.as_str());
        }
    }
    for f in &ctx.modified_files {
        if f.eq_ignore_ascii_case(needle) {
            return Some(f.as_str());
        }
    }
    for f in &ctx.project_files {
        if f.eq_ignore_ascii_case(needle) {
            return Some(f.as_str());
        }
    }
    for id in &ctx.identifiers {
        if id.eq_ignore_ascii_case(needle) {
            return Some(id.as_str());
        }
    }
    None
}

fn find_by_basename<'a>(basename: &str, ctx: &'a RepoContext) -> Option<&'a str> {
    let mut matches: Vec<&'a str> = ctx
        .project_files
        .iter()
        .filter(|p| {
            Path::new(p)
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|b| b.eq_ignore_ascii_case(basename))
        })
        .map(|s| s.as_str())
        .collect();

    if matches.len() == 1 {
        return Some(matches.remove(0));
    }
    // Prefer a modified file if there are multiple matches
    for m in &ctx.modified_files {
        if Path::new(m)
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|b| b.eq_ignore_ascii_case(basename))
        {
            return Some(m.as_str());
        }
    }
    None
}

fn looks_technical(s: &str) -> bool {
    s.contains('.')
        || s.contains('/')
        || s.contains('\\')
        || s.contains('_')
        || s.contains('-')
        || s.contains("::")
}

fn is_code_extension(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "rs" | "toml"
            | "md"
            | "json"
            | "yaml"
            | "yml"
            | "py"
            | "ts"
            | "tsx"
            | "js"
            | "jsx"
            | "sh"
            | "ps1"
            | "zsh"
            | "bash"
            | "fish"
            | "go"
            | "lock"
    )
}

fn split_punct(token: &str) -> (&str, &str, &str) {
    let bytes = token.as_bytes();
    let mut start = 0;
    while start < bytes.len() && matches!(bytes[start], b'(' | b'[' | b'{' | b'"' | b'\'' | b'`') {
        start += 1;
    }
    let mut end = bytes.len();
    while end > start
        && matches!(
            bytes[end - 1],
            b')' | b']' | b'}' | b'"' | b'\'' | b'`' | b',' | b';' | b':' | b'!' | b'?' | b'.'
        )
    {
        end -= 1;
    }
    (&token[..start], &token[start..end], &token[end..])
}

fn collapse_whitespace(s: &str) -> String {
    let joined = s.split_whitespace().collect::<Vec<_>>().join(" ");
    joined
        .replace(" ,", ",")
        .replace(" .", ".")
        .replace(" ?", "?")
        .replace(" !", "!")
        .trim()
        .to_string()
}

fn find_git_dir(start: &Path) -> Option<std::path::PathBuf> {
    let mut cur = Some(start);
    for _ in 0..8 {
        let dir = cur?;
        let dot_git = dir.join(".git");
        if dot_git.is_dir() {
            return Some(dot_git);
        }
        if dot_git.is_file() {
            if let Ok(content) = fs::read_to_string(&dot_git) {
                if let Some(rest) = content.trim().strip_prefix("gitdir:") {
                    let target = Path::new(rest.trim());
                    return Some(if target.is_absolute() {
                        target.to_path_buf()
                    } else {
                        dir.join(target)
                    });
                }
            }
        }
        cur = dir.parent();
    }
    None
}

fn read_git_branch_fast(dir: &Path) -> Option<String> {
    let git_dir = find_git_dir(dir)?;
    let head = fs::read_to_string(git_dir.join("HEAD")).ok()?;
    let trimmed = head.trim();
    if let Some(ref_path) = trimmed.strip_prefix("ref: refs/heads/") {
        return Some(ref_path.to_string());
    }
    if trimmed.len() >= 7 {
        return Some(trimmed[..7].to_string());
    }
    None
}

fn read_git_status_files(dir: &Path, limit: usize) -> Vec<String> {
    let output = Command::new("git")
        .args(["status", "--short", "--untracked-files=normal"])
        .current_dir(dir)
        .output();

    let Ok(out) = output else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    stdout
        .lines()
        .filter_map(|line| {
            if line.len() < 4 {
                return None;
            }
            let raw_path = line[3..].trim();
            // Handle rename lines: `old -> new`
            let path = raw_path
                .rsplit(" -> ")
                .next()
                .unwrap_or(raw_path)
                .trim_matches('"')
                .replace('\\', "/");
            if path.is_empty() {
                None
            } else {
                Some(path)
            }
        })
        .take(limit)
        .collect()
}

fn collect_dir_files(
    base: &Path,
    rel: &str,
    depth: usize,
    max_depth: usize,
    limit: usize,
    out: &mut BTreeSet<String>,
) {
    if out.len() >= limit {
        return;
    }
    let dir = if rel.is_empty() {
        base.to_path_buf()
    } else {
        base.join(rel)
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        if out.len() >= limit {
            break;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.')
            || matches!(
                name.as_str(),
                "target" | "node_modules" | "dist" | "build" | "__pycache__" | ".venv" | "venv"
            )
        {
            continue;
        }
        let path_str = if rel.is_empty() {
            name.clone()
        } else {
            format!("{rel}/{name}")
        };
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_file() {
            out.insert(path_str);
        } else if ft.is_dir() && depth < max_depth {
            collect_dir_files(base, &path_str, depth + 1, max_depth, limit, out);
        }
    }
}

fn inspect_manifests(dir: &Path, keywords: &mut BTreeSet<String>, idents: &mut BTreeSet<String>) {
    // Rust: Cargo.toml
    let cargo_toml = dir.join("Cargo.toml");
    if let Ok(raw) = fs::read_to_string(&cargo_toml) {
        keywords.insert("Rust".into());
        keywords.insert("cargo".into());
        if let Ok(val) = toml::from_str::<toml::Value>(&raw) {
            if let Some(pkg) = val
                .get("package")
                .and_then(|p| p.get("name"))
                .and_then(|n| n.as_str())
            {
                idents.insert(pkg.to_string());
            }
            if let Some(deps) = val.get("dependencies").and_then(|d| d.as_table()) {
                for key in deps.keys().take(20) {
                    keywords.insert(key.clone());
                }
            }
        }
    }

    // JavaScript / TypeScript: package.json
    let pkg_json = dir.join("package.json");
    if let Ok(raw) = fs::read_to_string(&pkg_json) {
        keywords.insert("Node.js".into());
        keywords.insert("npm".into());
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(name) = val.get("name").and_then(|n| n.as_str()) {
                idents.insert(name.to_string());
            }
            for section in ["dependencies", "devDependencies"] {
                if let Some(obj) = val.get(section).and_then(|d| d.as_object()) {
                    for key in obj.keys().take(15) {
                        keywords.insert(key.clone());
                    }
                }
            }
        }
    }

    // Python: pyproject.toml
    let pyproject = dir.join("pyproject.toml");
    if let Ok(raw) = fs::read_to_string(&pyproject) {
        keywords.insert("Python".into());
        keywords.insert("pytest".into());
        if let Ok(val) = toml::from_str::<toml::Value>(&raw) {
            if let Some(name) = val
                .get("project")
                .and_then(|p| p.get("name"))
                .and_then(|n| n.as_str())
            {
                idents.insert(name.to_string());
            }
        }
    }

    // Go: go.mod
    if dir.join("go.mod").exists() {
        keywords.insert("Go".into());
    }

    // Makefile
    let makefile = dir.join("Makefile");
    if let Ok(raw) = fs::read_to_string(&makefile) {
        keywords.insert("make".into());
        for line in raw.lines().take(60) {
            if let Some((target, _)) = line.split_once(':') {
                let t = target.trim();
                if !t.is_empty()
                    && !t.starts_with('.')
                    && !t.contains(' ')
                    && !t.contains('$')
                    && !t.contains('=')
                {
                    idents.insert(t.to_string());
                }
            }
        }
    }
}

fn common_english_words() -> HashSet<&'static str> {
    [
        "about", "after", "again", "against", "before", "build", "change", "check", "clean",
        "clear", "close", "commit", "could", "create", "debug", "delete", "deploy", "error",
        "every", "fetch", "files", "first", "found", "great", "hello", "index", "input", "issue",
        "just", "later", "lines", "local", "merge", "model", "never", "other", "output", "patch",
        "please", "print", "pull", "push", "quick", "quiet", "ready", "reset", "right", "running",
        "script", "search", "shell", "should", "simple", "small", "sound", "speak", "start",
        "state", "status", "still", "string", "style", "table", "tests", "thank", "their", "there",
        "these", "thing", "think", "those", "three", "today", "token", "total", "track", "under",
        "until", "update", "using", "value", "verify", "voice", "watch", "where", "which", "while",
        "without", "would", "write",
    ]
    .into_iter()
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_ctx() -> RepoContext {
        RepoContext {
            repo_name: Some("voxsh".into()),
            branch: Some("feat/mvp-core".into()),
            modified_files: vec!["src/safety.rs".into(), "Cargo.toml".into()],
            project_files: vec![
                "Cargo.toml".into(),
                "SPEC.md".into(),
                "src/main.rs".into(),
                "src/safety.rs".into(),
                "src/context.rs".into(),
            ],
            stack_keywords: vec!["Rust".into(), "cargo".into(), "candle-core".into()],
            identifiers: vec![
                "voxsh".into(),
                "feat/mvp-core".into(),
                "Cargo.toml".into(),
                "SPEC.md".into(),
                "src/main.rs".into(),
                "src/safety.rs".into(),
                "src/context.rs".into(),
                "safety.rs".into(),
                "context.rs".into(),
                "candle-core".into(),
            ],
            scan_ms: 2,
        }
    }

    #[test]
    fn strips_fillers_without_corrupting_words() {
        let out = strip_fillers("Um, please refactor, uh, the sum function and erm check auth.");
        assert_eq!(out, "please refactor the sum function and check auth.");
    }

    #[test]
    fn snaps_spoken_paths_and_fuzzy_filenames() {
        let ctx = sample_ctx();
        let raw = "Uh update source slash safety dot rs and cargo dot toml on feat/mvp-cor";
        let out = post_process_transcript(raw, Some(&ctx), 0.85);
        assert_eq!(out, "update src/safety.rs and Cargo.toml on feat/mvp-core");
    }

    #[test]
    fn snaps_bare_spoken_basename_and_bigram() {
        let ctx = sample_ctx();
        let out = post_process_transcript("inspect safety rs and spec md", Some(&ctx), 0.86);
        assert_eq!(out, "inspect src/safety.rs and SPEC.md");
        let out2 = post_process_transcript("Refactor Safety.rs now", Some(&ctx), 0.86);
        assert_eq!(out2, "Refactor src/safety.rs now");
    }

    #[test]
    fn fixes_git_dev_homophones() {
        let out = post_process_transcript("Show get status and get diff", None, 0.86);
        assert_eq!(out, "Show git status and git diff");
    }

    #[test]
    fn builds_compact_initial_prompt() {
        let ctx = sample_ctx();
        let prompt = ctx.build_initial_prompt(200);
        assert!(prompt.contains("voxsh"));
        assert!(prompt.contains("feat/mvp-core"));
        assert!(prompt.contains("src/safety.rs"));
        assert!(prompt.len() <= 200);
    }

    #[test]
    fn scans_real_temp_project_fast() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(
            tmp.path().join("Cargo.toml"),
            "[package]\nname = \"demo_crate\"\n[dependencies]\nclap = \"4\"\n",
        )
        .unwrap();
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::write(tmp.path().join("src/main.rs"), "fn main() {}").unwrap();
        let ctx = RepoContext::scan(tmp.path());
        assert!(ctx.stack_keywords.contains(&"Rust".to_string()));
        assert!(ctx.stack_keywords.contains(&"clap".to_string()));
        assert!(ctx.project_files.contains(&"src/main.rs".to_string()));
        assert!(ctx.scan_ms < 250);
    }
}
