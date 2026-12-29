use regex::Regex;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;
use std::time::Instant;
use strsim::jaro_winkler;

/// Options controlling repository context scanning.
#[derive(Debug, Clone)]
pub struct ScanOptions {
    pub extract_symbols: bool,
    pub custom_vocab: Vec<String>,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            extract_symbols: true,
            custom_vocab: Vec::new(),
        }
    }
}

/// Lightweight repository metadata scanned from `cwd`.
#[derive(Debug, Clone, Default)]
pub struct RepoContext {
    pub repo_name: Option<String>,
    pub branch: Option<String>,
    pub modified_files: Vec<String>,
    pub project_files: Vec<String>,
    pub stack_keywords: Vec<String>,
    pub symbols: Vec<String>,
    pub custom_vocab: Vec<String>,
    pub identifiers: Vec<String>,
    pub scan_ms: u128,
}

impl RepoContext {
    /// Scan `dir` with default options (symbols enabled, empty custom vocab).
    pub fn scan(dir: &Path) -> Self {
        Self::scan_with_options(dir, &ScanOptions::default())
    }

    /// Scan `dir` for git branch, modified files, top-level project files, manifest keywords,
    /// top-level source symbols, and user-provided custom vocabulary.
    pub fn scan_with_options(dir: &Path, opts: &ScanOptions) -> Self {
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
        let mut symbols = BTreeSet::new();

        collect_dir_files(dir, "", 0, 2, 80, &mut files);
        for m in &ctx.modified_files {
            if !m.ends_with('/') {
                files.insert(m.clone());
            }
        }

        inspect_manifests(dir, &mut keywords, &mut idents);

        if opts.extract_symbols {
            collect_source_symbols(dir, &ctx.modified_files, &files, 250, &mut symbols);
        }

        let mut custom = BTreeSet::new();
        for term in &opts.custom_vocab {
            let trimmed = term.trim();
            if !trimmed.is_empty() {
                custom.insert(trimmed.to_string());
                idents.insert(trimmed.to_string());
            }
        }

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
        for sym in &symbols {
            idents.insert(sym.clone());
        }

        ctx.project_files = files.into_iter().collect();
        ctx.stack_keywords = keywords.into_iter().collect();
        ctx.symbols = symbols.into_iter().collect();
        ctx.custom_vocab = custom.into_iter().collect();
        ctx.identifiers = idents.into_iter().collect();
        ctx.scan_ms = start.elapsed().as_millis();
        ctx
    }

    /// Format a compact Whisper `<|startofprev|>` initial prompt biasing the decoder
    /// toward active repository branch names, modified paths, symbols, custom vocab, and stack terminology.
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
        if !self.custom_vocab.is_empty() {
            let vocab = self
                .custom_vocab
                .iter()
                .take(12)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            parts.push(format!("terms: {vocab}"));
        }
        if !self.stack_keywords.is_empty() {
            let stack = self
                .stack_keywords
                .iter()
                .take(10)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            parts.push(format!("stack: {stack}"));
        }

        let mut prioritized_files = Vec::new();
        for f in &self.modified_files {
            if !f.ends_with('/') && !prioritized_files.contains(f) {
                prioritized_files.push(f.clone());
            }
        }
        for f in &self.project_files {
            if prioritized_files.len() >= 12 {
                break;
            }
            if !prioritized_files.contains(f) {
                prioritized_files.push(f.clone());
            }
        }
        if !prioritized_files.is_empty() {
            parts.push(format!("files: {}", prioritized_files.join(", ")));
        }

        if !self.symbols.is_empty() {
            let syms = self
                .symbols
                .iter()
                .take(12)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            parts.push(format!("symbols: {syms}"));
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

/// Strip speech fillers, normalize spoken filenames/paths, fix developer homophones,
/// and deterministically snap spoken symbols/filenames/custom-vocab to exact repo matches.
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
        text = snap_spoken_symbols(&text, repo);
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
/// transcribe spoken `git <subcommand>` as `get <subcommand>`, `kubectl` as `cube control`, etc.).
fn fix_dev_homophones(input: &str) -> String {
    static GIT_HOMOPHONE_RE: OnceLock<Regex> = OnceLock::new();
    static KUBECTL_RE: OnceLock<Regex> = OnceLock::new();
    static PYTEST_RE: OnceLock<Regex> = OnceLock::new();
    static RUSTFMT_RE: OnceLock<Regex> = OnceLock::new();
    static NODE_MODULES_RE: OnceLock<Regex> = OnceLock::new();

    let git_re = GIT_HOMOPHONE_RE.get_or_init(|| {
        Regex::new(
            r"(?i)\bget\s+(status|diff|push|pull|commit|checkout|log|reset|branch|rebase|merge|stash|add|clone|fetch|clean|init|tag|cherry-pick)\b",
        )
        .expect("valid git homophone regex")
    });
    let kubectl_re = KUBECTL_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:cube|kube)\s+(?:ctl|control|cuddle)\b").expect("valid kubectl regex")
    });
    let pytest_re = PYTEST_RE
        .get_or_init(|| Regex::new(r"(?i)\b(?:pie|pi)\s+test\b").expect("valid pytest re"));
    let rustfmt_re = RUSTFMT_RE
        .get_or_init(|| Regex::new(r"(?i)\brust\s+f\s*m\s*t\b").expect("valid rustfmt re"));
    let node_mods_re = NODE_MODULES_RE
        .get_or_init(|| Regex::new(r"(?i)\bnode\s+modules\b").expect("valid node_modules re"));

    let s = git_re.replace_all(input, "git $1");
    let s = kubectl_re.replace_all(&s, "kubectl");
    let s = pytest_re.replace_all(&s, "pytest");
    let s = rustfmt_re.replace_all(&s, "rustfmt");
    let s = node_mods_re.replace_all(&s, "node_modules");
    s.into_owned()
}

/// Snap multi-word spoken phrases to exact repo symbols and multi-part custom vocabulary terms
/// (e.g. `"guard shell command"` -> `guard_shell_command`, `"repo context"` -> `RepoContext`,
/// `"ps read line"` -> `PSReadLine`).
fn snap_spoken_symbols(input: &str, ctx: &RepoContext) -> String {
    if ctx.symbols.is_empty() && ctx.custom_vocab.is_empty() {
        return input.to_string();
    }

    // Build lookup map from lowercased space-separated word sequence (len 2..=4) -> canonical symbol
    let mut phrase_map: HashMap<Vec<String>, &str> = HashMap::new();
    for term in ctx.custom_vocab.iter().chain(ctx.symbols.iter()) {
        let parts = split_identifier_words(term);
        if parts.len() >= 2 && parts.len() <= 4 {
            phrase_map.entry(parts).or_insert(term.as_str());
        }
    }
    if phrase_map.is_empty() {
        return input.to_string();
    }

    let tokens: Vec<&str> = input.split_whitespace().collect();
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0;

    while i < tokens.len() {
        let mut matched_len = 0usize;
        let mut replacement: Option<String> = None;

        // Longest-match first (4 down to 2 words)
        for win in (2..=4).rev() {
            if i + win > tokens.len() {
                continue;
            }
            let (lead_first, _, _) = split_punct(tokens[i]);
            let (_, _, trail_last) = split_punct(tokens[i + win - 1]);

            let mut valid = true;
            let mut key = Vec::with_capacity(win);
            for offset in 0..win {
                let (l, core, t) = split_punct(tokens[i + offset]);
                if (offset > 0 && !l.is_empty())
                    || (offset + 1 < win && !t.is_empty())
                    || core.is_empty()
                {
                    valid = false;
                    break;
                }
                key.push(core.to_ascii_lowercase());
            }

            if valid {
                if let Some(&sym) = phrase_map.get(&key) {
                    matched_len = win;
                    replacement = Some(format!("{lead_first}{sym}{trail_last}"));
                    break;
                }
            }
        }

        if let Some(rep) = replacement {
            out.push(rep);
            i += matched_len;
        } else {
            out.push(tokens[i].to_string());
            i += 1;
        }
    }

    out.join(" ")
}

/// Split snake_case, kebab-case, camelCase, and PascalCase identifiers into lowercased words.
/// Example: `guard_shell_command` -> `["guard", "shell", "command"]`,
/// `PSReadLine` -> `["ps", "read", "line"]`, `RepoContext` -> `["repo", "context"]`.
pub fn split_identifier_words(ident: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = ident.chars().collect();

    for (idx, &ch) in chars.iter().enumerate() {
        if matches!(ch, '_' | '-' | '/' | '.') {
            if !current.is_empty() {
                words.push(current.to_ascii_lowercase());
                current.clear();
            }
            continue;
        }

        let prev_lower = idx > 0 && chars[idx - 1].is_ascii_lowercase();
        let next_lower = idx + 1 < chars.len() && chars[idx + 1].is_ascii_lowercase();
        let prev_upper = idx > 0 && chars[idx - 1].is_ascii_uppercase();

        if ch.is_ascii_uppercase()
            && !current.is_empty()
            && (prev_lower || (prev_upper && next_lower))
        {
            words.push(current.to_ascii_lowercase());
            current.clear();
        }
        current.push(ch);
    }

    if !current.is_empty() {
        words.push(current.to_ascii_lowercase());
    }
    words
}

fn snap_repo_tokens(input: &str, ctx: &RepoContext, threshold: f64) -> String {
    if ctx.identifiers.is_empty() {
        return input.to_string();
    }

    let stopwords = common_english_words();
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

    // 2. Exact case-insensitive match against custom vocab, repo paths, branch, symbols, manifests.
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
        let is_custom = ctx.custom_vocab.iter().any(|c| c == candidate);
        if candidate.len() < 5 || (!looks_technical(candidate) && !is_custom) {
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
    for term in &ctx.custom_vocab {
        if term.eq_ignore_ascii_case(needle) {
            return Some(term.as_str());
        }
    }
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
    for sym in &ctx.symbols {
        if sym.eq_ignore_ascii_case(needle) {
            return Some(sym.as_str());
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

fn is_symbol_source_file(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "rs" | "py" | "ts" | "tsx" | "js" | "jsx" | "go"
            )
        })
}

/// Extract top-level code symbols (`fn`, `struct`, `enum`, `trait`, `class`, `def`, `function`,
/// `interface`, `type`, `func`) from modified files first, then key source files.
fn collect_source_symbols(
    base: &Path,
    modified_files: &[String],
    project_files: &BTreeSet<String>,
    limit: usize,
    out: &mut BTreeSet<String>,
) {
    static SYMBOL_RE: OnceLock<Regex> = OnceLock::new();
    let re = SYMBOL_RE.get_or_init(|| {
        Regex::new(
            r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+|export\s+)?(?:async\s+|unsafe\s+)?(?:fn|struct|enum|trait|class|def|function|interface|type|func)\s+([A-Za-z_][A-Za-z0-9_]{3,})",
        )
        .expect("valid symbol extraction regex")
    });

    let mut targets: Vec<&str> = Vec::new();
    for m in modified_files {
        if is_symbol_source_file(m) && targets.len() < 30 {
            targets.push(m.as_str());
        }
    }
    for f in project_files {
        if targets.len() >= 30 {
            break;
        }
        if is_symbol_source_file(f) && !targets.contains(&f.as_str()) {
            targets.push(f.as_str());
        }
    }

    for rel in targets {
        if out.len() >= limit {
            break;
        }
        let full = base.join(rel);
        let Ok(meta) = fs::metadata(&full) else {
            continue;
        };
        if meta.len() > 256 * 1024 {
            continue;
        }
        let Ok(content) = fs::read_to_string(&full) else {
            continue;
        };
        for caps in re.captures_iter(&content) {
            if out.len() >= limit {
                break;
            }
            let sym = &caps[1];
            if !matches!(sym, "main" | "test" | "tests" | "default" | "new" | "from") {
                out.insert(sym.to_string());
            }
        }
    }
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

    if dir.join("go.mod").exists() {
        keywords.insert("Go".into());
    }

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
            symbols: vec![
                "guard_shell_command".into(),
                "RepoContext".into(),
                "CandleWhisperEngine".into(),
            ],
            custom_vocab: vec!["PSReadLine".into(), "PostgreSQL".into()],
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
                "guard_shell_command".into(),
                "RepoContext".into(),
                "PSReadLine".into(),
                "PostgreSQL".into(),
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
    fn snaps_multi_word_spoken_symbols_and_custom_vocab() {
        let ctx = sample_ctx();
        let out = post_process_transcript(
            "update guard shell command in repo context for ps read line and postgresql",
            Some(&ctx),
            0.86,
        );
        assert_eq!(
            out,
            "update guard_shell_command in RepoContext for PSReadLine and PostgreSQL"
        );
    }

    #[test]
    fn fixes_git_and_cli_dev_homophones() {
        let out = post_process_transcript(
            "Show get status, run pie test, check cube control and node modules",
            None,
            0.86,
        );
        assert_eq!(
            out,
            "Show git status, run pytest, check kubectl and node_modules"
        );
    }

    #[test]
    fn splits_identifier_words_across_casings() {
        assert_eq!(
            split_identifier_words("guard_shell_command"),
            vec!["guard", "shell", "command"]
        );
        assert_eq!(
            split_identifier_words("PSReadLine"),
            vec!["ps", "read", "line"]
        );
        assert_eq!(
            split_identifier_words("CandleWhisperEngine"),
            vec!["candle", "whisper", "engine"]
        );
    }

    #[test]
    fn builds_compact_initial_prompt() {
        let ctx = sample_ctx();
        let prompt = ctx.build_initial_prompt(260);
        assert!(prompt.contains("voxsh"));
        assert!(prompt.contains("feat/mvp-core"));
        assert!(prompt.contains("PSReadLine"));
        assert!(prompt.contains("src/safety.rs"));
        assert!(prompt.len() <= 260);
    }

    #[test]
    fn scans_real_temp_project_including_symbols_and_custom_vocab() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(
            tmp.path().join("Cargo.toml"),
            "[package]\nname = \"demo_crate\"\n[dependencies]\nclap = \"4\"\n",
        )
        .unwrap();
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::write(
            tmp.path().join("src/main.rs"),
            "pub struct AudioPipeline {}\npub fn capture_microphone_frames() {}\nfn main() {}\n",
        )
        .unwrap();
        let ctx = RepoContext::scan_with_options(
            tmp.path(),
            &ScanOptions {
                extract_symbols: true,
                custom_vocab: vec!["MyCustomCLI".into()],
            },
        );
        assert!(ctx.stack_keywords.contains(&"Rust".to_string()));
        assert!(ctx.stack_keywords.contains(&"clap".to_string()));
        assert!(ctx.project_files.contains(&"src/main.rs".to_string()));
        assert!(ctx.symbols.contains(&"AudioPipeline".to_string()));
        assert!(ctx
            .symbols
            .contains(&"capture_microphone_frames".to_string()));
        assert!(ctx.custom_vocab.contains(&"MyCustomCLI".to_string()));
        assert!(ctx.scan_ms < 250);
    }
}
