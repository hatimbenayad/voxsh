use regex::Regex;
use std::sync::OnceLock;

/// Comment prefix injected before destructive shell commands so accidental `Enter`
/// becomes a harmless no-op comment in PowerShell, Zsh, Bash, and Fish.
pub const WARNING_PREFIX: &str = "# [voxsh WARNING: destructive] ";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetyAssessment {
    pub is_destructive: bool,
    pub reasons: Vec<&'static str>,
    pub output: String,
}

struct DestructiveRule {
    label: &'static str,
    pattern: Regex,
}

fn rules() -> &'static [DestructiveRule] {
    static RULES: OnceLock<Vec<DestructiveRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        let specs: &[(&'static str, &str)] = &[
            (
                "recursive forced delete (rm -rf)",
                r"(?i)\brm\s+(?:[^|;&\n]*\s+)?(?:-[a-z]*r[a-z]*f[a-z]*|-[a-z]*f[a-z]*r[a-z]*|-[a-z]*r[a-z]*\s+-[a-z]*f[a-z]*|-[a-z]*f[a-z]*\s+-[a-z]*r[a-z]*|--recursive\b[^|;&\n]*--force\b|--force\b[^|;&\n]*--recursive\b)",
            ),
            (
                "PowerShell forced recursive delete (Remove-Item -Recurse -Force)",
                r"(?i)\b(?:Remove-Item|ri|del|rm|rd|rmdir)\b[^|;&\n]*(?:-Recurse\b[^|;&\n]*-Force\b|-Force\b[^|;&\n]*-Recurse\b)",
            ),
            (
                "force git push (git push --force / -f)",
                r"(?i)\bgit\s+push\b[^|;&\n]*(?:\s--force(?:\s|$)|\s-f(?:\s|$))",
            ),
            (
                "hard git reset (git reset --hard)",
                r"(?i)\bgit\s+reset\b[^|;&\n]*\s--hard\b",
            ),
            (
                "forced git clean (git clean -fd)",
                r"(?i)\bgit\s+clean\b[^|;&\n]*\s-[a-z]*f[a-z]*(?:d|x)[a-z]*",
            ),
            (
                "raw disk copy (dd if=)",
                r"(?i)\bdd\s+[^|;&\n]*\bif=",
            ),
            (
                "filesystem format (mkfs)",
                r"(?i)\bmkfs(?:\.[a-z0-9_+-]+)?\b",
            ),
            (
                "Windows disk/volume format (format / diskpart)",
                r"(?i)(?:\bdiskpart\b|\bformat\s+[a-z]:)",
            ),
            (
                "destructive SQL DDL (DROP TABLE / DROP DATABASE / TRUNCATE TABLE)",
                r"(?i)\b(?:DROP\s+(?:TABLE|DATABASE|SCHEMA)|TRUNCATE\s+TABLE)\b",
            ),
            (
                "world-writable recursive chmod (chmod -R 777)",
                r"(?i)\bchmod\b[^|;&\n]*(?:-R|--recursive)\b[^|;&\n]*\b0?777\b",
            ),
            (
                "raw block-device overwrite (> /dev/...)",
                r"(?i)>\s*/dev/(?:sd[a-z]|hd[a-z]|nvme\d|disk\d)",
            ),
            (
                "fork bomb",
                r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:",
            ),
        ];

        specs
            .iter()
            .map(|(label, pat)| DestructiveRule {
                label,
                pattern: Regex::new(pat).expect("compiled safety regex must be valid"),
            })
            .collect()
    })
}

/// Inspect a shell command for destructive operations.
///
/// If any rule matches, prefixes the command with [`WARNING_PREFIX`] so it
/// cannot execute without deliberate manual editing.
pub fn guard_shell_command(command: &str) -> SafetyAssessment {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return SafetyAssessment {
            is_destructive: false,
            reasons: Vec::new(),
            output: String::new(),
        };
    }

    let mut reasons = Vec::new();
    for rule in rules() {
        if rule.pattern.is_match(trimmed) {
            reasons.push(rule.label);
        }
    }

    if reasons.is_empty() {
        SafetyAssessment {
            is_destructive: false,
            reasons,
            output: trimmed.to_string(),
        }
    } else {
        let output = if trimmed.starts_with(WARNING_PREFIX) {
            trimmed.to_string()
        } else {
            format!("{WARNING_PREFIX}{trimmed}")
        };
        SafetyAssessment {
            is_destructive: true,
            reasons,
            output,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_destructive_commands() {
        let dangerous = [
            "rm -rf /tmp/build",
            "rm -fr ./dist",
            "rm -r -f node_modules",
            "Remove-Item -Path ./build -Recurse -Force",
            "git push --force origin main",
            "git push -f origin develop",
            "git reset --hard HEAD~3",
            "git clean -fdx",
            "dd if=/dev/zero of=/dev/sda bs=1M",
            "mkfs.ext4 /dev/sdb1",
            "psql -c 'DROP TABLE users;'",
            "mysql -e 'drop database prod'",
            "chmod -R 777 /var/www",
            "cat payload > /dev/sda",
            ":(){:|:&};:",
        ];

        for cmd in dangerous {
            let res = guard_shell_command(cmd);
            assert!(
                res.is_destructive,
                "expected destructive guard to trigger for: {cmd}"
            );
            assert!(
                res.output.starts_with(WARNING_PREFIX),
                "expected warning prefix for: {cmd}, got: {}",
                res.output
            );
            assert!(!res.reasons.is_empty());
        }
    }

    #[test]
    fn allows_safe_commands() {
        let safe = [
            "git status",
            "git push origin feat/mvp-core",
            "git push --force-with-lease origin feat/mvp-core",
            "git reset --soft HEAD~1",
            "cargo test --workspace",
            "rm old_notes.txt",
            "chmod +x scripts/install.sh",
            "rg 'DROP' docs/",
            "ls -la",
        ];

        for cmd in safe {
            let res = guard_shell_command(cmd);
            assert!(
                !res.is_destructive,
                "expected safe command NOT to trigger guard: {cmd} (matched: {:?})",
                res.reasons
            );
            assert_eq!(res.output, cmd);
        }
    }

    #[test]
    fn does_not_double_prefix() {
        let once = guard_shell_command("rm -rf target");
        let twice = guard_shell_command(&once.output);
        assert!(twice.is_destructive);
        assert_eq!(twice.output, once.output);
    }
}
