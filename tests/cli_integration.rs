use std::process::Command;

fn voxsh_bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_voxsh"))
}

#[test]
fn cli_help_and_version_work() {
    let out = voxsh_bin().arg("--help").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("init"));
    assert!(stdout.contains("listen"));
    assert!(stdout.contains("hook"));
    assert!(stdout.contains("doctor"));
    assert!(stdout.contains("config"));
}

#[test]
fn hook_generates_clean_scripts_for_all_shells() {
    for (shell, expected_snippet) in [
        ("powershell", "PSConsoleReadLine]::Insert"),
        ("zsh", "LBUFFER+="),
        ("bash", "READLINE_LINE"),
        ("fish", "commandline -i"),
    ] {
        let out = voxsh_bin()
            .args(["hook", shell, "--key", "Alt+V", "--mode", "shell"])
            .output()
            .unwrap();
        assert!(out.status.success(), "hook failed for {shell}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(expected_snippet),
            "hook for {shell} missing '{expected_snippet}':\n{stdout}"
        );
        assert!(stdout.contains("--mode shell"));
    }
}

#[test]
fn config_init_and_load_in_isolated_tempdir() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg_path = tmp.path().join("config.toml");

    let init = voxsh_bin()
        .env("VOXSH_CONFIG", &cfg_path)
        .args(["config", "--init"])
        .output()
        .unwrap();
    assert!(init.status.success());
    assert!(cfg_path.is_file());

    let show = voxsh_bin()
        .env("VOXSH_CONFIG", &cfg_path)
        .arg("config")
        .output()
        .unwrap();
    assert!(show.status.success());
    let stdout = String::from_utf8_lossy(&show.stdout);
    assert!(stdout.contains("large-v3-turbo-q4"));
    assert!(stdout.contains("hotkey = \"Ctrl+G\""));
}

#[test]
fn doctor_runs_cleanly_in_isolated_env() {
    let tmp = tempfile::tempdir().unwrap();
    let out = voxsh_bin()
        .env("VOXSH_DATA_DIR", tmp.path())
        .env("VOXSH_CONFIG", tmp.path().join("config.toml"))
        .arg("doctor")
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Silero VAD v5"));
    assert!(stdout.contains("Local STT Models"));
    assert!(stdout.contains("Compute & GPU Acceleration"));
}

#[test]
fn listen_fails_cleanly_with_empty_stdout_when_model_missing() {
    let tmp = tempfile::tempdir().unwrap();
    let out = voxsh_bin()
        .env("VOXSH_DATA_DIR", tmp.path())
        .env("VOXSH_CONFIG", tmp.path().join("config.toml"))
        .args(["listen", "--model", "tiny-en-q4"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        out.stdout.is_empty(),
        "stdout MUST stay empty on listen error; got: {:?}",
        String::from_utf8_lossy(&out.stdout)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("voxsh init --model tiny-en-q4"));
}

#[test]
fn daemon_status_reports_not_running_in_isolated_env() {
    let tmp = tempfile::tempdir().unwrap();
    let out = voxsh_bin()
        .env("VOXSH_DATA_DIR", tmp.path())
        .env("VOXSH_CONFIG", tmp.path().join("config.toml"))
        .args(["daemon", "--status"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("not running"));
}

#[test]
fn dual_hook_binds_both_agent_and_shell_modes_for_all_shells() {
    for shell in ["powershell", "zsh", "bash", "fish"] {
        let out = voxsh_bin()
            .args([
                "hook",
                shell,
                "--dual",
                "--key",
                "Ctrl+G",
                "--shell-key",
                "Alt+G",
            ])
            .output()
            .unwrap();
        assert!(out.status.success(), "dual hook failed for {shell}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("agent"), "missing agent mode for {shell}");
        assert!(stdout.contains("shell"), "missing shell mode for {shell}");
    }
}

#[test]
fn init_list_includes_middle_tier_quantized_models() {
    let out = voxsh_bin().args(["init", "--list"]).output().unwrap();
    assert!(out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("large-v3-turbo-q4"));
    assert!(stderr.contains("small-q4"));
    assert!(stderr.contains("base-q8"));
    assert!(stderr.contains("base-q4"));
}
