use crate::cli::ListenMode;
use crate::shell::{KeyChord, Modifier};

fn fish_key(chord: &KeyChord) -> String {
    match chord.modifier {
        Modifier::Ctrl => format!("\\c{}", chord.key.to_ascii_lowercase()),
        Modifier::Alt => format!("\\e{}", chord.key.to_ascii_lowercase()),
    }
}

pub fn render_hook(chord: &KeyChord, mode: ListenMode) -> String {
    let key_seq = fish_key(chord);

    format!(
        r#"# voxsh Fish integration ({label}, mode: {mode})
# Add to your ~/.config/fish/config.fish to enable permanently:
#   voxsh hook fish --key {label} --mode {mode} | source

function _voxsh_insert
    set -l text (voxsh listen --mode {mode} | string collect | string trim)
    if test -n "$text"
        commandline -i -- "$text"
    end
    commandline -f repaint
end
bind '{key_seq}' _voxsh_insert
"#,
        label = chord.display_label(),
        mode = mode,
        key_seq = key_seq,
    )
}

pub fn render_dual_hook(agent_chord: &KeyChord, shell_chord: &KeyChord) -> String {
    let a_seq = fish_key(agent_chord);
    let s_seq = fish_key(shell_chord);

    format!(
        r#"# voxsh Fish dual-mode integration ({a_label} = agent, {s_label} = shell)
# Add to your ~/.config/fish/config.fish to enable permanently:
#   voxsh hook fish --dual --key {a_label} --shell-key {s_label} | source

function _voxsh_insert_agent
    set -l text (voxsh listen --mode agent | string collect | string trim)
    if test -n "$text"
        commandline -i -- "$text"
    end
    commandline -f repaint
end

function _voxsh_insert_shell
    set -l text (voxsh listen --mode shell | string collect | string trim)
    if test -n "$text"
        commandline -i -- "$text"
    end
    commandline -f repaint
end

bind '{a_seq}' _voxsh_insert_agent
bind '{s_seq}' _voxsh_insert_shell
"#,
        a_label = agent_chord.display_label(),
        s_label = shell_chord.display_label(),
        a_seq = a_seq,
        s_seq = s_seq,
    )
}
