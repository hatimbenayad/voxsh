use crate::cli::ListenMode;
use crate::shell::{KeyChord, Modifier};

pub fn render_hook(chord: &KeyChord, mode: ListenMode) -> String {
    let fish_key = match chord.modifier {
        Modifier::Ctrl => format!("\\c{}", chord.key.to_ascii_lowercase()),
        Modifier::Alt => format!("\\e{}", chord.key.to_ascii_lowercase()),
    };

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
bind '{fish_key}' _voxsh_insert
"#,
        label = chord.display_label(),
        mode = mode,
        fish_key = fish_key,
    )
}
