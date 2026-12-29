use crate::cli::ListenMode;
use crate::shell::{KeyChord, Modifier};

pub fn render_hook(chord: &KeyChord, mode: ListenMode) -> String {
    let zle_key = match chord.modifier {
        Modifier::Ctrl => format!("^{}", chord.key.to_ascii_lowercase()),
        Modifier::Alt => format!("^[{}", chord.key.to_ascii_lowercase()),
    };

    format!(
        r#"# voxsh Zsh integration ({label}, mode: {mode})
# Add to your ~/.zshrc to enable permanently:
#   eval "$(voxsh hook zsh --key {label} --mode {mode})"

_voxsh_insert() {{
    local text
    text="$(voxsh listen --mode {mode})"
    if [[ -n "$text" ]]; then
        LBUFFER+="$text"
    fi
    zle redisplay
}}
zle -N _voxsh_insert
bindkey '{zle_key}' _voxsh_insert
"#,
        label = chord.display_label(),
        mode = mode,
        zle_key = zle_key,
    )
}
