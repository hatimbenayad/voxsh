use crate::cli::ListenMode;
use crate::shell::{KeyChord, Modifier};

fn zle_key(chord: &KeyChord) -> String {
    match chord.modifier {
        Modifier::Ctrl => format!("^{}", chord.key.to_ascii_lowercase()),
        Modifier::Alt => format!("^[{}", chord.key.to_ascii_lowercase()),
    }
}

pub fn render_hook(chord: &KeyChord, mode: ListenMode) -> String {
    let key_seq = zle_key(chord);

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
bindkey '{key_seq}' _voxsh_insert
"#,
        label = chord.display_label(),
        mode = mode,
        key_seq = key_seq,
    )
}

pub fn render_dual_hook(agent_chord: &KeyChord, shell_chord: &KeyChord) -> String {
    let a_seq = zle_key(agent_chord);
    let s_seq = zle_key(shell_chord);

    format!(
        r#"# voxsh Zsh dual-mode integration ({a_label} = agent, {s_label} = shell)
# Add to your ~/.zshrc to enable permanently:
#   eval "$(voxsh hook zsh --dual --key {a_label} --shell-key {s_label})"

_voxsh_insert_agent() {{
    local text
    text="$(voxsh listen --mode agent)"
    if [[ -n "$text" ]]; then
        LBUFFER+="$text"
    fi
    zle redisplay
}}

_voxsh_insert_shell() {{
    local text
    text="$(voxsh listen --mode shell)"
    if [[ -n "$text" ]]; then
        LBUFFER+="$text"
    fi
    zle redisplay
}}

zle -N _voxsh_insert_agent
zle -N _voxsh_insert_shell
bindkey '{a_seq}' _voxsh_insert_agent
bindkey '{s_seq}' _voxsh_insert_shell
"#,
        a_label = agent_chord.display_label(),
        s_label = shell_chord.display_label(),
        a_seq = a_seq,
        s_seq = s_seq,
    )
}
