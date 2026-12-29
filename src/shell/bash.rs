use crate::cli::ListenMode;
use crate::shell::{KeyChord, Modifier};

fn bash_key(chord: &KeyChord) -> String {
    match chord.modifier {
        Modifier::Ctrl => format!("\\C-{}", chord.key.to_ascii_lowercase()),
        Modifier::Alt => format!("\\e{}", chord.key.to_ascii_lowercase()),
    }
}

pub fn render_hook(chord: &KeyChord, mode: ListenMode) -> String {
    let bind_key = bash_key(chord);

    format!(
        r#"# voxsh Bash integration ({label}, mode: {mode})
# Add to your ~/.bashrc to enable permanently:
#   eval "$(voxsh hook bash --key {label} --mode {mode})"

_voxsh_insert() {{
    local text
    text="$(voxsh listen --mode {mode})"
    if [[ -n "$text" ]]; then
        local before="${{READLINE_LINE:0:$READLINE_POINT}}"
        local after="${{READLINE_LINE:$READLINE_POINT}}"
        READLINE_LINE="${{before}}${{text}}${{after}}"
        READLINE_POINT=$(( READLINE_POINT + ${{#text}} ))
    fi
}}
bind -x '"{bind_key}": _voxsh_insert'
"#,
        label = chord.display_label(),
        mode = mode,
        bind_key = bind_key,
    )
}

pub fn render_dual_hook(agent_chord: &KeyChord, shell_chord: &KeyChord) -> String {
    let a_key = bash_key(agent_chord);
    let s_key = bash_key(shell_chord);

    format!(
        r#"# voxsh Bash dual-mode integration ({a_label} = agent, {s_label} = shell)
# Add to your ~/.bashrc to enable permanently:
#   eval "$(voxsh hook bash --dual --key {a_label} --shell-key {s_label})"

_voxsh_insert_mode() {{
    local text
    text="$(voxsh listen --mode "$1")"
    if [[ -n "$text" ]]; then
        local before="${{READLINE_LINE:0:$READLINE_POINT}}"
        local after="${{READLINE_LINE:$READLINE_POINT}}"
        READLINE_LINE="${{before}}${{text}}${{after}}"
        READLINE_POINT=$(( READLINE_POINT + ${{#text}} ))
    fi
}}
_voxsh_insert_agent() {{ _voxsh_insert_mode agent; }}
_voxsh_insert_shell() {{ _voxsh_insert_mode shell; }}
bind -x '"{a_key}": _voxsh_insert_agent'
bind -x '"{s_key}": _voxsh_insert_shell'
"#,
        a_label = agent_chord.display_label(),
        s_label = shell_chord.display_label(),
        a_key = a_key,
        s_key = s_key,
    )
}
