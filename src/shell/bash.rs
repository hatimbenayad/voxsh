use crate::cli::ListenMode;
use crate::shell::{KeyChord, Modifier};

pub fn render_hook(chord: &KeyChord, mode: ListenMode) -> String {
    let bind_key = match chord.modifier {
        Modifier::Ctrl => format!("\\C-{}", chord.key.to_ascii_lowercase()),
        Modifier::Alt => format!("\\e{}", chord.key.to_ascii_lowercase()),
    };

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
