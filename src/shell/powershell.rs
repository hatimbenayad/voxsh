use crate::cli::ListenMode;
use crate::shell::{KeyChord, Modifier};

fn ps_chord(chord: &KeyChord) -> String {
    match chord.modifier {
        Modifier::Ctrl => format!("Ctrl+{}", chord.key.to_ascii_lowercase()),
        Modifier::Alt => format!("Alt+{}", chord.key.to_ascii_lowercase()),
    }
}

pub fn render_hook(chord: &KeyChord, mode: ListenMode) -> String {
    let chord_str = ps_chord(chord);

    format!(
        r#"# voxsh PowerShell integration ({label}, mode: {mode})
# Add to your $PROFILE (`notepad $PROFILE`) to enable permanently:
#   voxsh hook powershell --key {label} --mode {mode} | Out-String | Invoke-Expression

Set-PSReadLineKeyHandler -Chord '{chord_str}' -BriefDescription 'voxsh-{mode}' -LongDescription 'Dictate locally with voxsh ({mode} mode) and insert into the active line buffer' -ScriptBlock {{
    param($key, $arg)
    $raw = & voxsh listen --mode {mode}
    if ($LASTEXITCODE -eq 0 -and $null -ne $raw) {{
        $text = ($raw -join ' ').Trim()
        if ($text.Length -gt 0) {{
            [Microsoft.PowerShell.PSConsoleReadLine]::Insert($text)
            return
        }}
    }}
    [Microsoft.PowerShell.PSConsoleReadLine]::InvokePrompt()
}}
"#,
        label = chord.display_label(),
        mode = mode,
        chord_str = chord_str,
    )
}

pub fn render_dual_hook(agent_chord: &KeyChord, shell_chord: &KeyChord) -> String {
    let a_str = ps_chord(agent_chord);
    let s_str = ps_chord(shell_chord);

    format!(
        r#"# voxsh PowerShell dual-mode integration ({a_label} = agent, {s_label} = shell)
# Add to your $PROFILE (`notepad $PROFILE`) to enable permanently:
#   voxsh hook powershell --dual --key {a_label} --shell-key {s_label} | Out-String | Invoke-Expression

function global:Invoke-VoxshInsert([string]$Mode) {{
    $raw = & voxsh listen --mode $Mode
    if ($LASTEXITCODE -eq 0 -and $null -ne $raw) {{
        $text = ($raw -join ' ').Trim()
        if ($text.Length -gt 0) {{
            [Microsoft.PowerShell.PSConsoleReadLine]::Insert($text)
            return
        }}
    }}
    [Microsoft.PowerShell.PSConsoleReadLine]::InvokePrompt()
}}

Set-PSReadLineKeyHandler -Chord '{a_str}' -BriefDescription 'voxsh-agent' -LongDescription 'Dictate locally with voxsh (agent mode)' -ScriptBlock {{
    param($key, $arg)
    Invoke-VoxshInsert 'agent'
}}

Set-PSReadLineKeyHandler -Chord '{s_str}' -BriefDescription 'voxsh-shell' -LongDescription 'Dictate guarded shell command with voxsh (shell mode)' -ScriptBlock {{
    param($key, $arg)
    Invoke-VoxshInsert 'shell'
}}
"#,
        a_label = agent_chord.display_label(),
        s_label = shell_chord.display_label(),
        a_str = a_str,
        s_str = s_str,
    )
}
