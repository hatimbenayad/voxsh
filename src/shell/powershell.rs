use crate::cli::ListenMode;
use crate::shell::{KeyChord, Modifier};

pub fn render_hook(chord: &KeyChord, mode: ListenMode) -> String {
    let ps_chord = match chord.modifier {
        Modifier::Ctrl => format!("Ctrl+{}", chord.key.to_ascii_lowercase()),
        Modifier::Alt => format!("Alt+{}", chord.key.to_ascii_lowercase()),
    };

    format!(
        r#"# voxsh PowerShell integration ({label}, mode: {mode})
# Add to your $PROFILE (`notepad $PROFILE`) to enable permanently:
#   voxsh hook powershell --key {label} --mode {mode} | Out-String | Invoke-Expression

Set-PSReadLineKeyHandler -Chord '{ps_chord}' -BriefDescription 'voxsh-dictate' -LongDescription 'Dictate locally with voxsh and insert into the active line buffer' -ScriptBlock {{
    param($key, $arg)
    $raw = & voxsh listen --mode {mode}
    if ($LASTEXITCODE -eq 0 -and $null -ne $raw) {{
        $text = ($raw -join ' ').Trim()
        if ($text.Length -gt 0) {{
            [Microsoft.PowerShell.PSConsoleReadLine]::Insert($text)
        }}
    }}
}}
"#,
        label = chord.display_label(),
        mode = mode,
        ps_chord = ps_chord,
    )
}
