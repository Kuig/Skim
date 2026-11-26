param(
    # Where register.reg and unregister.reg are written.
    [string]$OutputDir = $PSScriptRoot
)

# Determine paths dynamically
$ScriptDir = $PSScriptRoot
$ProjectDir = (Get-Item $ScriptDir).Parent.FullName
$ExePath = Join-Path $ProjectDir ".venv\Scripts\skim.exe"
$GuiPath = Join-Path $ScriptDir "launch_gui.bat"

if (-not (Test-Path $ExePath)) {
    Write-Warning "$ExePath not found: create the .venv and install the project before using the menu."
}

# "Open with Skim" runs launch_gui.bat, which opens the GUI with the file as its input.
$EscapedGuiPath = $GuiPath.Replace("\", "\\")

# The document types Skim reads: Markdown, and plain text.
$Extensions = @(".md", ".markdown", ".txt")

# Generate register.reg
$RegisterContent = "Windows Registry Editor Version 5.00`r`n"
# Generate unregister.reg
$UnregisterContent = "Windows Registry Editor Version 5.00`r`n"

foreach ($Ext in $Extensions) {
    $Shell = "HKEY_CLASSES_ROOT\SystemFileAssociations\$Ext\shell"

    # Remove the entry of an earlier registration, then write the entry that opens the GUI
    $RegisterContent += "`r`n[-$Shell\SkimGui]`r`n"
    $RegisterContent += "`r`n[$Shell\SkimGui]`r`n`"MUIVerb`"=`"Open with Skim`"`r`n"
    $RegisterContent += "`r`n[$Shell\SkimGui\command]`r`n"
    $RegisterContent += '@="\"' + $EscapedGuiPath + '\" \"%1\""' + "`r`n"

    # Write the unregister clean key for this extension
    $UnregisterContent += "`r`n[-$Shell\SkimGui]`r`n"
}

# Output registry files as UTF-16 LE (Unicode) for native Windows compatibility
$RegisterPath = Join-Path $OutputDir "register.reg"
$UnregisterPath = Join-Path $OutputDir "unregister.reg"

$RegisterContent | Out-File -FilePath $RegisterPath -Encoding Unicode
$UnregisterContent | Out-File -FilePath $UnregisterPath -Encoding Unicode

Write-Host "Generated register.reg and unregister.reg successfully in:"
Write-Host "   $OutputDir"
Write-Host "Extensions: $($Extensions -join ', ')"
