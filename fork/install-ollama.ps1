# Post-install tail for the fork. Starts the pinned local Ollama and offers a
# model only when the session is interactive. A failure here does not undo Hermes.
$ErrorActionPreference = "Continue"
$Root = if ($env:HERMES_INSTALL_DIR) { $env:HERMES_INSTALL_DIR } elseif ($InstallDir) { $InstallDir } else { Split-Path -Parent $PSScriptRoot }
$Hermes = Join-Path $Root ".hermes\bin\hermes.exe"
if (-not (Test-Path $Hermes)) { $Hermes = Join-Path $Root ".hermes\bin\hermes" }
$interactive = @()
if (-not $env:HERMES_OLLAMA_NONINTERACTIVE -and [Environment]::UserInteractive) {
    try { if (-not [Console]::IsInputRedirected) { $interactive = @("--interactive") } } catch { }
}
try {
    if (Test-Path $Hermes) {
        & $Hermes --run-module hermes_ollama.install_tail @interactive
    } else {
        Write-Host "Local Ollama setup skipped: Hermes launcher is not ready."
    }
} catch {
    Write-Host "Local Ollama setup did not finish. Hermes is installed. Run: hermes ollama"
}
exit 0
