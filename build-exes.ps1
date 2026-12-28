# Build both standalone EXE variants and place the model next to each output.
#
# The model is NOT embedded in the binaries. It is hardlinked (or copied when
# hardlinking is unavailable) beside dist\WindowsLiveTranscriber.exe and inside
# dist\WindowsLiveTranscriber\, so both builds run as-is.

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Model = Join-Path $Root "cohere-transcribe-2.0-nano-Q8_0.gguf"

if (-not (Test-Path $Python)) { throw "Python venv not found: $Python" }
if (-not (Test-Path $Model)) { throw "Model file not found: $Model" }

& $Python -m PyInstaller --noconfirm WindowsLiveTranscriber-onefile.spec
if ($LASTEXITCODE -ne 0) { throw "One-file build failed (exit $LASTEXITCODE)" }

& $Python -m PyInstaller --noconfirm WindowsLiveTranscriber.spec
if ($LASTEXITCODE -ne 0) { throw "Folder build failed (exit $LASTEXITCODE)" }

$Targets = @(
    (Join-Path $Root "dist\cohere-transcribe-2.0-nano-Q8_0.gguf"),
    (Join-Path $Root "dist\WindowsLiveTranscriber\cohere-transcribe-2.0-nano-Q8_0.gguf")
)
foreach ($Target in $Targets) {
    if (Test-Path $Target) { Remove-Item $Target -Force }
    New-Item -ItemType HardLink -Path $Target -Target $Model -ErrorAction SilentlyContinue | Out-Null
    if (-not (Test-Path $Target)) {
        Copy-Item -Path $Model -Destination $Target
    }
}

Write-Host "Built:"
Write-Host "  dist\WindowsLiveTranscriber.exe  (+ model hardlink beside it)"
Write-Host "  dist\WindowsLiveTranscriber\     (+ model hardlink inside)"
