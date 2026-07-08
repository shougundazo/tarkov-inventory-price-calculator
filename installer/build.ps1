# Builds the release exe and compiles the Windows installer with Inno Setup.
# Usage (from the repo root or anywhere):  installer\build.ps1
# Output: dist\TarkovInventoryPriceCalculator-Setup.exe

$ErrorActionPreference = "Stop"

# Repo root = parent of this script's folder.
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

# Read the version from Cargo.toml so the installer matches the binary.
$version = (Select-String -Path "Cargo.toml" -Pattern '^version = "(.+)"').Matches.Groups[1].Value
Write-Host "Building version $version"

# 1. Compile the release binary.
cargo build --release
if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }

# 2. Stage the exe next to the .iss as Main.exe.
Copy-Item "target\release\tarkov_inventory_price_calculator.exe" "installer\Main.exe" -Force

# 3. Locate the Inno Setup compiler (ISCC.exe).
$isccCandidates = @(
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
)
$iscc = $isccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) {
    throw "ISCC.exe not found. Install Inno Setup: winget install JRSoftware.InnoSetup"
}

# 4. Compile the installer.
& $iscc "/DMyAppVersion=$version" "installer\setup.iss"
if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed" }

Write-Host "Installer written to dist\TarkovInventoryPriceCalculator-Setup.exe"
