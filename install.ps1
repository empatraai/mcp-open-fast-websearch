# Installer for mcp-open-fast-websearch (Windows x64).
#
# Usage (PowerShell):
#   irm https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.ps1 | iex
#
# Environment variables:
#   VARIANT=full|default   full build with rerank+vulkan+browser (default) or base build
#   INSTALL_DIR=<dir>      installation directory (default: $HOME\.local\bin)
#   VERSION=v1.0.2         pin a release tag (default: latest — always the newest release)
#
# Re-run the command to upgrade; the default "latest" path uses the permanent
# URL https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/

$ErrorActionPreference = 'Stop'

$Repo = 'empatraai/mcp-open-fast-websearch'
$BinName = 'mcp-open-fast-websearch'
$Version = if ($env:VERSION) { $env:VERSION } else { 'latest' }
$Variant = if ($env:VARIANT) { $env:VARIANT } else { 'full' }
$InstallDir = if ($env:INSTALL_DIR) { $env:INSTALL_DIR } else { Join-Path $HOME '.local\bin' }

function Fail([string]$Message) {
    throw "error: $Message"
}

if ($env:OS -ne 'Windows_NT') {
    Fail "this installer is for Windows; on macOS/Linux use install.sh"
}
if ($env:PROCESSOR_ARCHITECTURE -notin @('AMD64', 'x86_64')) {
    Fail "unsupported architecture '$env:PROCESSOR_ARCHITECTURE' — download a build manually from https://github.com/$Repo/releases"
}

$target = 'x86_64-pc-windows-msvc'
switch ($Variant) {
    'full' { $suffix = '-full' }
    'default' { $suffix = '' }
    default { Fail "unknown VARIANT '$Variant' (use 'full' or 'default')" }
}

# `latest` uses the permanent, version-less asset name via /releases/latest/download
# (always the newest release). A pinned VERSION keeps the versioned asset name.
if ($Version -eq 'latest') {
    $asset = "$BinName-$target$suffix.zip"
    $releaseBase = "https://github.com/$Repo/releases/latest/download"
} else {
    $ver = $Version.TrimStart('v')
    $asset = "$BinName-v$ver-$target$suffix.zip"
    $releaseBase = "https://github.com/$Repo/releases/download/$Version"
}

$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("$BinName-" + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmp -Force | Out-Null
try {
    $zipPath = Join-Path $tmp $asset
    Write-Host "Downloading $asset ..."
    try {
        Invoke-WebRequest -Uri "$releaseBase/$asset" -OutFile $zipPath -UseBasicParsing
    } catch {
        Fail "download failed: $releaseBase/$asset (available assets: https://github.com/$Repo/releases)"
    }

    $expected = $null
    try {
        $sumsPath = Join-Path $tmp 'SHA256SUMS.txt'
        Invoke-WebRequest -Uri "$releaseBase/SHA256SUMS.txt" -OutFile $sumsPath -UseBasicParsing
        $expected = Get-Content $sumsPath | ForEach-Object {
            $parts = $_ -split '\s+', 2
            if ($parts.Length -eq 2 -and ($parts[1] -eq $asset -or $parts[1] -eq "*$asset")) { $parts[0] }
        } | Select-Object -First 1
    } catch {
        $expected = $null
    }
    if ($expected) {
        $actual = (Get-FileHash -Path $zipPath -Algorithm SHA256).Hash
        if ($actual.ToLowerInvariant() -ne $expected.ToLowerInvariant()) {
            Fail "checksum mismatch for $asset"
        }
        Write-Host 'Checksum OK'
    }

    Expand-Archive -Path $zipPath -DestinationPath $tmp -Force
    $bin = Get-ChildItem -Path $tmp -Recurse -File -Filter "$BinName.exe" | Select-Object -First 1
    if (-not $bin) {
        Fail "binary $BinName.exe not found in $asset"
    }

    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    $dest = Join-Path $InstallDir "$BinName.exe"
    Copy-Item -Path $bin.FullName -Destination $dest -Force

    # Add the install directory to the user PATH once (new terminals pick it up).
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $entries = @()
    if ($userPath) { $entries = @($userPath -split ';' | Where-Object { $_ -ne '' }) }
    if ($entries -notcontains $InstallDir) {
        $newPath = (@($entries) + $InstallDir) -join ';'
        [Environment]::SetEnvironmentVariable('Path', $newPath, 'User')
        Write-Host "Added $InstallDir to your user PATH (open a new terminal to use it everywhere)."
    }

    $versionOutput = ''
    try { $versionOutput = (& $dest --version 2>$null) -join ' ' } catch { }
    if ($versionOutput) {
        Write-Host "Installed $dest ($versionOutput)"
    } else {
        Write-Host "Installed $dest"
    }
} finally {
    Remove-Item -Path $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
