# Installs the Punctuation Helper plugin into Paratext 9 (needs administrator rights; Paratext must be closed),
# and optionally a project's models into <project>\local\PunctuationHelper (where the plugin looks for them).
#   powershell -ExecutionPolicy Bypass -File csharp\install.ps1 [-Source <plugin folder>] [-Models <onnx folder> -Project <short name>]
# Source defaults to the build output: csharp\PunctuationHelperPlugin\bin\Release\plugin
# (build it with: dotnet build csharp\PunctuationHelperPlugin -c Release).
# Models is the folder made by "python -m punctuation export" (work\onnx); with Python, "python -m punctuation install"
# does the same as -Models/-Project.
param(
    [string]$Source = (Join-Path $PSScriptRoot "PunctuationHelperPlugin\bin\Release\plugin"),
    [string]$Paratext = $(if ($env:ParatextInstallDir) { $env:ParatextInstallDir } else { "C:\Program Files\Paratext 9" }),
    [string]$Models = "",
    [string]$Project = ""
)
$ErrorActionPreference = "Stop"
$Source = (Resolve-Path $Source).Path
if ($Models) {
    if (-not $Project) { throw "-Models needs -Project (the project's short name, e.g. ABC)" }
    $Models = (Resolve-Path $Models).Path
}

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    Write-Host "Asking for administrator rights to write to $Paratext\plugins ..."
    $argList = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`"", "-Source", "`"$Source`"", "-Paratext", "`"$Paratext`"")
    if ($Models) { $argList += @("-Models", "`"$Models`"", "-Project", "`"$Project`"") }
    Start-Process powershell -Verb RunAs -Wait -ArgumentList $argList
    exit
}

while (Get-Process Paratext -ErrorAction SilentlyContinue) {
    Read-Host "Please close Paratext, then press Enter"
}

$target = Join-Path $Paratext "plugins\PunctuationHelperForParatext"
New-Item -ItemType Directory -Force $target | Out-Null
Copy-Item (Join-Path $Source "*") $target -Force
Write-Host "Installed to $target :"
Get-ChildItem $target | ForEach-Object { Write-Host "  $($_.Name)" }

if ($Models) {
    $projects = $null
    foreach ($key in "HKLM:\SOFTWARE\WOW6432Node\Paratext\8", "HKLM:\SOFTWARE\Paratext\8") {
        $p = (Get-ItemProperty $key -ErrorAction SilentlyContinue).Settings_Directory
        if ($p -and (Test-Path $p)) { $projects = $p; break }
    }
    if (-not $projects) { $projects = "C:\My Paratext 9 Projects" }
    $projectDir = Join-Path $projects $Project
    if (-not (Test-Path $projectDir)) { throw "There is no project folder $projectDir" }
    $dest = Join-Path $projectDir "local\PunctuationHelper"
    Copy-Item (Join-Path $Models "punctuation.json") (New-Item -ItemType Directory -Force $dest) -Force
    foreach ($task in "sentence", "comma") {
        $d = New-Item -ItemType Directory -Force (Join-Path $dest $task)
        foreach ($f in "model.onnx", "vocab.txt", "model.json") { Copy-Item (Join-Path $Models "$task\$f") $d -Force }
    }
    Write-Host "Models for $Project installed to $dest"
}
Write-Host "Start Paratext: Tools > Punctuation Helper... (in the project's text window)"
Read-Host "Press Enter to close"
