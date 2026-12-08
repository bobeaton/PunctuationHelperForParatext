# Installs the Punctuation Helper plugin into Paratext 9 (needs administrator rights; Paratext must be closed),
# and optionally a project's models into <project>\local\PunctuationHelper (where the plugin looks for them).
#   powershell -ExecutionPolicy Bypass -File csharp\install.ps1 [-Source <plugin folder>] [-Models <onnx folder> -Project <short name>]
# Source defaults to the build output: csharp\PunctuationHelperPlugin\bin\Release\plugin
# (build it with: dotnet build csharp\PunctuationHelperPlugin -c Release).
# Models is the folder made by "python -m punctuation export" (work\onnx); with Python, "python -m punctuation install"
# does the same as -Models/-Project. "python -m punctuation package" puts this script, the plugin, the models and an
# Install.cmd that runs it into one zip for other computers.
param(
    [string]$Source = (Join-Path $PSScriptRoot "PunctuationHelperPlugin\bin\Release\plugin"),
    [string]$Paratext = "",
    [string]$Models = "",
    [string]$Project = ""
)
$ErrorActionPreference = "Stop"

function Get-ParatextValue($name) {
    foreach ($key in "HKLM:\SOFTWARE\WOW6432Node\Paratext\8", "HKLM:\SOFTWARE\Paratext\8") {
        $v = (Get-ItemProperty $key -ErrorAction SilentlyContinue).$name
        if ($v) { return $v }
    }
}

function Stop-Install($message) {
    Write-Host ""
    Write-Host $message -ForegroundColor Red
    Read-Host "Press Enter to close"
    exit 1
}

if (-not $Paratext) {
    $Paratext = if ($env:ParatextInstallDir) { $env:ParatextInstallDir }
                elseif (Get-ParatextValue "Paratext9_Full_Release_AppPath") { Get-ParatextValue "Paratext9_Full_Release_AppPath" }
                else { "C:\Program Files\Paratext 9" }
}
if (-not (Test-Path (Join-Path $Source "PunctuationHelperForParatext.ptxplg"))) {
    Stop-Install "The plugin isn't in $Source (no PunctuationHelperForParatext.ptxplg there)."
}
$Source = (Resolve-Path $Source).Path
if ($Models) {
    if (-not $Project) { Stop-Install "-Models needs -Project (the project's short name, e.g. ABC)" }
    if (-not (Test-Path (Join-Path $Models "punctuation.json"))) { Stop-Install "The models aren't in $Models (no punctuation.json there)." }
    $Models = (Resolve-Path $Models).Path
}
if (-not (Test-Path (Join-Path $Paratext "Paratext.exe"))) {
    Stop-Install "Paratext 9 isn't installed in $Paratext. Install Paratext 9.4 or later first."
}

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    Write-Host "Asking for administrator rights to write to $Paratext\plugins ..."
    # quoted for the new command line. A trailing backslash (the registry's "C:\Program Files\Paratext 9\") would
    # escape the closing quote and swallow the arguments after it, so -Models and -Project never arrived.
    function Format-Arg($s) { '"' + $s.TrimEnd('\') + '"' }
    $argList = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Format-Arg $PSCommandPath),
                 "-Source", (Format-Arg $Source), "-Paratext", (Format-Arg $Paratext))
    if ($Models) { $argList += @("-Models", (Format-Arg $Models), "-Project", (Format-Arg $Project)) }
    try { Start-Process powershell -Verb RunAs -Wait -ArgumentList $argList }
    catch { Stop-Install "The install needs administrator rights, and they weren't given." }
    exit
}

try {
    while (Get-Process Paratext -ErrorAction SilentlyContinue) {
        Read-Host "Please close Paratext, then press Enter"
    }

    $target = Join-Path $Paratext "plugins\PunctuationHelperForParatext"
    New-Item -ItemType Directory -Force $target | Out-Null
    Copy-Item (Join-Path $Source "*") $target -Force
    # files from a downloaded zip are marked as coming from the internet, and .NET may refuse to load such a plugin
    Get-ChildItem $target -Recurse -File | Unblock-File
    Write-Host "Installed to $target :"
    Get-ChildItem $target | ForEach-Object { Write-Host "  $($_.Name)" }

    if ($Models) {
        $projects = Get-ParatextValue "Settings_Directory"
        if (-not ($projects -and (Test-Path $projects))) { $projects = "C:\My Paratext 9 Projects" }
        $projectDir = Join-Path $projects $Project
        if (-not (Test-Path $projectDir)) {
            Stop-Install "There is no project folder $projectDir. The plugin is installed, but the models for $Project aren't: get the $Project project onto this computer (Send/Receive) and run this again."
        }
        $dest = Join-Path $projectDir "local\PunctuationHelper"
        Copy-Item (Join-Path $Models "punctuation.json") (New-Item -ItemType Directory -Force $dest) -Force
        foreach ($task in "sentence", "comma") {
            $d = New-Item -ItemType Directory -Force (Join-Path $dest $task)
            foreach ($f in "model.onnx", "vocab.txt", "model.json") { Copy-Item (Join-Path $Models "$task\$f") $d -Force }
        }
        Get-ChildItem $dest -Recurse -File | Unblock-File
        Write-Host "Models for $Project installed to $dest"
    }
}
catch {
    Stop-Install "The install failed: $($_.Exception.Message)"
}
Write-Host ""
Write-Host "Done. Start Paratext, open the project, then Tools > Punctuation Helper..." -ForegroundColor Green
Read-Host "Press Enter to close"
