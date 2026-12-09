"""One zip per project for installing the Punctuation Helper on any Windows computer with Paratext 9:
the plugin, the project's models (work/onnx) and Install.cmd (double-click; no Python or .NET SDK needed).

    work/PunctuationHelper-<project>.zip
        PunctuationHelper-<project>/
            Install.cmd       runs install.ps1 for this project
            install.ps1       = csharp/install.ps1
            Read me.txt
            plugin/           the plugin: from the local build if there is one, else the latest GitHub release
            models/           punctuation.json, sentence/ and comma/ (model.onnx, vocab.txt, model.json)
"""
import io
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOCAL_PLUGIN = REPO / "csharp" / "PunctuationHelperPlugin" / "bin" / "Release" / "plugin"
RELEASE_ZIP = "https://github.com/bobeaton/PunctuationHelperForParatext/releases/latest/download/PunctuationHelperPlugin.zip"
MODEL_FILES = ["punctuation.json"] + [f"{t}/{n}" for t in ("sentence", "comma") for n in ("model.onnx", "vocab.txt", "model.json")]

INSTALL_CMD = r"""@echo off
rem Installs the Punctuation Helper plugin into Paratext 9, and the {project} project's punctuation models.
if not exist "%~dp0plugin\PunctuationHelperForParatext.ptxplg" (
    echo Please extract the whole zip file first ^(right-click it ^> Extract All^), then run Install.cmd
    echo from the extracted folder.
    pause
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -Source "%~dp0plugin" -Models "%~dp0models" -Project "{project}"
"""

README = """Punctuation Helper for the {project} project
{line}

To install (Paratext 9.4 or later):

1. Extract this zip file: right-click it > Extract All.
2. In the extracted folder, double-click Install.cmd.
3. Allow it to make changes (it needs administrator rights to add the plugin to Paratext).
   If Paratext is open, it asks you to close it.

Then in Paratext open the {project} project: Tools > Punctuation Helper...

More: https://github.com/bobeaton/PunctuationHelperForParatext#readme
"""


def _download(url, log):
    """download url with Python; if that fails (e.g. its certificate check fails on a network that
    inspects HTTPS), try again with PowerShell, which uses Windows' own certificate store"""
    try:
        with urllib.request.urlopen(url, timeout=120) as r:
            return r.read()
    except OSError as e:
        first = e
    if sys.platform != "win32":
        raise SystemExit(f"Couldn't download {url}: {first}")
    log(f"  Python couldn't download it ({first}); trying again with PowerShell")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "plugin.zip"
        cmd = ("$ProgressPreference = 'SilentlyContinue'; "
               "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; "
               f"Invoke-WebRequest -UseBasicParsing -Uri '{url}' -OutFile '{out}'")
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
                           capture_output=True, text=True)
        if r.returncode == 0 and out.exists():
            return out.read_bytes()
        raise SystemExit(f"Couldn't download {url}\n  Python: {first}\n"
                         f"  PowerShell: {(r.stderr or r.stdout).strip()}\n"
                         "Download it with a browser and run: python -m punctuation package --config <file> "
                         "--plugin <the downloaded zip>")


def _plugin(dst, source, log):
    """copy the plugin into dst: from source (a folder or .zip), the local build, or the latest GitHub release"""
    src = Path(source) if source else (LOCAL_PLUGIN if (LOCAL_PLUGIN / "PunctuationHelperForParatext.ptxplg").exists() else None)
    if src is not None and src.is_dir():
        shutil.copytree(src, dst)
        log(f"plugin: {src}")
        return
    if src is not None:
        data = src.read_bytes()
        log(f"plugin: {src}")
    else:
        log(f"plugin: downloading {RELEASE_ZIP}")
        data = _download(RELEASE_ZIP, log)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(dst)
    if not (dst / "PunctuationHelperForParatext.ptxplg").exists():
        raise SystemExit(f"{src or RELEASE_ZIP} has no PunctuationHelperForParatext.ptxplg at its top level")


def run(cfg, plugin=None, log=print):
    project = cfg.project_dir.name
    onnx = cfg.work / "onnx"
    missing = [f for f in MODEL_FILES if not (onnx / f).exists()]
    if missing:
        raise SystemExit(f"{onnx} has no {', '.join(missing)}: run 'python -m punctuation export' first")
    name = f"PunctuationHelper-{project}"
    folder = cfg.work / name
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    _plugin(folder / "plugin", plugin, log)
    for f in MODEL_FILES:
        (folder / "models" / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx / f, folder / "models" / f)
    shutil.copy2(REPO / "csharp" / "install.ps1", folder / "install.ps1")
    # .cmd and .txt with Windows line ends; the .cmd is ASCII apart from the project name
    (folder / "Install.cmd").write_bytes(INSTALL_CMD.format(project=project).replace("\n", "\r\n").encode("utf-8"))
    title = f"Punctuation Helper for the {project} project"
    (folder / "Read me.txt").write_bytes(
        README.format(project=project, line="=" * len(title)).replace("\n", "\r\n").encode("utf-8-sig"))
    zpath = cfg.work / f"{name}.zip"
    log(f"zipping {zpath.name} ...")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(cfg.work))
    log(f"-> {zpath} ({zpath.stat().st_size / 2**20:.0f} MB)\n"
        f"   Give it to each computer that will use the plugin: extract it and double-click Install.cmd.")
