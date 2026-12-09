"""python -m punctuation setup [--config abc.json]

A window for writing a project's settings file instead of editing JSON: the Paratext project, the
training (and evaluate) books chosen from a book list like Paratext's own, the punctuation marks, rules
and training parameters. Save writes <name>.json and train-<name>.ps1 (the training commands) into the
repository folder.

The book-list logic (text_from_selection / selection_from_text / entries_text) has no GUI code, so it
can be tested on its own.
"""
import contextlib
import json
import queue
import re
import threading
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path

from .config import (BOOK_ORDER, DEFAULTS, _merge, book_entries, calibration_settings, final_fingerprint,
                     parse_books, plugin_settings, training_fingerprint)

REPO = Path(__file__).resolve().parent.parent


def python_exe():
    """The Python to run the steps with: the repo's .venv one if there is one (the window may have been
    started with another Python that has no torch or scikit-learn), else the one running this window."""
    import sys
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python"):
        exe = REPO / rel
        if exe.exists():
            return str(exe)
    return sys.executable

OT = "GEN EXO LEV NUM DEU JOS JDG RUT 1SA 2SA 1KI 2KI 1CH 2CH EZR NEH EST JOB PSA PRO ECC SNG ISA JER LAM EZK " \
     "DAN HOS JOL AMO OBA JON MIC NAM HAB ZEP HAG ZEC MAL".split()
NT = "MAT MRK LUK JHN ACT ROM 1CO 2CO GAL EPH PHP COL 1TH 2TH 1TI 2TI TIT PHM HEB JAS 1PE 2PE 1JN 2JN 3JN JUD " \
     "REV".split()
DC = "TOB JDT ESG WIS SIR BAR LJE S3Y SUS BEL 1MA 2MA 3MA 4MA 1ES 2ES MAN PS2 DAG LAO".split()
EXTRA = "XXA XXB XXC XXD XXE XXF XXG FRT BAK OTH INT CNC GLO TDX NDX".split()
GRID = OT + NT + DC + EXTRA

NAMES = dict(zip(GRID, [
    "Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy", "Joshua", "Judges", "Ruth", "1 Samuel",
    "2 Samuel", "1 Kings", "2 Kings", "1 Chronicles", "2 Chronicles", "Ezra", "Nehemiah", "Esther (Hebrew)",
    "Job", "Psalms", "Proverbs", "Ecclesiastes", "Song of Songs", "Isaiah", "Jeremiah", "Lamentations",
    "Ezekiel", "Daniel (Hebrew)", "Hosea", "Joel", "Amos", "Obadiah", "Jonah", "Micah", "Nahum", "Habakkuk",
    "Zephaniah", "Haggai", "Zechariah", "Malachi",
    "Matthew", "Mark", "Luke", "John", "Acts", "Romans", "1 Corinthians", "2 Corinthians", "Galatians",
    "Ephesians", "Philippians", "Colossians", "1 Thessalonians", "2 Thessalonians", "1 Timothy", "2 Timothy",
    "Titus", "Philemon", "Hebrews", "James", "1 Peter", "2 Peter", "1 John", "2 John", "3 John", "Jude",
    "Revelation",
    "Tobit", "Judith", "Esther Greek", "Wisdom of Solomon", "Sirach (Ecclesiasticus)", "Baruch",
    "Letter of Jeremiah", "Song of 3 Young Men", "Susanna", "Bel and the Dragon", "1 Maccabees", "2 Maccabees",
    "3 Maccabees", "4 Maccabees", "1 Esdras (Greek)", "2 Esdras (Latin)", "Prayer of Manasseh", "Psalm 151",
    "Daniel Greek", "Laodiceans",
    "Extra A", "Extra B", "Extra C", "Extra D", "Extra E", "Extra F", "Extra G", "Front matter",
    "Back matter", "Other matter", "Introduction", "Concordance", "Glossary", "Topical index", "Names index",
]))


# ---------------------------------------------------------------------------------------------------------
# The 'training' / 'evaluate' string <-> a selection of books (no GUI)

def chapters_text(chs):
    """{1, 2, 3, 7} -> '1-3,7'"""
    out, run = [], []
    for c in sorted(chs):
        if run and c == run[-1] + 1:
            run.append(c)
        else:
            if run:
                out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
            run = [c]
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ",".join(out)


def selection_from_text(text, have=None):
    """'GEN EXO 1-20 RUT MAT-REV' -> (selected books, {book: '1-20' / 'x3' / '1-12 x3'}).
    Books of a range (MAT-REV) that the project doesn't have (not in `have`) are left out; books named on
    their own are kept even if missing. Raises ValueError with a message if the text can't be read."""
    try:
        entries = parse_books(text)
    except SystemExit as e:
        raise ValueError(str(e)) from None
    selected, chapters, repeat = [], {}, {}
    for book, chs, rep, named in entries:
        if not named and have is not None and book not in have:
            continue
        if book not in selected:
            selected.append(book)
        if chs != "all":
            chapters[book] = chs if book not in chapters else chapters[book] + "," + chs
        if rep != 1:
            repeat[book] = rep
    suffix = {}
    for b in selected:
        parts = ([chapters_text(book_entries(f"{b} {chapters[b]}")[0][1])] if b in chapters else []) + \
                ([f"x{repeat[b]}"] if b in repeat else [])
        if parts:
            suffix[b] = " ".join(parts)
    return selected, suffix


def text_from_selection(selected, suffix=None, have=None, min_run=3):
    """Selected books -> 'GEN EXO RUT MAT-REV'. Books with chapters or a repeat keep them ('EXO 1-20').
    A run of at least `min_run` selected books that are consecutive among the project's books (`have`, in
    Paratext's order) is written as a range, since a range skips the books a project doesn't have."""
    suffix = suffix or {}
    sel = set(selected)
    order = [b for b in BOOK_ORDER if have is None or b in have or b in sel]
    out, run = [], []

    def flush():
        if len(run) >= min_run:
            out.append(f"{run[0]}-{run[-1]}")
        else:
            out.extend(run)
        run.clear()

    for b in order:
        if b in sel and b not in suffix:
            run.append(b)
            continue
        flush()
        if b in sel:
            out.append(f"{b} {suffix[b]}")
    flush()
    out.extend(f"{b} {suffix[b]}" if b in suffix else b for b in selected if b not in BOOK_ORDER)
    return " ".join(out)


def entries_text(spec, have=None):
    """A settings file's 'training' / 'evaluate' value (string, older dict form or None) -> string."""
    if spec is None:
        return ""
    if isinstance(spec, str):
        return spec
    selected, suffix = [], {}
    for book, chs, rep, _ in book_entries(spec):
        selected.append(book)
        parts = ([chapters_text(chs)] if chs is not None else []) + ([f"x{rep}"] if rep != 1 else [])
        if parts:
            suffix[book] = " ".join(parts)
    return text_from_selection(selected, suffix, have)


def chapter_set(text, have):
    """-> {(book, chapter): repeat} for the chapters the text selects, using have = {book: {ch: words}}."""
    out = {}
    for book, chs, rep, named in book_entries(text):
        for ch in (have.get(book) or {}):
            if chs is None or ch in chs:
                out[(book, ch)] = rep
    return out


# ---------------------------------------------------------------------------------------------------------
# Paratext projects

def paratext_folder():
    """The 'My Paratext 9 Projects' folder, from the registry if possible."""
    try:
        import winreg
        for key in (r"SOFTWARE\WOW6432Node\Paratext\8", r"SOFTWARE\Paratext\8"):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
                    d = Path(winreg.QueryValueEx(k, "Settings_Directory")[0])
                    if d.is_dir():
                        return d
            except OSError:
                pass
    except ImportError:
        pass
    for d in (Path("C:/My Paratext 9 Projects"), Path("C:/My Paratext 8 Projects")):
        if d.is_dir():
            return d
    return None


def _setting(xml, tag):
    m = re.search(rf"<{tag}>([^<]*)</{tag}>", xml)
    return m.group(1).strip() if m else ""


def paratext_projects(folder):
    """-> [(short name, full name, language, folder)] of the projects in the Paratext folder."""
    out = []
    if not folder:
        return out
    for d in sorted(Path(folder).iterdir(), key=lambda p: p.name.lower()):
        st = d / "Settings.xml"
        if d.name.startswith("_") or not st.is_file():
            continue
        xml = st.read_text(encoding="utf-8-sig", errors="replace")
        out.append((_setting(xml, "Name") or d.name, _setting(xml, "FullName"), _setting(xml, "Language"), d))
    return out


def scan_project(folder, punct):
    """-> {book: {"chapters": {ch: words}, "chars": Counter of the verse text's non-letter characters}}"""
    from .usfm import Masked, Project, chapter_spans, words_of_chapter
    proj = Project(folder)
    out = {}
    for book in proj.books():
        try:
            text, _ = proj.read(book)
        except (OSError, UnicodeDecodeError):
            continue
        chs = {ch: sum(len(v.words) for v in words_of_chapter(text, s, e, punct)[1])
               for ch, (s, e) in chapter_spans(text).items()}
        chars = Counter(c for c in Masked(text).text
                        if not c.isspace() and unicodedata.category(c)[0] in "PSC")
        out[book] = {"chapters": chs, "chars": chars}
    return out


# ---------------------------------------------------------------------------------------------------------
# Writing the settings file and the training script

def _show(s):
    """Invisible characters as \\uXXXX, for editing them in a text box."""
    return "".join(f"\\u{ord(c):04x}" if unicodedata.category(c) in ("Cf", "Cc", "Zs") and c != " " else c
                   for c in s)


def _unshow(s):
    return re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), s)


def settings_json(cfg):
    """The settings as JSON, one setting per line (rules one per line), invisible characters escaped."""
    def dump(v):
        return _show(json.dumps(v, ensure_ascii=False))
    lines = []
    for k, v in cfg.items():
        if k == "rules" and v:
            body = ",\n".join("    " + json.dumps(r, ensure_ascii=False) for r in v)
            lines.append(f'  "{k}": [\n{body}\n  ]')
        else:
            lines.append(f'  "{k}": {dump(v)}')
    return "{\n" + ",\n".join(lines) + "\n}\n"


def training_script(name, cfg):
    """The PowerShell script with the training commands of README section 2."""
    conf = f"{name}.json"
    return f"""# Trains the punctuation models for {conf} (README section 2).
# Written by 'python -m punctuation setup' on {date.today().isoformat()}; run it again after changing the settings.
#
# Run it in the VS Code terminal (Terminal > New Terminal), in the PunctuationHelperForParatext folder:
#     .\\train-{name}.ps1
# The two 'cv' steps take longest (5 trainings each). If the script is stopped, run it again:
# the cross-validation folds that finished are kept. Results go to {cfg["work_dir"]}.

Set-Location -LiteralPath $PSScriptRoot
if (-not $env:VIRTUAL_ENV -and (Test-Path .venv\\Scripts\\Activate.ps1)) {{ . .venv\\Scripts\\Activate.ps1 }}

function Invoke-Step {{
    Write-Host ""
    Write-Host "=== python -m punctuation $args" -ForegroundColor Cyan
    python -m punctuation @args
    if ($LASTEXITCODE -ne 0) {{
        Write-Host "Stopped: this step failed (see the messages above)." -ForegroundColor Red
        exit 1
    }}
}}

Invoke-Step train --config {conf} --task sentence --mode cv
Invoke-Step train --config {conf} --task comma --mode cv
Invoke-Step calibrate --config {conf}
Invoke-Step train --config {conf} --task sentence --mode final
Invoke-Step train --config {conf} --task comma --mode final

Write-Host ""
Write-Host "Training finished. Next (README sections 3 and 4):" -ForegroundColor Green
Write-Host "  python -m punctuation suggest --config {conf} --book MAT --chapters 1-5"
Write-Host "  python -m punctuation export --config {conf}"
Write-Host "  python -m punctuation package --config {conf}"
"""


# ---------------------------------------------------------------------------------------------------------
# Re-running calibrate

SETTING_NAMES = {"project": "the project (tab 1)", "training": "the training books (tab 2)",
                 "evaluate": "the evaluate chapters (tab 2)", "base_model": "the base model",
                 "trust_remote_code": "trust_remote_code", "marks": "the punctuation marks (tab 3)",
                 "word_punctuation": "the word punctuation (tab 3)", "ignore_chars": "the ignore characters (tab 3)",
                 "training_params": "epochs / learning rate / batch size / folds"}


TASKS = ("sentence", "comma")
MODEL_FILES = ["punctuation.json"] + [f"{t}/{n}" for t in TASKS for n in ("model.onnx", "vocab.txt", "model.json")]
CALIBRATION_NAMES = {"precision": "precision (tab 5)", "removal": "removal (tab 5)",
                     "review_min_prob": "'Comma review from' (tab 5)"}


def _json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _newest(*paths):
    """latest modification time of the files (and the files in the folders) given; 0 if none"""
    m = 0
    for p in map(Path, paths):
        if p.is_file():
            m = max(m, p.stat().st_mtime)
        elif p.is_dir():
            m = max([m] + [f.stat().st_mtime for f in p.rglob("*") if f.is_file()])
    return m


def _changes(now, then, names=SETTING_NAMES):
    return [names.get(k, k) for k in now if now.get(k) != then.get(k)]


def _same_file(a, b):
    """b is a copy of a (install copies with the modification time)"""
    return b.is_file() and a.stat().st_size == b.stat().st_size and abs(a.stat().st_mtime - b.stat().st_mtime) < 2


def pipeline_status(cfg, opened=None):
    """Which of train / calibrate / install / package need doing for these settings.
    cfg: the settings (merged with DEFAULTS, work_dir absolute). opened: the settings file as it was opened, used
    for work folders made before the steps recorded the settings they used.
    -> {step: {"state": "ok" | "needed" | "blocked", "why": reason, "steps": [command arguments]}};
       "train" also has "fresh": True when its old cross-validation results must be moved out of the way first."""
    work = Path(cfg["work_dir"])
    old = _merge(DEFAULTS, opened) if opened else None
    out = {}
    # ---- training: the cross-validation runs, then the final models
    now = training_fingerprint(cfg)
    cv_ok, why, fresh = True, "", False
    have_cv = [t for t in TASKS if (work / f"cv_{t}.csv").exists()]
    rec = _json(work / "cv_settings.json")
    then, done = None, list(TASKS)
    if rec is not None:
        then, done = (rec["settings"], rec.get("done", [])) if "settings" in rec else (rec, list(TASKS))
    elif old is not None:
        then = training_fingerprint(old)
    changed = _changes(now, then) if then is not None and have_cv else []
    if changed:
        cv_ok, why, fresh = False, f"changed since the training: {', '.join(changed)}", True
    elif len(have_cv) < len(TASKS) or set(TASKS) - set(done):
        cv_ok = False
        why = ("the models haven't been trained yet" if not have_cv
               else "the training didn't finish (it carries on where it stopped)")
    nowf = final_fingerprint(cfg)
    need_final, final_why = [], ""
    for t in TASKS:
        d = work / "models" / t
        if not (d / "config.json").exists():
            need_final.append(t)
            final_why = final_why or "the final models haven't been trained yet"
            continue
        rec = _json(d / "train_settings.json")
        thenf = rec if rec is not None else (final_fingerprint(old) if old is not None else None)
        ch = _changes(nowf, thenf) if thenf is not None else []
        if ch:
            need_final.append(t)
            final_why = f"changed since the final models were trained: {', '.join(ch)}"
    steps = []
    if not cv_ok:
        steps += [["train", "--task", t, "--mode", "cv"] for t in TASKS] + [["calibrate"]]
    steps += [["train", "--task", t, "--mode", "final"] for t in need_final]
    out["train"] = {"state": "needed" if steps else "ok", "why": why or final_why or "up to date",
                    "steps": steps, "fresh": fresh}
    # ---- calibrate
    if not cv_ok:
        out["calibrate"] = {"state": "blocked", "why": "train first (training runs calibrate too)", "steps": []}
    else:
        want, cal = calibration_settings(cfg), work / "calibration.json"
        rec = _json(work / "calibration_settings.json")
        thenc = rec if rec is not None else (calibration_settings(old) if old is not None else None)
        if not cal.exists():
            st, why = "needed", "calibrate hasn't run yet"
        elif cal.stat().st_mtime < _newest(*(work / f"cv_{t}.csv" for t in TASKS)):
            st, why = "needed", "the training results are newer than the last calibrate"
        elif thenc is not None and thenc != want:
            st, why = "needed", f"changed since calibrate ran: {', '.join(_changes(want, thenc, CALIBRATION_NAMES))}"
        else:
            st, why = "ok", "up to date"
        out["calibrate"] = {"state": st, "why": why, "steps": [["calibrate"]]}
    # ---- the models for the plugin (export), then install / package
    first = "train" if steps else ("run calibrate" if out["calibrate"]["state"] != "ok" else None)
    if first:
        for k in ("install", "package"):
            out[k] = {"state": "blocked", "why": f"{first} first", "steps": []}
        return out
    onnx = work / "onnx"
    export, ewhy = [], ""
    for t in TASKS:
        f = onnx / t / "model.onnx"
        if not f.exists() or f.stat().st_mtime < _newest(work / "models" / t):
            export = [["export"]]
            ewhy = ("the models haven't been prepared for the plugin yet" if not f.exists()
                    else "the models have been trained again since they were prepared for the plugin")
    if not export and _json(onnx / "punctuation.json") != json.loads(json.dumps(plugin_settings(cfg))):
        export, ewhy = [["export", "--settings-only"]], "the punctuation settings, rules or thresholds have changed"
    dst = Path(cfg["project"]) / "local" / "PunctuationHelper"
    if export:
        out["install"] = {"state": "needed", "why": ewhy, "steps": export + [["install"]]}
    elif not (dst / "punctuation.json").exists():
        out["install"] = {"state": "needed", "why": "not installed on this computer yet", "steps": [["install"]]}
    elif not all(_same_file(onnx / f, dst / f) for f in MODEL_FILES):
        out["install"] = {"state": "needed", "why": "the installed models are out of date", "steps": [["install"]]}
    else:
        out["install"] = {"state": "ok", "why": "up to date", "steps": [["install"]]}
    from .package import LOCAL_PLUGIN
    z = work / f"PunctuationHelper-{Path(cfg['project']).name}.zip"
    if export:
        out["package"] = {"state": "needed", "why": ewhy, "steps": export + [["package"]]}
    elif not z.exists():
        out["package"] = {"state": "needed", "why": "the zip hasn't been made yet", "steps": [["package"]]}
    elif z.stat().st_mtime < _newest(*(onnx / f for f in MODEL_FILES), REPO / "csharp" / "install.ps1", LOCAL_PLUGIN):
        out["package"] = {"state": "needed", "why": "the zip is older than the models or the installer",
                          "steps": [["package"]]}
    else:
        out["package"] = {"state": "ok", "why": f"up to date: {z}", "steps": [["package"]]}
    return out


def move_old_results(work):
    """Move the cross-validation and calibrate results out of the way (into work/old-<date>), so that new
    training doesn't carry on from results made with other settings. -> the folder they went to."""
    import time
    work = Path(work)
    dest = work / time.strftime("old-%Y%m%d-%H%M")
    for name in ("cv_sentence.csv", "cv_comma.csv", "cv_settings.json", "calibration.json", "calibration_settings.json"):
        if (work / name).exists():
            dest.mkdir(parents=True, exist_ok=True)
            (work / name).replace(dest / name)
    return dest


# ---------------------------------------------------------------------------------------------------------
# The window

INTRO = """This window writes the settings file that the training and suggestion commands use, instead of \
editing JSON by hand. Go through the tabs from left to right, then click Save.

Save writes two files into the PunctuationHelperForParatext folder:
  •  <name>.json, the settings (the file the commands' --config option names), and
  •  train-<name>.ps1, the five training commands of README section 2 (to run them in the VS Code terminal \
instead: .\\train-<name>.ps1).

Tab 6 then trains the models, installs them on this computer and makes a zip of them for other computers, \
and shows which of those need doing again after a change. Paratext doesn't need to be closed for training: \
the books are only read."""

BOOKS_HELP = """Select the books whose punctuation the models should learn from (click a book to select or \
deselect it). Grey books aren't in the project. The line below shows the selection the way the settings \
file writes it, and you can edit it: add chapters after a book (EXO 1-20, or 1-3,7) or "x3" to count \
chapters three times, e.g. text closest to what will be checked (XXA 1-12 x3). Leave out books whose \
punctuation isn't careful yet (Book statistics shows commas per 100 words)."""

EVAL_HELP = """Optional: chapters within the training set with particularly careful punctuation, to measure \
accuracy on (leave empty to use all the training chapters). Click "Evaluate" above to choose them from the list."""


def run(config=None):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    root = tk.Tk()
    root.title("Punctuation Helper: project setup")
    root.minsize(860, 640)

    st = {
        "loaded": {},             # the settings file as read (unknown keys are kept on save)
        "loaded_path": None,
        "opened": None,           # the settings file as it was opened (not updated by Save)
        "have": None,             # set of the project's books (None = no project chosen)
        "stats": {},              # scan_project result
        "scan_id": 0,
        "suffix": {"training": {}, "evaluate": {}},
        "updating": False,
        "scanning": False,        # counting the project's words in the background
        "after_scan": [],         # what to do when that's done (e.g. show the book statistics)
    }
    v = {k: tk.StringVar() for k in (
        "project", "name", "work_dir", "contact", "training", "evaluate", "target",
        "m_sentence", "m_question", "m_comma", "m_other", "i_sentence", "i_question", "i_comma",
        "word_punctuation", "ignore_chars", "base_model", "p_certain", "p_review", "r_certain", "r_review",
        "review_min_prob", "epochs", "lr", "batch_size", "folds", "status", "train_info", "eval_info",
        "saveto")}
    v["target"].set("training")

    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True, padx=8, pady=(8, 4))

    def tab(title):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text=title)
        return f

    def label(parent, text, wrap=800, **kw):
        lb = ttk.Label(parent, text=text, wraplength=wrap, justify="left", **kw)
        return lb

    # ---- 1. Project ----------------------------------------------------------------------------------
    t1 = tab("1. Project")
    label(t1, INTRO).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))
    pt_folder = paratext_folder()
    projects = paratext_projects(pt_folder)
    proj_labels = [f"{n}  —  {full}" + (f"  ({lang})" if lang else "") for n, full, lang, _ in projects]

    ttk.Label(t1, text="Paratext project:").grid(row=1, column=0, sticky="w", pady=3)
    proj_box = ttk.Combobox(t1, values=proj_labels, state="readonly", width=60)
    proj_box.grid(row=1, column=1, sticky="we", pady=3)
    ttk.Button(t1, text="Browse...", command=lambda: browse_project()).grid(row=1, column=2, padx=6)
    ttk.Label(t1, textvariable=v["project"], foreground="#555").grid(row=2, column=1, sticky="w")

    ttk.Label(t1, text="Settings name:").grid(row=3, column=0, sticky="w", pady=(12, 3))
    ttk.Entry(t1, textvariable=v["name"], width=30).grid(row=3, column=1, sticky="w", pady=(12, 3))
    ttk.Label(t1, textvariable=v["saveto"], foreground="#555").grid(row=4, column=1, sticky="w")
    ttk.Label(t1, text="Work folder:").grid(row=5, column=0, sticky="w", pady=(12, 3))
    ttk.Entry(t1, textvariable=v["work_dir"], width=30).grid(row=5, column=1, sticky="w", pady=(12, 3))
    label(t1, "Where models, results and backups go (inside this folder). When retraining with different books, "
              "use a new work folder, e.g. work-ABC-2 (README section 6).", wrap=600,
          foreground="#555").grid(row=6, column=1, sticky="w")
    ttk.Label(t1, text="Contact:").grid(row=7, column=0, sticky="w", pady=(12, 3))
    ttk.Entry(t1, textvariable=v["contact"], width=30).grid(row=7, column=1, sticky="w", pady=(12, 3))
    label(t1, "The name shown on the helper pages if something goes wrong.", foreground="#555").grid(
        row=8, column=1, sticky="w")
    ttk.Button(t1, text="Open existing settings...", command=lambda: open_settings()).grid(
        row=9, column=1, sticky="w", pady=(24, 0))
    t1.columnconfigure(1, weight=1)

    def name_changed(*_):
        n = v["name"].get().strip()
        v["saveto"].set(f"Saved as {REPO / (n + '.json')} and train-{n}.ps1" if n else "")
    v["name"].trace_add("write", name_changed)

    # ---- 2. Training books ---------------------------------------------------------------------------
    t2 = tab("2. Training books")
    label(t2, BOOKS_HELP, wrap=820).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
    left = ttk.Frame(t2)
    left.grid(row=1, column=0, sticky="n", padx=(0, 8))
    lists_frame = tk.Frame(t2, bd=1, relief="sunken", bg="white")
    lists_frame.grid(row=1, column=1, sticky="nsew")
    t2.columnconfigure(1, weight=1)
    t2.rowconfigure(1, weight=1)

    rows = 30
    listboxes = []
    for c in range((len(GRID) + rows - 1) // rows):
        books = GRID[c * rows:(c + 1) * rows]
        lb = tk.Listbox(lists_frame, selectmode="multiple", exportselection=False, height=rows, width=22,
                        bd=0, highlightthickness=0, activestyle="none", selectbackground="#1a73e8",
                        selectforeground="white")
        for b in books:
            lb.insert("end", NAMES[b])
        lb.grid(row=0, column=c, sticky="nsew", padx=(4, 0))
        lists_frame.columnconfigure(c, weight=1)
        lb.bind("<<ListboxSelect>>", lambda e: grid_clicked())
        listboxes.append((lb, books))
    lists_frame.rowconfigure(0, weight=1)

    def grid_selected():
        sel = []
        for lb, books in listboxes:
            sel.extend(books[i] for i in lb.curselection())
        return sel

    def show_selection(sel):
        sel = set(sel)
        for lb, books in listboxes:
            lb.selection_clear(0, "end")
            for i, b in enumerate(books):
                if b in sel:
                    lb.selection_set(i)

    def grid_clicked():
        have = st["have"]
        sel = [b for b in grid_selected() if have is None or b in have]
        show_selection(sel)                         # grey (missing) books can't be selected
        target = v["target"].get()
        # books typed in the text that the grid doesn't show are kept
        try:
            prev, _ = selection_from_text(v[target].get(), have)
        except ValueError:
            prev = []
        sel += [b for b in prev if b not in GRID or (have is not None and b not in have)]
        st["updating"] = True
        v[target].set(text_from_selection(sel, st["suffix"][target], have))
        st["updating"] = False
        update_info()

    def select_books(group):
        have = st["have"]
        sel = set(grid_selected()) | {b for b in group if have is None or b in have}
        show_selection(sel)
        grid_clicked()

    for text, group in (("All Books", GRID), ("Old Testament", OT), ("New Testament", NT),
                        ("Deuterocanon", DC), ("Extra material", EXTRA)):
        ttk.Button(left, text=text, width=16, command=lambda g=group: select_books(g)).pack(pady=2)
    ttk.Button(left, text="Deselect All", width=16,
               command=lambda: (show_selection([]), grid_clicked())).pack(pady=(14, 2))
    ttk.Button(left, text="Book statistics...", width=16, command=lambda: book_stats()).pack(pady=(14, 2))
    ttk.Label(left, text="The list fills:").pack(pady=(18, 2), anchor="w")
    for t, val in (("Training", "training"), ("Evaluate", "evaluate")):
        ttk.Radiobutton(left, text=t, value=val, variable=v["target"],
                        command=lambda: text_changed(v["target"].get())).pack(anchor="w")

    bottom = ttk.Frame(t2)
    bottom.grid(row=2, column=0, columnspan=2, sticky="we", pady=(8, 0))
    bottom.columnconfigure(1, weight=1)
    ttk.Label(bottom, text="Training:").grid(row=0, column=0, sticky="w")
    e_train = ttk.Entry(bottom, textvariable=v["training"], font=("Consolas", 11))
    e_train.grid(row=0, column=1, sticky="we", pady=2)
    ttk.Label(bottom, textvariable=v["train_info"], foreground="#555").grid(row=1, column=1, sticky="w")
    ttk.Label(bottom, text="Evaluate:").grid(row=2, column=0, sticky="w", pady=(6, 0))
    e_eval = ttk.Entry(bottom, textvariable=v["evaluate"], font=("Consolas", 11))
    e_eval.grid(row=2, column=1, sticky="we", pady=(6, 2))
    ttk.Label(bottom, textvariable=v["eval_info"], foreground="#555").grid(row=3, column=1, sticky="w")
    label(bottom, EVAL_HELP, wrap=760, foreground="#555").grid(row=4, column=1, sticky="w")
    e_train.bind("<FocusIn>", lambda e: (v["target"].set("training"), text_changed("training")))
    e_eval.bind("<FocusIn>", lambda e: (v["target"].set("evaluate"), text_changed("evaluate")))

    def text_changed(which, *_):
        """The text was edited: show its books in the list (if it's the one the list fills)."""
        if st["updating"]:
            return
        try:
            sel, suffix = selection_from_text(v[which].get(), st["have"])
        except ValueError:
            update_info()
            return
        st["suffix"][which] = suffix
        if v["target"].get() == which:
            show_selection(sel)
        update_info()

    v["training"].trace_add("write", lambda *_: text_changed("training"))
    v["evaluate"].trace_add("write", lambda *_: text_changed("evaluate"))

    def describe(text):
        if not text.strip():
            return None, ""
        try:
            sel, _ = selection_from_text(text, st["have"])
        except ValueError as e:
            return None, f"⚠ {e}"
        have = st["have"]
        missing = [b for b in sel if have is not None and b not in have]
        if missing:
            return None, f"⚠ Not in the project: {' '.join(missing)}"
        stats = {b: s["chapters"] for b, s in st["stats"].items()}
        if not stats:
            return None, f"{len(sel)} books" + (" (counting words...)" if have else "")
        chs = chapter_set(text, stats)
        words = sum(stats[b][c] * r for (b, c), r in chs.items())
        return chs, f"{len(sel)} books, {len(chs)} chapters, {words:,} words" + \
            (" (repeats counted)" if any(r != 1 for r in chs.values()) else "")

    def update_info():
        tr, msg = describe(v["training"].get())
        v["train_info"].set(msg)
        ev, msg = describe(v["evaluate"].get())
        if ev and tr is not None:
            outside = [k for k in ev if k not in tr]
            if outside:
                msg += f"   ⚠ {len(outside)} of these chapters aren't in the training set"
        v["eval_info"].set(msg or "(all the training chapters)")

    def when_counted(fn, what):
        """run fn now if the books have been counted, else when they have (with a wait cursor meanwhile)"""
        if st["stats"]:
            fn()
        elif st["scanning"]:
            st["after_scan"].append(fn)
            v["status"].set(f"{what}: still counting the words, one moment...")
        else:
            messagebox.showinfo(what, "Choose a project first (tab 1).")

    def book_stats():
        when_counted(show_book_stats, "Book statistics")

    def show_book_stats():
        w = tk.Toplevel(root)
        w.title("Books: words and punctuation")
        cols = ("book", "chapters", "words", "commas", "ends")
        tv = ttk.Treeview(w, columns=cols, show="headings", height=25)
        for c, t, wd in zip(cols, ("Book", "Chapters", "Words", "Commas per 100 words",
                                   "Sentence ends per 100 words"), (160, 70, 80, 150, 180)):
            tv.heading(c, text=t)
            tv.column(c, width=wd, anchor="w" if c == "book" else "e")
        comma, ends = _unshow(v["m_comma"].get()), _unshow(v["m_sentence"].get() + v["m_question"].get())
        for b in [b for b in BOOK_ORDER if b in st["stats"]]:
            s = st["stats"][b]
            nw = sum(s["chapters"].values())
            if not nw:
                continue
            nc = sum(s["chars"][c] for c in set(comma))
            ne = sum(s["chars"][c] for c in set(ends))
            tv.insert("", "end", values=(f"{b}  {NAMES.get(b, '')}", len(s["chapters"]), f"{nw:,}",
                                         f"{100 * nc / nw:.1f}", f"{100 * ne / nw:.1f}"))
        sb = ttk.Scrollbar(w, orient="vertical", command=tv.yview)
        tv.configure(yscrollcommand=sb.set)
        tv.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    # ---- 3. Punctuation ------------------------------------------------------------------------------
    t3 = tab("3. Punctuation")
    label(t3, "Which characters the models learn, and which mark is written for each kind. Invisible characters "
              "are shown as \\u codes (e.g. \\u200d is the zero-width joiner). The defaults suit Devanagari "
              "scripts with the danda (।).", wrap=820).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 10))
    fields = [("Sentence ends", "m_sentence", "i_sentence"), ("Question marks", "m_question", "i_question"),
              ("Commas", "m_comma", "i_comma"), ("Other marks (left alone)", "m_other", None)]
    ttk.Label(t3, text="Characters that count as").grid(row=1, column=1, sticky="w")
    ttk.Label(t3, text="Mark to insert").grid(row=1, column=2, sticky="w", padx=(12, 0))
    big = ("Segoe UI", 12)
    for r, (t, m, i) in enumerate(fields, start=2):
        ttk.Label(t3, text=t + ":").grid(row=r, column=0, sticky="w", pady=2)
        ttk.Entry(t3, textvariable=v[m], width=24, font=big).grid(row=r, column=1, sticky="w")
        if i:
            ttk.Entry(t3, textvariable=v[i], width=6, font=big).grid(row=r, column=2, sticky="w", padx=(12, 0))
    ttk.Label(t3, text="Word punctuation:").grid(row=6, column=0, sticky="w", pady=(12, 2))
    ttk.Entry(t3, textvariable=v["word_punctuation"], width=40, font=big).grid(
        row=6, column=1, columnspan=2, sticky="w", pady=(12, 2))
    label(t3, "characters stripped off the edges of words to find the word itself (punctuation, quotes, brackets)",
          foreground="#555").grid(row=7, column=1, columnspan=3, sticky="w")
    ttk.Label(t3, text="Ignore characters:").grid(row=8, column=0, sticky="w", pady=(12, 2))
    ttk.Entry(t3, textvariable=v["ignore_chars"], width=40, font=big).grid(
        row=8, column=1, columnspan=2, sticky="w", pady=(12, 2))
    label(t3, "characters removed from words before the models see them (the text itself isn't changed)",
          foreground="#555").grid(row=9, column=1, columnspan=3, sticky="w")
    ttk.Button(t3, text="Show the punctuation in the training books",
               command=lambda: when_counted(show_chars, "Punctuation")).grid(
        row=10, column=1, columnspan=2, sticky="w", pady=(16, 4))
    chars_box = tk.Text(t3, height=9, width=90, font=("Segoe UI", 11), wrap="word")
    chars_box.grid(row=11, column=0, columnspan=4, sticky="nsew")
    t3.rowconfigure(11, weight=1)
    t3.columnconfigure(3, weight=1)

    def show_chars():
        chars_box.delete("1.0", "end")
        try:
            sel, _ = selection_from_text(v["training"].get(), st["have"])
        except ValueError:
            sel = []
        books = [b for b in (sel or st["stats"]) if b in st["stats"]]
        total = sum((st["stats"][b]["chars"] for b in books), Counter())
        chars_box.insert("end", f"In {'the training books' if sel else 'all the books'} (verse text only), "
                                "most frequent first:\n\n")
        for c, n in total.most_common():
            name = unicodedata.name(c, "").lower()
            chars_box.insert("end", f"{_show(c)}  {n:,}  ({name})\n" if name else f"{_show(c)}  {n:,}\n")

    # ---- 4. Rules ------------------------------------------------------------------------------------
    t4 = tab("4. Rules")
    label(t4, "Project conventions that override the models (optional). One rule per line, between [ and ], "
              "separated by commas. Two kinds so far:\n"
              '  {"type": "comma_after", "words": ["brothers"], "unless_next": ["that"], '
              '"reason": "comma after a vocative"}\n'
              '  {"type": "no_comma_before", "words": ["that"], "unless_after": ["brothers"], '
              '"reason": "no comma before \'that\'"}', wrap=820).pack(anchor="w", pady=(0, 8))
    rules_box = tk.Text(t4, height=20, font=("Segoe UI", 11), wrap="word", undo=True)
    rules_box.pack(fill="both", expand=True)

    def rules_text(rules):
        if not rules:
            return "[\n]"
        return "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rules) + "\n]"

    # ---- 5. Advanced ---------------------------------------------------------------------------------
    t5 = tab("5. Advanced")
    label(t5, "These rarely need changing (see README section 1).", wrap=820).grid(
        row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))
    adv = [
        ("Base model", "base_model", "the Hugging Face model that is fine-tuned", 40),
        ("Precision: certain", "p_certain", "how often 'certain' suggestions to add a mark must have been right "
                                            "in cross-validation", 8),
        ("Precision: review", "p_review", "the same for 'review' suggestions", 8),
        ("Removal: certain", "r_certain", "suggestions to remove a mark: at most this share of the existing "
                                          "marks they would have contradicted", 8),
        ("Removal: review", "r_review", "the same for 'review'", 8),
        ("Comma review from", "review_min_prob", "suggest adding a comma (for review) from this comma-model "
                                                 "probability", 8),
        ("Epochs", "epochs", "training passes over the text", 8),
        ("Learning rate", "lr", "", 8),
        ("Batch size", "batch_size", "lower it if the GPU runs out of memory", 8),
        ("Folds", "folds", "cross-validation trainings per model", 8),
    ]
    for r, (t, k, hint, wd) in enumerate(adv, start=1):
        ttk.Label(t5, text=t + ":").grid(row=r, column=0, sticky="w", pady=3)
        ttk.Entry(t5, textvariable=v[k], width=wd).grid(row=r, column=1, sticky="w", padx=(0, 10))
        label(t5, hint, wrap=520, foreground="#555").grid(row=r, column=2, sticky="w")
    label(t5, "After changing the precision, removal or 'Comma review from' settings, run calibrate again on "
              "the next tab (it takes seconds; no retraining).", wrap=820, foreground="#555").grid(
        row=len(adv) + 1, column=0, columnspan=3, sticky="w", pady=(14, 0))

    # ---- 6. Train and install ------------------------------------------------------------------------
    t6 = tab("6. Train and install")
    label(t6, "Bring the models up to date, from the top down. A ✓ means that step is up to date; ● means it "
              "needs doing, for the reason given. Each button saves the settings first. Training takes a while "
              "(on a laptop GPU, about an hour for 300,000 words); you can stop it and carry on later, and use "
              "Paratext meanwhile.", wrap=860).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))
    STEPS = [("train", "Train the models"), ("calibrate", "Run calibrate"),
             ("install", "Install on this computer"), ("package", "Make the zip for other computers")]
    marks6, buttons6, whys6 = {}, {}, {}
    for r, (key, text) in enumerate(STEPS, start=1):
        marks6[key] = ttk.Label(t6, text="", width=2, font=("Segoe UI", 13, "bold"))
        marks6[key].grid(row=r, column=0, sticky="w", pady=3)
        buttons6[key] = ttk.Button(t6, text=text, width=30, command=lambda k=key: run_step(k))
        buttons6[key].grid(row=r, column=1, sticky="w", padx=(0, 10), pady=3)
        whys6[key] = label(t6, "", wrap=620)
        whys6[key].grid(row=r, column=2, sticky="w")
    run_bar = ttk.Frame(t6)
    run_bar.grid(row=len(STEPS) + 1, column=0, columnspan=3, sticky="we", pady=(12, 4))
    stop_btn = ttk.Button(run_bar, text="Stop", command=lambda: stop_run())
    stop_btn.pack(side="left")
    stop_btn.state(["disabled"])
    ttk.Button(run_bar, text="Check again", command=lambda: refresh_run()).pack(side="left", padx=6)
    run_info = tk.StringVar()
    ttk.Label(run_bar, textvariable=run_info, foreground="#555").pack(side="left", padx=10)
    log_frame = ttk.Frame(t6)
    log_frame.grid(row=len(STEPS) + 2, column=0, columnspan=3, sticky="nsew")
    t6.rowconfigure(len(STEPS) + 2, weight=1)
    t6.columnconfigure(2, weight=1)
    log_box = tk.Text(log_frame, height=12, font=("Consolas", 10), wrap="word")
    log_sb = ttk.Scrollbar(log_frame, orient="vertical", command=log_box.yview)
    log_box.configure(yscrollcommand=log_sb.set)
    log_box.pack(side="left", fill="both", expand=True)
    log_sb.pack(side="right", fill="y")
    log_box.tag_configure("shout", foreground="#b35900", font=("Consolas", 10, "bold"))
    log_box.tag_configure("step", foreground="#1a5fb4", font=("Consolas", 10, "bold"))
    log_box.tag_configure("bad", foreground="#c01c28", font=("Consolas", 10, "bold"))
    run = {"proc": None, "status": {}, "cr": False, "logfile": None, "stopped": False}

    def window_settings():
        """-> (name, settings merged with the defaults, work_dir absolute), or raises ValueError"""
        name, cfg = collect()
        full = _merge(DEFAULTS, cfg)
        full["work_dir"] = str((REPO / cfg["work_dir"]).resolve())
        return name, full

    def refresh_run():
        if run["proc"]:
            return
        try:
            _, full = window_settings()
            status = pipeline_status(full, st["opened"])
        except (ValueError, OSError, SystemExit) as e:
            for key, _ in STEPS:
                marks6[key].config(text="–", foreground="#888")
                buttons6[key].state(["disabled"])
                whys6[key].config(text="")
            whys6["train"].config(text=f"Not possible yet: {str(e).lstrip('⚠ ')}")
            return
        run["status"] = status
        for key, _ in STEPS:
            s6 = status[key]
            marks6[key].config(text={"ok": "✓", "needed": "●", "blocked": "–"}[s6["state"]],
                               foreground={"ok": "#2e7d32", "needed": "#b35900", "blocked": "#888"}[s6["state"]])
            whys6[key].config(text=s6["why"])
            # a step that's up to date can still be done again (e.g. install on a second project copy), except
            # training, which would only repeat itself
            usable = s6["state"] == "needed" or (s6["state"] == "ok" and key != "train")
            buttons6[key].state(["!disabled"] if usable else ["disabled"])

    def log(text, tag=None):
        """add process output to the log (a lone \\r, as in progress bars, overwrites the line)"""
        for part in re.split(r"(\r\n|\r|\n)", text):
            if part in ("\n", "\r\n"):
                log_box.insert("end", "\n")
                run["cr"] = False
            elif part == "\r":
                run["cr"] = True
            elif part:
                if run["cr"]:
                    log_box.delete("end-1c linestart", "end-1c")
                    run["cr"] = False
                start = log_box.index("end-1c")
                log_box.insert("end", part, tag or ())
                if ">>>" in part:
                    log_box.tag_add("shout", start, "end-1c")
        log_box.see("end")
        if run["logfile"]:
            try:
                with open(run["logfile"], "a", encoding="utf-8") as f:
                    f.write(text.replace("\r\n", "\n"))
            except OSError:
                pass

    def run_step(key):
        refresh_run()
        s6 = run["status"].get(key)
        if not s6 or s6["state"] == "blocked":
            return
        if not save(quiet=True):
            return
        name, full = window_settings()
        work = Path(full["work_dir"])
        steps = s6["steps"]
        if key == "train" and s6.get("fresh"):
            if not messagebox.askyesno(
                    "Train", f"The work folder {work} has training results made with other settings "
                             f"({s6['why'].split(': ', 1)[-1]}). They'll be moved into a folder named old-<date> "
                             "inside it, and the models trained afresh.\n\n(To keep them side by side instead, "
                             "choose a new work folder on tab 1.)\n\nGo ahead?"):
                return
            moved = move_old_results(work)
            st["opened"] = None
            log(f"Moved the old results to {moved}\n")
        if any(a[0] == "install" for a in steps):
            from .usfm import paratext_running
            while paratext_running():
                if not messagebox.askokcancel("Install", "Please close Paratext first (the plugin may have the "
                                                         "models open), then click OK."):
                    return
        work.mkdir(parents=True, exist_ok=True)
        run["logfile"] = work / "run_log.txt"
        run["stopped"] = False
        for b in buttons6.values():
            b.state(["disabled"])
        stop_btn.state(["!disabled"])
        busy(True)
        run_next(list(steps), f"{name}.json", key)

    def run_next(steps, conf, key, t_all=None):
        import subprocess
        import sys
        import time
        t_all = t_all or time.time()
        if not steps or run["stopped"]:
            busy(False)
            stop_btn.state(["disabled"])
            mins = (time.time() - t_all) / 60
            run_info.set("Stopped." if run["stopped"] else f"Finished ({mins:.0f} min).")
            refresh_run()
            if not run["stopped"]:
                after = run["status"].get(key, {})
                if key == "install" and after.get("state") == "ok":
                    log("Done. In Paratext: open the project, then Tools > Punctuation Helper "
                        "(restart that window if it was open).\n", "step")
                if key == "package" and after.get("state") == "ok":
                    log("Done. Give the zip to each computer that will use the plugin: extract it and "
                        "double-click Install.cmd.\n", "step")
            return
        args = steps[0] + ["--config", conf]
        cmd = [python_exe(), "-u", "-m", "punctuation"] + args
        log(f"\n=== python -m punctuation {' '.join(args)}   ({time.strftime('%H:%M')})\n", "step")
        run_info.set(f"Running: {' '.join(steps[0])} ...")
        env = dict(__import__("os").environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        try:
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as e:
            log(f"Couldn't start it: {e}\n", "bad")
            run_next([], conf, key, t_all)
            return
        run["proc"] = proc
        q = queue.Queue()

        def reader():
            import codecs
            dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
            while True:
                chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(1)
                if not chunk:
                    break
                q.put(dec.decode(chunk))
            q.put(dec.decode(b"", final=True))
            q.put(None)

        threading.Thread(target=reader, daemon=True).start()
        t0 = time.time()

        def poll():
            finished = False
            text = []
            while not q.empty():
                item = q.get()
                if item is None:
                    finished = True
                    break
                text.append(item)
            if text:
                log("".join(text))
            if not finished:
                run_info.set(f"Running: {' '.join(steps[0])} ({(time.time() - t0) / 60:.0f} min)")
                root.after(200, poll)
                return
            code = proc.wait()
            run["proc"] = None
            if code != 0 and not run["stopped"]:
                log(f"\nStopped: this step failed (exit code {code}; see the messages above).\n", "bad")
                if "No module named" in log_box.get("1.0", "end")[-3000:]:
                    log(f"A Python package is missing for {python_exe()}. Set up the .venv folder and run "
                        "'pip install -r requirements.txt' in it (see 'Getting started' in the README).\n", "bad")
                run_next([], conf, key, t_all)
                return
            run_next(steps[1:], conf, key, t_all)

        root.after(200, poll)

    def stop_run():
        if run["proc"] and messagebox.askyesno("Stop", "Stop it now? Training can carry on later: the "
                                                       "cross-validation folds that finished are kept."):
            run["stopped"] = True
            run["proc"].terminate()
            log("\nStopped.\n", "bad")

    def on_close():
        if run["proc"]:
            if not messagebox.askyesno("Close", "Something is still running. Stop it and close?"):
                return
            run["stopped"] = True
            run["proc"].terminate()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    nb.bind("<<NotebookTabChanged>>", lambda e: refresh_run() if nb.index("current") == 5 else None)

    def busy(on):
        """wait cursor while something runs in the background (nested calls are counted)"""
        st["busy"] = st.get("busy", 0) + (1 if on else -1)
        root.config(cursor="watch" if st["busy"] > 0 else "")
        root.update_idletasks()

    # ---- buttons -------------------------------------------------------------------------------------
    bar = ttk.Frame(root, padding=(8, 0, 8, 8))
    bar.pack(fill="x")
    ttk.Label(bar, textvariable=v["status"], foreground="#555").pack(side="left")
    ttk.Button(bar, text="Close", command=lambda: on_close()).pack(side="right")
    ttk.Button(bar, text="Save", command=lambda: save()).pack(side="right", padx=6)

    # ---- loading -------------------------------------------------------------------------------------
    def fill(cfg):
        c = json.loads(json.dumps(DEFAULTS))
        for k, val in cfg.items():
            if isinstance(val, dict) and isinstance(c.get(k), dict) and k not in ("training", "evaluate"):
                c[k].update(val)
            else:
                c[k] = val
        m, i = c["marks"], c["insert"]
        for k in ("sentence", "question", "comma", "other"):
            v["m_" + k].set(_show(m.get(k, "")))
        for k in ("sentence", "question", "comma"):
            v["i_" + k].set(_show(i.get(k, "")))
        v["word_punctuation"].set(_show(c["word_punctuation"]))
        v["ignore_chars"].set(_show(c["ignore_chars"]))
        v["base_model"].set(c["base_model"])
        v["p_certain"].set(c["precision"]["certain"])
        v["p_review"].set(c["precision"]["review"])
        v["r_certain"].set(c["removal"]["certain"])
        v["r_review"].set(c["removal"]["review"])
        v["review_min_prob"].set(c["comma"].get("review_min_prob", 0.3))
        tp = c["training_params"]
        for k in ("epochs", "lr", "batch_size", "folds"):
            v[k].set(tp.get(k, ""))
        v["contact"].set(c.get("contact", ""))
        rules_box.delete("1.0", "end")
        rules_box.insert("1.0", rules_text(c.get("rules")))
        if c.get("project"):
            set_project(Path(c["project"]), keep_names=True)
        v["work_dir"].set(c.get("work_dir") or "")
        v["training"].set(entries_text(c.get("training"), st["have"]))
        v["evaluate"].set(entries_text(c.get("evaluate"), st["have"]))

    def set_project(folder, keep_names=False):
        from .usfm import Project
        folder = Path(folder)
        if not folder.is_dir():
            v["status"].set(f"Project folder not found: {folder}")
            return
        v["project"].set(str(folder))
        for i, p in enumerate(projects):
            if p[3].resolve() == folder.resolve():
                proj_box.current(i)
        try:
            st["have"] = set(Project(folder).books())
        except SystemExit as e:
            st["have"] = set()
            v["status"].set(str(e))
        for lb, books in listboxes:
            for i, b in enumerate(books):
                lb.itemconfig(i, foreground="black" if b in st["have"] else "#a0a0a0")
        if not keep_names:
            short = folder.name
            v["name"].set(re.sub(r"[^A-Za-z0-9_-]", "", short).lower() or "project")
            v["work_dir"].set(f"work-{short}")
        st["stats"] = {}
        st["scan_id"] += 1
        sid = st["scan_id"]
        punct = _unshow(v["word_punctuation"].get())
        result = {}

        def work():
            try:
                result["stats"] = scan_project(folder, punct)
            except BaseException as e:          # SystemExit from Project, decoding errors...
                result["error"] = str(e)

        def poll():
            if sid != st["scan_id"]:
                return
            if "stats" not in result and "error" not in result:
                root.after(200, poll)
                return
            st["scanning"] = False
            busy(False)
            if "stats" in result:
                st["stats"] = result["stats"]
                v["status"].set(f"{folder.name}: {len(st['have'])} books")
                update_info()
                todo, st["after_scan"] = st["after_scan"], []
                for fn in todo:
                    fn()
            else:
                st["after_scan"] = []
                v["status"].set(f"Couldn't read the books: {result['error']}")

        v["status"].set(f"{folder.name}: counting words...")
        if not st["scanning"]:
            st["scanning"] = True
            busy(True)
        threading.Thread(target=work, daemon=True).start()
        root.after(200, poll)
        for which in ("training", "evaluate"):
            text_changed(which)
        update_info()

    def project_picked(_=None):
        i = proj_box.current()
        if i >= 0:
            set_project(projects[i][3])
    proj_box.bind("<<ComboboxSelected>>", project_picked)

    def browse_project():
        d = filedialog.askdirectory(title="The Paratext project's folder", initialdir=pt_folder or "C:/")
        if d:
            set_project(Path(d))

    def open_settings(path=None):
        path = path or filedialog.askopenfilename(title="Settings file", initialdir=REPO,
                                                  filetypes=[("Settings", "*.json")])
        if not path:
            return
        path = Path(path)
        try:
            cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as e:
            messagebox.showerror("Open settings", f"Couldn't read {path}:\n{e}")
            return
        st["loaded"], st["loaded_path"], st["opened"] = cfg, path, cfg
        v["name"].set(path.stem)
        fill(cfg)
        wd = Path(cfg.get("work_dir") or "work")
        if not wd.is_absolute() and path.parent.resolve() != REPO:
            # the work folder is relative to the settings file, which Save writes into this folder
            v["work_dir"].set(str((path.parent / wd).resolve()))
        v["status"].set(f"Opened {path}")

    # ---- saving --------------------------------------------------------------------------------------
    def collect():
        """-> (name, settings dict) or raises ValueError with a message for the user."""
        name = v["name"].get().strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Settings name: use letters, digits, - and _ only (tab 1).")
        if not v["project"].get():
            raise ValueError("Choose the Paratext project (tab 1).")
        training = " ".join(v["training"].get().split())
        if not training:
            raise ValueError("Choose the training books (tab 2).")
        evaluate = " ".join(v["evaluate"].get().split()) or None
        for what, text in (("Training", training), ("Evaluate", evaluate)):
            if text:
                _, msg = describe(text)
                if msg.startswith("⚠"):
                    raise ValueError(f"{what} (tab 2): {msg[2:]}")
        try:
            rules = json.loads(rules_box.get("1.0", "end").strip() or "[]")
            if not isinstance(rules, list) or not all(isinstance(r, dict) and "type" in r for r in rules):
                raise ValueError("expected a list of rules like {\"type\": ..., \"words\": [...]}")
        except ValueError as e:
            raise ValueError(f"Rules (tab 4): {e}") from None

        def num(k, kind=float):
            try:
                return kind(v[k].get())
            except ValueError:
                raise ValueError(f"Advanced (tab 5): {v[k].get()!r} isn't a number") from None

        cfg = dict(st["loaded"])
        cfg.update({
            "project": v["project"].get().replace("\\", "/"),
            "training": training,
            "evaluate": evaluate,
            "base_model": v["base_model"].get().strip(),
            "marks": {k: _unshow(v["m_" + k].get()) for k in ("sentence", "question", "comma", "other")},
            "insert": {k: _unshow(v["i_" + k].get()) for k in ("sentence", "question", "comma")},
            "word_punctuation": _unshow(v["word_punctuation"].get()),
            "ignore_chars": _unshow(v["ignore_chars"].get()),
            "precision": {"certain": num("p_certain"), "review": num("p_review")},
            "removal": {"certain": num("r_certain"), "review": num("r_review")},
            "comma": {**cfg.get("comma", {}), "review_min_prob": num("review_min_prob")},
            "rules": rules,
            "training_params": {**cfg.get("training_params", {}), "epochs": num("epochs", int),
                                "lr": num("lr"), "batch_size": num("batch_size", int),
                                "folds": num("folds", int)},
            "work_dir": v["work_dir"].get().strip() or f"work-{name}",
            "contact": v["contact"].get().strip(),
        })
        for k in ("sentence", "question", "comma"):
            if not cfg["insert"][k]:
                raise ValueError(f"Punctuation (tab 3): the mark to insert for {k} is empty.")
        order = [k for k in DEFAULTS if k in cfg]
        return name, {k: cfg[k] for k in order + [k for k in cfg if k not in order]}

    def save(quiet=False):
        """-> True if saved"""
        try:
            name, cfg = collect()
        except ValueError as e:
            messagebox.showerror("Save", str(e))
            return False
        path, script = REPO / f"{name}.json", REPO / f"train-{name}.ps1"
        if path.exists() and path != st["loaded_path"]:
            if not messagebox.askyesno("Save", f"{path.name} already exists. Replace it?"):
                return False
        work = REPO / cfg["work_dir"]
        if (work / "cv_sentence.csv").exists() or (work / "models").exists():
            loaded = st["loaded"]
            same = all(" ".join(entries_text(loaded.get(k), st["have"]).split()) == (cfg[k] or "")
                       for k in ("training", "evaluate"))
            if not (same and st["loaded_path"]):
                if not messagebox.askyesno(
                        "Save", f"The work folder {cfg['work_dir']} already has results from earlier training. "
                                "The cross-validation runs would reuse them, so with different books they'd "
                                "mix old and new results. A new work folder (tab 1) is usually better "
                                "(README section 6).\n\nSave with this work folder anyway?"):
                    return False
        path.write_text(settings_json(cfg), encoding="utf-8")
        script.write_text(training_script(name, cfg), encoding="utf-8-sig")   # BOM: Windows PowerShell 5
        st["loaded"], st["loaded_path"] = cfg, path
        v["status"].set(f"Saved {path.name} and {script.name}")
        if not quiet:
            messagebox.showinfo("Saved", f"Saved\n  {path}\n  {script}\n\nTo train the models, use tab 6 "
                                         f"('Train and install'), or run this in the VS Code terminal (in the "
                                         f"PunctuationHelperForParatext folder):\n\n  .\\{script.name}")
        return True

    # ---- start ---------------------------------------------------------------------------------------
    fill({})
    if config:
        open_settings(config)
    elif len(projects) == 1:
        set_project(projects[0][3])
    name_changed()
    root.mainloop()
