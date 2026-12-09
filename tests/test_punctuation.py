"""Tests on a small made-up Paratext project (tests/fixture/TST). No model is needed.

    python -m pytest tests
"""
import csv
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from punctuation.apply import run as apply_run
from punctuation.config import book_entries, load_config, parse_chapters
from punctuation.pages import display_pieces, run as pages_run
from punctuation.text import Marks, chapter_items
from punctuation.usfm import Project, chapter_spans

FIX = Path(__file__).parent / "fixture" / "TST"


@pytest.fixture
def cfg(tmp_path):
    proj = tmp_path / "TST"
    shutil.copytree(FIX, proj)
    c = {"project": str(proj), "training": {"MAT": "all"}, "work_dir": "work",
         "marks": {"sentence": "।.!", "question": "?", "comma": ",", "other": ";:"},
         "insert": {"sentence": ".", "question": "?", "comma": ","}}
    p = tmp_path / "tst.json"
    p.write_text(json.dumps(c), encoding="utf-8")
    return load_config(p)


def words(cfg, book, ch):
    text, _ = Project(cfg["project"]).read(book)
    return text, chapter_items(text, chapter_spans(text)[ch], Marks(cfg), book, ch)


def test_config_ranges():
    assert parse_chapters("all") is None
    assert parse_chapters("1-3,7") == {1, 2, 3, 7}
    assert book_entries({"gen": "1-2", "XXA": {"chapters": "5", "repeat": 3}}) == [("GEN", {1, 2}, 1, True), ("XXA", {5}, 3, True)]


def test_books_found_by_settings_naming(cfg):
    assert set(Project(cfg["project"]).books()) == {"MAT", "MRK"}


def test_words_skip_notes_headings_markers(cfg):
    text, items = words(cfg, "MAT", 1)
    ws = [it["word"] for it in items]
    assert "heading" not in ws and "note" not in ws and "Somewhere" not in ws and "Narrator" not in ws
    assert "lemma" not in " ".join(ws) and "water" not in ws
    assert ws[:4] == ["The", "traveller", "walked", "along"]
    by = {it["word"]: it for it in items}
    assert by["road"]["label4"] == 1 and by["hot"]["label4"] == 2 and by["tree"]["label4"] == 0
    assert by["hear"]["label4"] == 3
    assert by["wide"]["label4"] == 1                 # "wide ," -- punctuation after a space belongs to the word
    assert by["deep"]["label4"] == 2                 # danda counts as a sentence end in this config
    assert by["river"]["label4"] == 0                # \w river|lemma="..."\w*: attributes are not text
    assert by["here"]["label4"] == -100              # closing quote only: not learned
    assert by["me"]["label4"] == 0 and by["now"]["label4"] == 2   # the footnote between them is not text
    # verse labels and last-word flags
    assert {it["key"][2] for it in items} == {"1", "2", "3", "4", "5"}
    assert [it["word"] for it in items if it["vend"]] == ["tree", "on", "hear", "deep", "slept"]


def test_apply_changes_only_marks(cfg, tmp_path):
    text, items = words(cfg, "MAT", 1)
    sug = cfg.suggestions_file("MAT")
    sug.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for w, mark in (("tree", "sentence"), ("road", "none"), ("me", ","), ("deep", "?"), ("wide", "none")):
        it = next(i for i in items if i["word"] == w)
        rows.append(dict(book="MAT", chapter=1, verse=it["key"][2], idx=it["key"][3], word=w, current="", suggested=mark,
                         prob=0.9, level="certain", source="test", reason="", context=""))
    with open(sug, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    path = Project(cfg["project"]).path("MAT")
    before = path.read_bytes()
    assert apply_run(cfg, "MAT", check_running=False, log=lambda *a: None) == 5
    after = path.read_bytes()
    assert after.count(b"\r\n") == before.count(b"\r\n") and not after.startswith(b"\xef\xbb\xbf")
    t = after.decode("utf-8")
    assert "along the road and the sun" in t
    assert "under a tree.\r\n" in t
    assert r"Friends, listen to me,\f + \fr 1:3 \ft A note, with commas. \f* now." in t
    assert "was wide and deep?" in t
    assert list((cfg.work / "backups").iterdir())


def test_apply_refuses_when_text_changed(cfg):
    sug = cfg.suggestions_file("MAT")
    sug.parent.mkdir(parents=True, exist_ok=True)
    sug.write_text("book,chapter,verse,idx,word,current,suggested,prob,level,source,reason,context\n"
                   "MAT,1,1,0,Something,none,\",\",0.9,certain,x,,\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        apply_run(cfg, "MAT", check_running=False, log=lambda *a: None)


def test_display_pieces():
    p = display_pieces("\r\n\\p\r\n\\v 4 \\qt1-s |Narrator\\* ")
    assert {"p": 1} in p and {"v": "4"} in p and {"spk": "Narrator"} in p
    assert display_pieces("\\f + \\ft hidden\\f* x") == [{"t": " x"}]


def test_pages_and_app_js(cfg, tmp_path):
    out = tmp_path / "pages"
    pages_run(cfg, "MAT", out=out, log=lambda *a: None)
    assert (out / "1.html").exists() and (out / "2.html").exists() and (out / "index.html").exists()
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    text, _ = Project(cfg["project"]).read("MAT")
    sfm = tmp_path / "book.sfm"
    sfm.write_text(text, encoding="utf-8", newline="")
    r = subprocess.run([node, str(Path(__file__).parent / "helper_test.js"), str(out), str(sfm)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "0 failures" in r.stdout, r.stdout


def test_csharp_words_fixture(cfg):
    """tests/fixture/csharp_words.json: the words of the test project as Python finds them, for the C# check
    (csharp/CoreCheck --words). Rewritten (and this test fails once) when it is out of date."""
    from punctuation.export import _item
    marks = Marks(cfg)
    chapters = []
    for book in ("MAT", "MRK"):
        text, _ = Project(cfg["project"]).read(book)
        for ch, (s, e) in chapter_spans(text).items():
            items = chapter_items(text, (s, e), marks, book, ch)
            chapters.append(dict(name=f"{book} {ch}", raw=text[s:e], items=[_item(it, s) for it in items]))
    data = dict(settings={k: cfg[k] for k in ("marks", "insert", "word_punctuation", "ignore_chars")}, chapters=chapters)
    new = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    path = Path(__file__).parent / "fixture" / "csharp_words.json"
    old = path.read_text(encoding="utf-8") if path.exists() else None
    if old != new:
        path.write_text(new, encoding="utf-8", newline="\n")
    assert old == new, "csharp_words.json was out of date and has been rewritten: run the tests again"


def test_book_selection_syntax():
    from punctuation.config import book_entries
    e = book_entries("GEN EXO 1-20 RUT MAT-REV XXA 1-3,7 x3")
    assert e[0] == ("GEN", None, 1, True)
    assert e[1] == ("EXO", set(range(1, 21)), 1, True)
    nt = [b for b, _, _, named in e if not named]
    assert nt[0] == "MAT" and nt[-1] == "REV" and len(nt) == 27
    assert e[-1] == ("XXA", {1, 2, 3, 7}, 3, True)
    # the older dict form still works
    assert book_entries({"MRK": "1-2", "XXC": {"chapters": "5", "repeat": 2}}) == \
        [("MRK", {1, 2}, 1, True), ("XXC", {5}, 2, True)]


def test_evaluate_outside_training_warns(cfg):
    from punctuation.config import book_entries
    from punctuation.train import collect, evaluate_warning
    data = collect(cfg, book_entries("MAT"))
    assert evaluate_warning(data, collect(cfg, book_entries("MAT 1"))) is None
    w = evaluate_warning(data, collect(cfg, book_entries("MAT 1 MRK")))
    assert w and "MRK" in w and "MAT" not in w.split("(")[1].split(")")[0]


def test_package_zip(cfg, tmp_path):
    import zipfile
    from punctuation.package import MODEL_FILES, run as package_run
    for f in MODEL_FILES:
        (cfg.work / "onnx" / f).parent.mkdir(parents=True, exist_ok=True)
        (cfg.work / "onnx" / f).write_text("x", encoding="utf-8")
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "PunctuationHelperForParatext.ptxplg").write_bytes(b"dll")
    package_run(cfg, plugin, log=lambda s: None)
    names = set(zipfile.ZipFile(cfg.work / "PunctuationHelper-TST.zip").namelist())
    top = "PunctuationHelper-TST/"
    assert {top + n for n in ("Install.cmd", "install.ps1", "Read me.txt", "plugin/PunctuationHelperForParatext.ptxplg")} <= names
    assert {top + "models/" + f for f in MODEL_FILES} <= names
    cmd = (cfg.work / "PunctuationHelper-TST" / "Install.cmd").read_bytes()
    assert b'-Project "TST"' in cmd and b"\r\n" in cmd


def test_setup_book_string():
    from punctuation.setup_ui import entries_text, selection_from_text, settings_json, text_from_selection
    from punctuation.config import BOOK_ORDER
    canon = set(BOOK_ORDER[:66]) | {"XXA"}
    # the selection in Paratext's book dialog -> the settings' syntax; runs of 3+ books become ranges
    sel = ["GEN", "EXO", "RUT"] + BOOK_ORDER[39:66]
    assert text_from_selection(sel, have=canon) == "GEN EXO RUT MAT-REV"
    # chapters and repeats typed into the text are kept when books are clicked again
    sel2, suffix = selection_from_text("GEN EXO 1-20 RUT MAT-REV XXA 1-3,7 x3", canon)
    assert suffix == {"EXO": "1-20", "XXA": "1-3,7 x3"} and len(sel2) == 31
    assert text_from_selection(sel2, suffix, canon) == "GEN EXO 1-20 RUT MAT-REV XXA 1-3,7 x3"
    sel2.remove("ROM")
    assert text_from_selection(sel2, suffix, canon) == "GEN EXO 1-20 RUT MAT-ACT 1CO-REV XXA 1-3,7 x3"
    # a range skips books the project doesn't have, so a gap there doesn't split it
    assert text_from_selection(["MAT", "MRK", "JHN"], have={"MAT", "MRK", "JHN"}) == "MAT-JHN"
    assert text_from_selection(["MAT", "MRK", "JHN"], have=None) == "MAT MRK JHN"
    # the older dict form -> string
    assert entries_text({"MAT": "all", "MRK": "all", "LUK": "all", "XXC": {"chapters": "36-43,117-134", "repeat": 3}}) \
        == "MAT-LUK XXC 36-43,117-134 x3"
    with pytest.raises(ValueError):
        selection_from_text("MAT Q7")
    # invisible characters are written as \u escapes, and the file reads back the same
    cfg = {"ignore_chars": "‍", "rules": [{"type": "comma_after", "words": ["a‍b"]}]}
    s = settings_json(cfg)
    assert "\u200d" in s and json.loads(s) == cfg


def test_setup_training_script():
    from punctuation.setup_ui import training_script
    s = training_script("abc", {"work_dir": "work-ABC"})
    assert "Invoke-Step train --config abc.json --task sentence --mode cv" in s
    assert s.index("calibrate") < s.index("--task sentence --mode final")


def test_setup_pipeline_status(tmp_path):
    import os
    import shutil
    import time
    from punctuation.config import (DEFAULTS, _merge, calibration_settings, final_fingerprint, plugin_settings,
                                    training_fingerprint)
    from punctuation.setup_ui import MODEL_FILES, TASKS, move_old_results, pipeline_status
    work, proj = tmp_path / "work", tmp_path / "ABC"
    cfg = _merge(DEFAULTS, {"project": str(proj), "training": "MAT-LUK", "work_dir": str(work)})

    def states(c=cfg, opened=None):
        st = pipeline_status(c, opened)
        return {k: v["state"] for k, v in st.items()}, st

    s, st = states()
    assert s == {"train": "needed", "calibrate": "blocked", "install": "blocked", "package": "blocked"}
    assert len(st["train"]["steps"]) == 5 and not st["train"]["fresh"]
    # cross-validation done (recorded), no final models yet
    work.mkdir()
    for t in TASKS:
        (work / f"cv_{t}.csv").write_text("x")
    (work / "cv_settings.json").write_text(json.dumps({"settings": training_fingerprint(cfg), "done": ["sentence"]}))
    assert "didn't finish" in pipeline_status(cfg)["train"]["why"]
    (work / "cv_settings.json").write_text(json.dumps({"settings": training_fingerprint(cfg), "done": list(TASKS)}))
    s, st = states()
    assert st["train"]["steps"] == [["train", "--task", t, "--mode", "final"] for t in TASKS]
    assert s["calibrate"] == "needed"
    # everything done
    for t in TASKS:
        (work / "models" / t).mkdir(parents=True)
        (work / "models" / t / "config.json").write_text("{}")
        (work / "models" / t / "train_settings.json").write_text(json.dumps(final_fingerprint(cfg)))
    (work / "calibration.json").write_text("{}")
    (work / "calibration_settings.json").write_text(json.dumps(calibration_settings(cfg)))
    s, st = states()
    assert s["install"] == "needed" and st["install"]["steps"] == [["export"], ["install"]]
    later = time.time() + 10
    for f in MODEL_FILES:
        (work / "onnx" / f).parent.mkdir(parents=True, exist_ok=True)
        (work / "onnx" / f).write_text("m")
        os.utime(work / "onnx" / f, (later, later))
    (work / "onnx" / "punctuation.json").write_text(json.dumps(plugin_settings(cfg)))
    os.utime(work / "onnx" / "punctuation.json", (later, later))
    assert states()[0] == {"train": "ok", "calibrate": "ok", "install": "needed", "package": "needed"}
    for f in MODEL_FILES:
        (proj / "local" / "PunctuationHelper" / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(work / "onnx" / f, proj / "local" / "PunctuationHelper" / f)
    z = work / "PunctuationHelper-ABC.zip"
    z.write_text("z")
    os.utime(z, (later + 3600, later + 3600))
    assert set(states()[0].values()) == {"ok"}
    # a calibrate setting changed: calibrate, then install and package again
    s, st = states(_merge(cfg, {"precision": {"certain": 0.9}}))
    assert s == {"train": "ok", "calibrate": "needed", "install": "blocked", "package": "blocked"}
    assert "precision" in st["calibrate"]["why"]
    # a rule changed: only punctuation.json is exported again
    s, st = states(_merge(cfg, {"rules": [{"type": "comma_after", "words": ["x"]}]}))
    assert s["install"] == "needed" and st["install"]["steps"] == [["export", "--settings-only"], ["install"]]
    # the training books changed: train afresh (the old cv results are moved away first)
    s, st = states(_merge(cfg, {"training": "MAT-JHN"}))
    assert s["train"] == "needed" and st["train"]["fresh"] and len(st["train"]["steps"]) == 5
    assert "training books" in st["train"]["why"] and s["install"] == "blocked"
    # a work folder from before the steps recorded their settings: compared with the file as opened
    (work / "cv_settings.json").unlink()
    for t in TASKS:
        (work / "models" / t / "train_settings.json").unlink()
    (work / "calibration_settings.json").unlink()
    assert set(states(opened={"project": str(proj), "training": "MAT MRK LUK"})[0].values()) == {"ok"}
    assert states(opened={"project": str(proj), "training": "MAT"})[0]["train"] == "needed"
    moved = move_old_results(work)
    assert (moved / "cv_comma.csv").exists() and not (work / "cv_comma.csv").exists()
    assert (work / "models" / "comma" / "config.json").exists()
