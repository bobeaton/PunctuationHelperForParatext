"""Write suggestions (by default only the "certain" ones) into the book's SFM file.

Only the punctuation after a word changes: the mark is replaced, anything else in the trail (quotes,
markers) is kept after the new mark. Before writing, the whole book is re-read to check that every word
is unchanged and that the only labels that changed are the intended ones. The file keeps its BOM and line
endings, and a copy goes to work/backups/ first. Refuses while Paratext is running.
"""
import csv
import shutil
import time
from collections import defaultdict

from .text import NAMES, Marks, chapter_items
from .usfm import Project, chapter_spans, paratext_running


def _class_of(name, marks):
    return {"none": 0, ",": 1, "?": 3}.get(name, 2 if name in (marks.insert[2], "sentence") else None)


def run(cfg, book, suggestions=None, levels=("certain",), dry_run=False, log=print, check_running=True):
    marks = Marks(cfg)
    proj = Project(cfg["project"])
    path = proj.path(book)
    text, bom = proj.read(book)
    src = suggestions or cfg.suggestions_file(book)
    todo = [r for r in csv.DictReader(open(src, encoding="utf-8-sig")) if r["level"] in levels and r["book"] == book]
    by_ch = defaultdict(dict)
    for r in todo:
        by_ch[int(r["chapter"])][(r["verse"], int(r["idx"]))] = r
    spans = chapter_spans(text)
    before = {c: chapter_items(text, s, marks, book, c) for c, s in spans.items()}
    edits, want = [], {}
    for ch, rs in by_ch.items():
        if ch not in before:
            raise SystemExit(f"{book} {ch} not found")
        for it in before[ch]:
            r = rs.get((it["key"][2], it["key"][3]))
            if r is None:
                continue
            if marks.bare(it["word"]) != r["word"]:
                raise SystemExit(f"{book} {ch}:{r['verse']} word {r['idx']} is now {it['word']!r}, not {r['word']!r}: "
                                 "the text changed since the suggestions were made -- run suggest again")
            c = _class_of(r["suggested"], marks)
            old = text[it["ce"]:it["te"]]
            kept = "".join(x for x in old if x not in marks.all).lstrip()   # as keptOf() in helper/app.js
            edits.append((it["ce"], it["te"], marks.insert[c] + kept))
            want[it["key"]] = c
    new = text
    for a, z, rep in sorted(edits, key=lambda e: -e[0]):
        new = new[:a] + rep + new[z:]
    # verify: same chapters, verses and words; only the intended labels changed
    spans2 = chapter_spans(new)
    assert spans2.keys() == spans.keys()
    for ch, s in spans2.items():
        after = chapter_items(new, s, marks, book, ch)
        assert [(x["key"], x["word"]) for x in after] == [(x["key"], x["word"]) for x in before[ch]], f"words changed in {ch}"
        for b, a in zip(before[ch], after):
            exp = want.get(b["key"], b["label4"])
            ok = a["label4"] == exp or (exp == 0 and a["label4"] == -100)   # a mark removed, a quote stays
            assert ok, (b["key"], b["label4"], a["label4"], exp)
    log(f"{book}: {len(edits)} changes " + str({NAMES[c]: list(want.values()).count(c) for c in set(want.values())}))
    if dry_run or not edits:
        return len(edits)
    if check_running and paratext_running():
        raise SystemExit("Paratext is running -- close it first (nothing written)")
    bdir = cfg.work / "backups"
    bdir.mkdir(parents=True, exist_ok=True)
    bak = bdir / f"{path.stem}.{time.strftime('%Y%m%d-%H%M%S')}{path.suffix}"
    shutil.copy2(path, bak)
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + new.encode("utf-8"))
    log(f"wrote {len(edits)} changes to {path} (backup {bak})")
    return len(edits)
