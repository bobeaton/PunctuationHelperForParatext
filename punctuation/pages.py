"""Build the Punctuation Helper pages: one offline HTML page per chapter (+ index.html, app.js, app.css),
by default into <project>/shared/PunctuationHelper/<BOOK>/ so that Send/Receive carries them.

Two kinds of page:
  - with --orig <older copy of the book file> (e.g. the backup made by `apply`): the changes between that
    copy and the current text are shown as automatic changes (click to undo), suggestions as purple marks;
  - without: the current text is the base, every suggestion is purple (a "second look").
Each page embeds the chapter exactly as it is now; the page refuses to save if the chapter has changed
since (rebuild the page then).
"""
import csv
import json
import re
import shutil
from pathlib import Path

from .config import parse_chapters
from .text import Marks, chapter_items
from .usfm import Project, chapter_spans

HERE = Path(__file__).parent / "helper"
HEADING = r"s\d?|ms\d?|mt\d?|mte\d?|mr|r|d|sp|cl|sr"
PARA = r"p|m|pi\d?|q\d?|qc|qr|qm\d?|li\d?|pc|pm|pmo|pmc|pmr|mi|nb|b|po|pr|cls|ph\d?|lh|lf|lim\d?"
PIECE = re.compile(
    r"(?P<note>\\(f|fe|ef|x|ex|fig)\s.*?\\\2\*)"
    + r"|\\[a-z]+\d*-[se]\b\s*(\|(?P<spk>[^\\]*))?\\\*"
    + r"|\\v\s+(?P<v>\S+)\s?"
    + r"|\\c\s+\d+[^\n]*"
    + r"|\\(?P<head>" + HEADING + r")(?=[\s\\]|$)(?P<htext>[^\n]*)"
    + r"|\\(?P<para>" + PARA + r")(?=[\s\\]|$)"
    + r"|\\\+?[a-z][a-z0-9-]*\*?|\|[^\\\n]*(?=\\)", re.S)


def display_pieces(text):
    """Raw USFM between two words -> display pieces: {t} text, {v} verse number, {p} new paragraph,
    {h} heading, {spk} speaker. Notes and other markers are not shown."""
    out, pos = [], 0
    for m in PIECE.finditer(text):
        if m.start() > pos:
            out.append({"t": text[pos:m.start()]})
        if m.group("spk") is not None:
            out.append({"spk": m.group("spk").strip()})
        elif m.group("v") is not None:
            out.append({"v": m.group("v")})
        elif m.group("head") is not None:
            out.append({"h": m.group("htext").strip()})
        elif m.group("para") is not None:
            out.append({"p": 1})
        pos = m.end()
    if pos < len(text):
        out.append({"t": text[pos:]})
    res = []
    for p in out:
        if "t" in p:
            p["t"] = re.sub(r"\s+", " ", p["t"])
            if not p["t"]:
                continue
        res.append(p)
    return res


def load_suggestions(path, book, marks):
    sug = {}
    if not path or not Path(path).exists():
        return sug
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        if r["book"] != book:
            continue
        name = r["suggested"]
        m = "" if name == "none" else marks.insert[2] if name == "sentence" else name
        sug[(int(r["chapter"]), r["verse"], int(r["idx"]))] = (m, float(r["prob"]), r.get("reason", ""), r["word"])
    return sug


def run(cfg, book, chapters=None, suggestions=None, orig=None, out=None, log=print):
    marks = Marks(cfg)
    proj = Project(cfg["project"])
    cur, _ = proj.read(book)
    org = Path(orig).read_bytes().decode("utf-8-sig") if orig else None
    spans = chapter_spans(cur)
    spans0 = chapter_spans(org) if org else None
    chs = parse_chapters(chapters)
    chapters = [c for c in spans if chs is None or c in chs]
    sug = load_suggestions(suggestions or cfg.suggestions_file(book), book, marks)
    out = Path(out) if out else proj.folder / "shared" / "PunctuationHelper" / book
    out.mkdir(parents=True, exist_ok=True)
    for f in ("app.js", "app.css"):
        shutil.copy2(HERE / f, out / f)
    template = (HERE / "page.html").read_text(encoding="utf-8")
    existing = {int(f.stem) for f in out.glob("*.html") if f.stem.isdigit()} | set(chapters)
    menu = [marks.insert[1], marks.insert[2], marks.insert[3]] + [c for c in "!;:" if c in marks.all + marks.other]
    for ch in chapters:
        s, e = spans[ch]
        raw = cur[s:e]
        items = chapter_items(cur, (s, e), marks, book, ch)
        if org is not None:
            if ch not in spans0:
                raise SystemExit(f"{book} {ch} is not in {orig}")
            s0, e0 = spans0[ch]
            items0 = chapter_items(org, (s0, e0), marks, book, ch)
            if [(i["key"], i["word"]) for i in items] != [(i["key"], i["word"]) for i in items0]:
                raise SystemExit(f"{book} {ch}: the words differ between {orig} and the current text")
        juncs, pieces, pos = [], [], 0
        for n, it in enumerate(items):
            ws, a, z = it["cs"] - s, it["ce"] - s, it["te"] - s
            u = raw[a:z]
            o = org[items0[n]["ce"]:items0[n]["te"]] if org is not None else u
            jd = {"a": a, "z": z, "u": u, "o": o, "v": it["key"][2]}
            k = (ch, it["key"][2], it["key"][3])
            if k in sug and o == u:
                m, p, why, word = sug[k]
                if word != marks.bare(raw[ws:a]):
                    raise SystemExit(f"{book} {ch}:{k[1]} word {k[2]}: suggestion is for {word!r}, text has {raw[ws:a]!r} "
                                     "-- run suggest again")
                if m != "".join(c for c in u if c in marks.all):
                    jd.update(s=m, p=round(p, 2))
                    if why:
                        jd["r"] = why
            juncs.append(jd)
            pieces += display_pieces(raw[pos:ws])
            pieces.append({"w": raw[ws:a], "j": n})
            pos = z
        pieces += display_pieces(raw[pos:])
        back = raw
        for jd in reversed(juncs):
            back = back[:jd["a"]] + jd["o"] + back[jd["z"]:]
        assert org is None or back == org[spans0[ch][0]:spans0[ch][1]], \
            f"{book} {ch}: the original differs from the current text in more than punctuation after words"
        heads = [p["h"] for p in pieces if "h" in p]
        data = {"book": book, "chapter": ch, "title": heads[0] if heads else "", "sfm": proj.path(book).name,
                "project": proj.name, "contact": cfg.get("contact", ""), "marks": marks.all + marks.other,
                "punct": marks.punct, "menuMarks": menu, "review": org is None,
                "raw": raw, "junctions": juncs, "pieces": pieces,
                "prev": ch - 1 if ch - 1 in existing else None, "next": ch + 1 if ch + 1 in existing else None}
        js = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
        page = template.replace("{{BOOK}}", book).replace("{{CH}}", str(ch)).replace("{{PROJECT}}", proj.name)
        (out / f"{ch}.html").write_text(page.replace("{{DATA}}", js), encoding="utf-8")
    rows = []
    for ch in sorted(existing):
        html = (out / f"{ch}.html").read_text(encoding="utf-8")
        d = json.loads(re.search(r"const DATA = (.*);</script>", html).group(1).replace("<\\/", "</"))
        rows.append(f'<tr data-ch="{ch}"><td><a href="{ch}.html">Chapter {ch}</a></td><td>{d["title"]}</td>'
                    f'<td class="num">{sum(j["o"] != j["u"] for j in d["junctions"])}</td>'
                    f'<td class="num">{sum("s" in j for j in d["junctions"])}</td><td class="status"></td></tr>')
    idx = (HERE / "index.html").read_text(encoding="utf-8")
    idx = idx.replace("{{ROWS}}", "\n".join(rows)).replace("{{BOOK}}", book).replace("{{PROJECT}}", proj.name)
    (out / "index.html").write_text(idx, encoding="utf-8")
    log(f"{len(chapters)} pages -> {out}")
