"""Suggestions for one book (or some chapters): where the punctuation differs from what the models expect.

For every word the current mark after it (none / comma / sentence end / question; other marks and
quote-only trails are left alone) is compared with
  1. the project's rules (config "rules"), which win at their junctions;
  2. the sentence model (bare words): a sentence end or ? where there is none or a comma, a different end
     mark, or none where there is a sentence end;
  3. the comma model, run on the text with the certain sentence-model changes made: add a comma, or
     remove an existing one.
Each suggestion is "certain" or "review" (see calibrate.py). -> work/suggestions_<BOOK>.csv
"""
import csv
import json

import numpy as np

from . import model as M
from .config import parse_chapters
from .text import Marks, chapter_items, comma_input
from .usfm import Project, chapter_spans

FIELDS = ["book", "chapter", "verse", "idx", "word", "current", "suggested", "prob", "level", "source", "reason", "context"]


def _sentence_probs(cal, logits, vend):
    z = np.array(cal["coef"]) @ np.append(logits, vend) + np.array(cal["intercept"])
    p = np.exp(z - z.max())
    return p / p.sum()


def _comma_prob(cal, logit, vend):
    z = cal["coef"][0] * logit + cal["coef"][1] * vend + cal["intercept"]
    return float(1 / (1 + np.exp(-z)))


def _rules(cfg, marks, items):
    """-> {index: (target class, reason)} plus the set of indexes where model commas are not suggested."""
    out, no_comma = {}, set()
    bare = [it["bare"] for it in items]
    for rule in cfg["rules"]:
        words = {marks.bare(w) for w in rule.get("words", [])}
        for i, it in enumerate(items):
            nxt = bare[i + 1] if i + 1 < len(items) and items[i + 1]["key"][2] == it["key"][2] else None
            cur = it["label4"]
            if rule["type"] == "comma_after" and bare[i] in words and cur == 0 and nxt is not None \
                    and nxt not in {marks.bare(w) for w in rule.get("unless_next", [])}:
                out[i] = (1, rule.get("reason", f"comma after {bare[i]}"))
            elif rule["type"] == "no_comma_before" and nxt in words \
                    and bare[i] not in {marks.bare(w) for w in rule.get("unless_after", [])}:
                no_comma.add(i)
                if cur == 1:
                    out[i] = (0, rule.get("reason", f"no comma before {nxt}"))
    return out, no_comma


def run(cfg, book, chapters=None, out_path=None, log=print):
    marks = Marks(cfg)
    cal = json.loads(cfg.calibration_file.read_text(encoding="utf-8"))
    proj = Project(cfg["project"])
    text, _ = proj.read(book)
    chs = parse_chapters(chapters)
    spans = {c: s for c, s in chapter_spans(text).items() if chs is None or c in chs}
    items_by = {c: chapter_items(text, s, marks, book, c) for c, s in spans.items()}
    items_by = {c: v for c, v in items_by.items() if v}
    tok1, m1 = M.load(cfg.model_dir("sentence"), cfg["trust_remote_code"])
    tok2, m2 = M.load(cfg.model_dir("comma"), cfg["trust_remote_code"])
    streams = [([it["bare"] for it in v], [it["label4"] for it in v], [it["key"] for it in v]) for v in items_by.values()]
    lg1 = M.predict("sentence", tok1, m1, streams, marks.end)
    rows = []
    stage1 = {}          # key -> class (certain sentence-model changes), fed to the comma model
    sug = {}             # key -> (class, prob, level, source, reason)
    for ch, items in items_by.items():
        rule, no_comma = _rules(cfg, marks, items)
        for i, it in enumerate(items):
            k, cur = it["key"], it["label4"]
            if i in rule:
                c, why = rule[i]
                sug[k] = (c, 1.0, "certain", "rule", why)
                continue
            if cur < 0:
                continue
            p = _sentence_probs(cal["sentence"], lg1[k], it["vend"])
            c = int(p.argmax())
            if c == 1 or c == cur or (c == 0 and cur != 2):
                continue
            t = cal["sentence"]["thr"].get(f"{c}_{it['vend']}", {"certain": 1.01, "review": 1.01})
            if p[c] >= t["review"]:
                level = "certain" if p[c] >= t["certain"] else "review"
                why = f"sentence model: {marks.name(c) if c else 'no mark'} ({p[c]:.0%})"
                sug[k] = (c, float(p[c]), level, "model", why)
                if level == "certain":
                    stage1[k] = c
        # comma model on the text with the certain stage-1 changes made
        def trail_now(it):
            c = stage1.get(it["key"])
            return it["trail"] if c is None else marks.insert[c]
        words = [comma_input(it, marks, trail_now(it)) for it in items]
        lg2 = M.predict("comma", tok2, m2, [(words, [0] * len(items), [it["key"] for it in items])], marks.end)
        cc = cal["comma"]
        for i, it in enumerate(items):
            k = it["key"]
            if k in sug or k not in lg2:
                continue
            cur = stage1.get(k, it["label4"])
            q = _comma_prob(cc, lg2[k], it["vend"])
            if cur == 0 and q >= cc["review"] and i not in no_comma:
                sug[k] = (1, q, "certain" if q >= cc["certain"] else "review", "model", f"comma model: pause likely ({q:.0%})")
            elif cur == 1 and q < cc["remove_review"]:
                sug[k] = (0, 1 - q, "certain" if q < cc["remove_certain"] else "review", "model",
                          f"comma model: comma unlikely here ({q:.0%})")
        for i, it in enumerate(items):
            k = it["key"]
            if k not in sug:
                continue
            c, p, level, src, why = sug[k]
            ws = [x["word"] for x in items if x["key"][2] == k[2]]
            j = k[3]
            rows.append(dict(book=book, chapter=ch, verse=k[2], idx=j, word=it["bare"],
                             current=marks.name(it["label4"]) if it["label4"] >= 0 else "other",
                             suggested=marks.name(c), prob=round(p, 3), level=level, source=src, reason=why,
                             context=" ".join(ws[max(0, j - 6):j + 1]) + " ‖ " + " ".join(ws[j + 1:j + 6])))
    out_path = out_path or cfg.suggestions_file(book)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    log(f"{book}: {len(rows)} suggestions in {len(items_by)} chapters "
        + str(dict(Counter((r["level"], r["current"], r["suggested"]) for r in rows).most_common())))
    log(f"-> {out_path}")
    return rows
