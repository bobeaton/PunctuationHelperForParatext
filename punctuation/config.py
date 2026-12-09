"""Project settings: one JSON file per Paratext project (see examples/config.example.json)."""
import copy
import json
from pathlib import Path

DEFAULTS = {
    # Paratext project folder, e.g. "C:/My Paratext 9 Projects/ABC"
    "project": None,
    # books (and chapters) whose punctuation the models learn from, e.g. "GEN EXO 1-20 RUT MAT-REV XXA 1-12 x3"
    # (x3 counts a book's chapters 3 times, e.g. text closest to what will be checked), or the older form
    #   {"GEN": "all", "EXO": "1-20", "XXA": {"chapters": "36-43,117-134", "repeat": 3}}
    "training": {},
    # chapters to measure accuracy on in cross-validation (same format; default: all training chapters)
    "evaluate": None,
    # Hugging Face model to fine-tune (IndicBERTv2 covers 23 Indian languages)
    "base_model": "ai4bharat/IndicBERTv2-MLM-only",
    # some base models (e.g. IndicBERT v3) ship their own model code; it only runs when this is true
    "trust_remote_code": False,
    # punctuation classes the models learn. A word is followed by: nothing / a comma / a sentence end /
    # a question mark. "other" marks (; :) are left alone and not learned.
    "marks": {"sentence": "।॥!.", "question": "?", "comma": ",", "other": ";:"},
    # the mark inserted for each class
    "insert": {"sentence": "।", "question": "?", "comma": ","},
    # characters stripped off the edges of a word to find the word itself (punctuation, quotes, brackets)
    "word_punctuation": ",।?!;:.\"“”‘’()॥–—",
    # characters removed from words before the model sees them (e.g. zero-width joiner)
    "ignore_chars": "\u200d",
    # a suggestion is "certain" when, in cross-validation, suggestions that strong were right this often;
    # "review" (shown as less certain) at this lower precision
    "precision": {"certain": 0.85, "review": 0.5},
    # removing a mark: "certain" / "review" only where, in cross-validation, removals that strong would
    # have contradicted at most this share of the text's existing marks of that kind
    "removal": {"certain": 0.01, "review": 0.05},
    "comma": {
        "review_min_prob": 0.30,       # suggest adding a comma from this comma-model probability
    },
    # project conventions checked by rule (they override the models), e.g.
    #   {"type": "comma_after", "words": ["brothers"], "reason": "comma after a vocative"}
    #   {"type": "no_comma_before", "words": ["that"], "unless_after": ["brothers"], "reason": "..."}
    "rules": [],
    "training_params": {"epochs": 2, "lr": 3e-5, "batch_size": 16, "folds": 5},
    # models, cross-validation files, suggestions, backups (relative to this config file)
    "work_dir": "work",
    # shown in the helper pages when something is wrong ("Please tell ...")
    "contact": "",
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("training", "evaluate"):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class Config(dict):
    """dict of settings + resolved paths."""

    @property
    def project_dir(self):
        return Path(self["project"])

    @property
    def work(self):
        return Path(self["work_dir"])

    def model_dir(self, task):
        return self.work / "models" / task

    def cv_file(self, task):
        return self.work / f"cv_{task}.csv"

    @property
    def calibration_file(self):
        return self.work / "calibration.json"

    def suggestions_file(self, book):
        return self.work / f"suggestions_{book}.csv"


def load_config(path):
    path = Path(path)
    cfg = Config(_merge(DEFAULTS, json.loads(path.read_text(encoding="utf-8-sig"))))
    if not cfg["project"]:
        raise SystemExit(f"{path}: 'project' (the Paratext project folder) is not set")
    w = Path(cfg["work_dir"])
    cfg["work_dir"] = str(w if w.is_absolute() else (path.parent / w).resolve())
    return cfg


def parse_chapters(spec):
    """'all' / '1-20' / '36-43,117-134' / 5 -> None (= all) or a set of chapter numbers."""
    if spec is None or spec == "all":
        return None
    out = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        a, _, z = part.partition("-")
        out.update(range(int(a), int(z or a) + 1))
    return out


# Paratext's book order (for ranges such as "MAT-REV")
BOOK_ORDER = """GEN EXO LEV NUM DEU JOS JDG RUT 1SA 2SA 1KI 2KI 1CH 2CH EZR NEH EST JOB PSA PRO ECC SNG ISA JER LAM EZK DAN
HOS JOL AMO OBA JON MIC NAM HAB ZEP HAG ZEC MAL MAT MRK LUK JHN ACT ROM 1CO 2CO GAL EPH PHP COL 1TH 2TH 1TI 2TI TIT
PHM HEB JAS 1PE 2PE 1JN 2JN 3JN JUD REV TOB JDT ESG WIS SIR BAR LJE S3Y SUS BEL 1MA 2MA 3MA 4MA 1ES 2ES MAN PS2 ODA
PSS JSA JDB TBS SST DNT BLT XXA XXB XXC XXD XXE XXF XXG FRT BAK OTH 3ES EZA 5EZ 6EZ INT CNC GLO TDX NDX DAG PS3
2BA LBA JUB ENO 1MQ 2MQ 3MQ REP 4BA LAO""".split()


def _is_book(tok):
    return len(tok) == 3 and tok.upper() in BOOK_ORDER


def parse_books(text):
    """'GEN EXO 1-20 RUT MAT-REV XXA 1-12 x3' -> [(book, chapter spec, repeat, named)].
    A book may be followed by chapters ('1-20', '1-3,5') and by 'x3' (count its chapters 3 times).
    'MAT-REV' is every book from MAT to REV in Paratext's order; named=False for these, so books the
    project doesn't have are skipped instead of being an error."""
    out = []
    for tok in str(text).replace(";", " ").split():
        up = tok.upper()
        if "-" in up and all(_is_book(b) for b in up.split("-", 1)):
            a, z = (BOOK_ORDER.index(b) for b in up.split("-", 1))
            if z < a:
                raise SystemExit(f"Book range {tok}: {up.split('-')[0]} comes after {up.split('-')[1]}")
            out.extend([b, "all", 1, False] for b in BOOK_ORDER[a:z + 1])
        elif _is_book(up):
            out.append([up, "all", 1, True])
        elif up[:1] == "X" and up[1:].isdigit() and out:
            out[-1][2] = int(up[1:])
        elif out and all(c.isdigit() or c in ",-" for c in up):
            out[-1][1] = up if out[-1][1] == "all" else out[-1][1] + "," + up
        else:
            raise SystemExit(f"Can't read {tok!r} in {text!r}: expected a book code like MAT, a range like "
                             "MAT-REV, chapters like 1-20, or x3")
    return [tuple(e) for e in out]


def book_entries(spec):
    """'training' / 'evaluate' setting -> [(book, chapters or None, repeat, named)].
    The setting is either a string ("GEN EXO 1-20 RUT MAT-REV", see parse_books) or a dict
    {"GEN": "all", "EXO": "1-20", "XXA": {"chapters": "1-12", "repeat": 3}}."""
    if isinstance(spec, str):
        return [(b, parse_chapters(c), r, named) for b, c, r, named in parse_books(spec)]
    out = []
    for book, v in (spec or {}).items():
        if isinstance(v, dict):
            out.append((book.upper(), parse_chapters(v.get("chapters", "all")), int(v.get("repeat", 1)), True))
        else:
            out.append((book.upper(), parse_chapters(v), 1, True))
    return out


# settings that change the cross-validation results (so changing one needs retraining, not just calibrate)
TRAINING_KEYS = ("project", "training", "evaluate", "base_model", "trust_remote_code", "marks", "word_punctuation",
                 "ignore_chars", "training_params")


def training_fingerprint(cfg):
    """The settings that the cv runs depend on, in a form that compares equal however they were written
    (book lists as string or dict, path separators); JSON-ready. cfg: settings merged with DEFAULTS."""
    def books(spec):
        return [[b, sorted(c) if c is not None else None, r] for b, c, r, _ in book_entries(spec)] if spec else None
    fp = {k: cfg.get(k, DEFAULTS.get(k)) for k in TRAINING_KEYS}
    fp["project"] = str(fp["project"] or "").replace("\\", "/").rstrip("/").lower()
    fp["training"], fp["evaluate"] = books(fp["training"]), books(fp["evaluate"])
    return json.loads(json.dumps(fp))


def fingerprint_file(cfg):
    """{"settings": training_fingerprint, "done": [tasks whose cv runs finished]}, written by train --mode cv"""
    return Path(cfg["work_dir"]) / "cv_settings.json"


def final_fingerprint(cfg):
    """what the final models depend on (the training settings without 'evaluate')"""
    fp = training_fingerprint(cfg)
    fp.pop("evaluate")
    return fp


def calibration_settings(cfg):
    """the settings calibrate uses besides the cv results (recorded in work/calibration_settings.json)"""
    return json.loads(json.dumps({"precision": cfg["precision"], "removal": cfg["removal"],
                                  "review_min_prob": cfg["comma"]["review_min_prob"]}))


def plugin_settings(cfg):
    """onnx/punctuation.json: everything the plugin needs besides the models (marks, rules, calibration)."""
    return dict(project=Path(cfg["project"]).name, base_model=cfg["base_model"], marks=cfg["marks"],
                insert=cfg["insert"], word_punctuation=cfg["word_punctuation"], ignore_chars=cfg["ignore_chars"],
                rules=cfg["rules"],
                calibration=json.loads((Path(cfg["work_dir"]) / "calibration.json").read_text(encoding="utf-8")))
