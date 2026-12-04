"""Project settings: one JSON file per Paratext project (see examples/config.example.json)."""
import copy
import json
from pathlib import Path

DEFAULTS = {
    # Paratext project folder, e.g. "C:/My Paratext 9 Projects/ABC"
    "project": None,
    # books (and chapters) whose punctuation the models learn from:
    #   {"GEN": "all", "EXO": "1-20", "XXA": {"chapters": "36-43,117-134", "repeat": 3}}
    # "repeat" counts a book's chapters several times (e.g. text closest to what will be checked)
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
    "comma": {
        "review_min_prob": 0.30,       # suggest adding a comma from this comma-model probability
        "remove_review_below": 0.10,   # suggest removing an existing comma below this probability
        "remove_certain_below": 0.02,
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


def book_entries(spec):
    """'training' / 'evaluate' setting -> [(book, chapters or None, repeat)]."""
    out = []
    for book, v in (spec or {}).items():
        if isinstance(v, dict):
            out.append((book.upper(), parse_chapters(v.get("chapters", "all")), int(v.get("repeat", 1))))
        else:
            out.append((book.upper(), parse_chapters(v), 1))
    return out
