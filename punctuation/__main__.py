"""python -m punctuation <command> --config <project>.json ...

  setup      a window for writing the settings file (and train-<name>.ps1) instead of editing JSON
  books      list the project's books with how much punctuation each has (to choose training books)
  train      --task sentence|comma --mode cv|final       fine-tune a model (cv = measure accuracy first)
  calibrate  probabilities and thresholds from the cv runs
  suggest    --book MAT [--chapters 1-5]                 suggestions -> work/suggestions_<BOOK>.csv
  apply      --book MAT [--levels certain] [--dry-run]   write suggestions into the book (Paratext closed)
  pages      --book MAT [--chapters ..] [--orig <file>]  helper pages -> <project>/shared/PunctuationHelper/<BOOK>
  export     [--settings-only]   the trained models as ONNX (for the Paratext plugin) -> work/onnx
  install    copy work/onnx to <project>/local/PunctuationHelper, where the plugin looks for the models
  package    [--plugin <folder or zip>]   plugin + models + Install.cmd -> work/PunctuationHelper-<project>.zip
"""
import argparse
import sys
from collections import Counter


def books(cfg):
    from .text import Marks, chapter_items
    from .usfm import Project, chapter_spans
    marks = Marks(cfg)
    proj = Project(cfg["project"])
    print(f"{proj.folder}  (files {proj.pre}*{proj.post})")
    print(f"{'book':5} {'chapters':>8} {'words':>8} {'commas':>7} {'sentence':>9} {'?':>5}   per 100 words: , / end")
    for book, path in proj.books().items():
        text, _ = proj.read(book)
        c, nw, nch = Counter(), 0, 0
        for ch, span in chapter_spans(text).items():
            items = chapter_items(text, span, marks, book, ch)
            nch += 1
            nw += len(items)
            c.update(it["label4"] for it in items)
        if nw:
            print(f"{book:5} {nch:8} {nw:8} {c[1]:7} {c[2]:9} {c[3]:5}   {100 * c[1] / nw:5.1f} / {100 * (c[2] + c[3]) / nw:4.1f}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m punctuation", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["setup", "books", "train", "calibrate", "suggest", "apply", "pages", "export", "install", "package"])
    ap.add_argument("--config", help="the project's settings (JSON); for setup, a settings file to open")
    ap.add_argument("--task", choices=["sentence", "comma"])
    ap.add_argument("--mode", choices=["cv", "final"])
    ap.add_argument("--folds", help="cv: only these folds, e.g. 0,1")
    ap.add_argument("--max-steps", type=int, help="stop training after this many steps (quick test)")
    ap.add_argument("--book")
    ap.add_argument("--chapters")
    ap.add_argument("--suggestions", help="suggestions CSV (default work/suggestions_<BOOK>.csv)")
    ap.add_argument("--levels", default="certain", help="apply: comma list of levels to write (certain,review)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--orig", help="pages: older copy of the book file; differences are shown as automatic changes")
    ap.add_argument("--out", help="pages: output folder")
    ap.add_argument("--base-model", help="override the config's base_model (e.g. to compare models)")
    ap.add_argument("--work-dir", help="override the config's work_dir")
    ap.add_argument("--plugin", help="package: the plugin folder or zip (default: the local build, else the latest release)")
    ap.add_argument("--settings-only", action="store_true",
                    help="export: only rewrite onnx/punctuation.json (marks, rules, calibration), not the models")
    ap.add_argument("--trust-remote-code", action="store_true", help="allow the base model's own code (IndicBERT v3)")
    a = ap.parse_args(argv)
    if a.command == "setup":
        from . import setup_ui
        return setup_ui.run(a.config)
    if not a.config:
        ap.error(f"{a.command} needs --config")
    from .config import load_config
    cfg = load_config(a.config)
    if a.base_model:
        cfg["base_model"] = a.base_model
    if a.trust_remote_code:
        cfg["trust_remote_code"] = True
    if a.work_dir:
        cfg["work_dir"] = str(__import__("pathlib").Path(a.work_dir).resolve())
    need_book = a.command in ("suggest", "apply", "pages")
    if need_book and not a.book:
        ap.error(f"{a.command} needs --book")
    book = a.book.upper() if a.book else None
    if a.command == "books":
        books(cfg)
    elif a.command == "train":
        if not (a.task and a.mode):
            ap.error("train needs --task and --mode")
        from . import train
        train.run(cfg, a.task, a.mode, [int(f) for f in a.folds.split(",")] if a.folds else None, a.max_steps)
    elif a.command == "calibrate":
        from . import calibrate
        calibrate.run(cfg)
    elif a.command == "suggest":
        from . import suggest
        suggest.run(cfg, book, a.chapters, a.suggestions and __import__("pathlib").Path(a.suggestions))
    elif a.command == "apply":
        from . import apply
        apply.run(cfg, book, a.suggestions, tuple(a.levels.split(",")), a.dry_run)
    elif a.command == "pages":
        from . import pages
        pages.run(cfg, book, a.chapters, a.suggestions, a.orig, a.out)
    elif a.command == "export":
        from . import export
        export.run(cfg, settings_only=a.settings_only)
    elif a.command == "install":
        from . import export
        export.install(cfg)
    elif a.command == "package":
        from . import package
        package.run(cfg, a.plugin)


if __name__ == "__main__":
    sys.exit(main())
