"""Training data from the project's books, cross-validation and final training of both models.

  cv:    for each fold, train on the training chapters minus the fold's evaluation chapters and predict
         those -> work/cv_<task>.csv (resumable: folds already in the file are skipped)
  final: train on all training chapters -> work/models/<task>
"""
import csv
import gc
import json

import torch

from . import model as M
from .config import book_entries, final_fingerprint, fingerprint_file, training_fingerprint
from .text import Marks, chapter_items, comma_input
from .usfm import Project, chapter_spans


def collect(cfg, entries):
    """[(book, chapters, repeat, named)] -> {(book, ch): (items, repeat)}"""
    proj = Project(cfg["project"])
    marks = Marks(cfg)
    out = {}
    have = proj.books()
    for book, chs, rep, named in entries:
        if not named and book not in have:
            continue        # a book in a range such as MAT-REV that the project doesn't have
        text, _ = proj.read(book)
        for ch, span in chapter_spans(text).items():
            if chs is None or ch in chs:
                items = chapter_items(text, span, marks, book, ch)
                if items:
                    out[(book, ch)] = (items, rep)
    return out


def stream(task, items, marks):
    if task == "sentence":
        return [it["bare"] for it in items], [it["label4"] for it in items], [it["key"] for it in items]
    return [comma_input(it, marks) for it in items], [it["labelc"] for it in items], [it["key"] for it in items]


def evaluate_warning(data, ev):
    """a warning if some 'evaluate' chapters aren't training chapters, else None"""
    outside = sorted(c for c in ev if c not in data)
    if not outside:
        return None
    books = sorted({b for b, _ in outside})
    return (f"WARNING: {len(outside)} of the {len(ev)} 'evaluate' chapters ({' '.join(books)}) are not in 'training'.\n"
            "  The final models will never learn from them, and when no evaluate chapter is in 'training' all five\n"
            "  cross-validation runs train on the same text. Usually 'evaluate' should be some of the training\n"
            "  chapters (those most like what will be checked), or left out.")


def run(cfg, task, mode, folds=None, max_steps=None):
    marks = Marks(cfg)
    tp = cfg["training_params"]
    data = collect(cfg, book_entries(cfg["training"]))
    if not data:
        raise SystemExit("No training text: check 'training' in the config")
    nwords = sum(len(it) for it, _ in data.values())
    print(f"{task}: {len(data)} training chapters, {nwords} words, base model {cfg['base_model']}", flush=True)
    kw = dict(epochs=tp["epochs"], lr=tp["lr"], bs=tp["batch_size"], max_steps=max_steps,
              log=lambda s: print(s, flush=True), trust_remote_code=cfg["trust_remote_code"])
    if mode == "final":
        streams = [(*stream(task, it, marks), rep) for it, rep in data.values()]
        tok, model = M.train(task, cfg["base_model"], streams, marks.end, **kw)
        out = cfg.model_dir(task)
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out)
        tok.save_pretrained(out)
        (out / "train_settings.json").write_text(json.dumps(final_fingerprint(cfg), ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
        print(f"saved {out}")
        return
    ev = collect(cfg, book_entries(cfg["evaluate"])) if cfg["evaluate"] else data
    if not ev:
        raise SystemExit("No chapters to evaluate: check 'evaluate' in the config")
    warning = evaluate_warning(data, ev)
    if warning:
        print(warning, flush=True)
    # record the settings these cv results come from, and which tasks' cv runs finished (the setup window
    # uses this to tell whether retraining or only calibrate is needed)
    fp = fingerprint_file(cfg)
    fp.parent.mkdir(parents=True, exist_ok=True)
    now = training_fingerprint(cfg)
    rec = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else {}
    done = [t for t in rec.get("done", []) if t != task] if rec.get("settings") == now else []
    fp.write_text(json.dumps({"settings": now, "done": done}, ensure_ascii=False, indent=1), encoding="utf-8")
    chapters = sorted(ev)
    nf = tp["folds"]
    fold_of = {c: i % nf for i, c in enumerate(chapters)}
    path = cfg.cv_file(task)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig"))) if path.exists() else []
    done = {(r["book"], int(r["chapter"])) for r in rows}
    for fo in (folds if folds is not None else range(nf)):
        test = [c for c in chapters if fold_of[c] == fo]
        if test and all(c in done for c in test):
            print(f"fold {fo} already done")
            continue
        print(f"fold {fo}: {len(test)} test chapters", flush=True)
        streams = [(*stream(task, it, marks), rep) for c, (it, rep) in data.items() if c not in set(test)]
        tok, model = M.train(task, cfg["base_model"], streams, marks.end, **kw)
        test_streams = [stream(task, ev[c][0], marks) for c in test]
        pred = M.predict(task, tok, model, test_streams, marks.end)
        for c in test:
            for it in ev[c][0]:
                k = it["key"]
                if k not in pred:
                    continue
                r = dict(book=k[0], chapter=k[1], verse=k[2], idx=k[3], vend=it["vend"],
                         label=it["label4"] if task == "sentence" else it["labelc"])
                if task == "sentence":
                    r.update({f"l{j}": round(float(pred[k][j]), 4) for j in range(4)})
                else:
                    r["logit"] = round(pred[k], 4)
                rows.append(r)
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        # free this fold's model before the next one; model code can hold reference cycles that only the
        # garbage collector releases (without this IndicBERT v3 ran out of GPU memory in fold 2)
        del model, tok, pred
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            log_mem = torch.cuda.memory_allocated() / 2**20
            print(f"  GPU memory still allocated after fold {fo}: {log_mem:.0f} MB", flush=True)
    fp.write_text(json.dumps({"settings": now, "done": sorted(set(done) | ({task} if folds is None else set()))}, ensure_ascii=False, indent=1),
                  encoding="utf-8")
    print(f"-> {path}")
