"""Export the trained models for use outside Python (the Paratext plugin runs them with ONNX Runtime).

  work/onnx/<task>/model.onnx        the model, weights stored as 16-bit floats (half the size; ONNX Runtime
                                     turns them back into 32-bit when loading, so it computes as before)
  work/onnx/<task>/vocab.txt         WordPiece vocabulary, one token per line (line number = token id)
  work/onnx/<task>/model.json        what the C# code needs to prepare the input the way training did
  work/onnx/punctuation.json         the project's marks, rules and calibration (copy the whole onnx folder to
                                     the translator's computer for the Paratext plugin)
  work/onnx/test_case.json           some chapters with Python's words, model outputs and suggestions, to check
                                     that the C# code gives the same results (csharp/CoreCheck)

The vocabulary is cut down to the tokens that can occur in the project's text: tokens made only of
characters the project uses (with the whole Unicode block of each non-ASCII one, e.g. all of Devanagari),
ASCII digits and punctuation. A token with any other character can never match inside such text, so this
changes nothing for it, and it removes most of a multilingual model's size (IndicBERTv2: 250,000 tokens ->
~43,000 for a Devanagari project). A word with a character outside that set becomes [UNK].

Only WordPiece (BERT-style) tokenizers such as IndicBERTv2's are supported.
"""
import json

import numpy as np
import torch

from . import model as M
from .config import book_entries, plugin_settings
from .text import Marks, chapter_items, comma_input
from .usfm import Project, chapter_spans


class _Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def project_chars(cfg, marks):
    """Characters the models can see in this project's text (all books), widened as described above."""
    proj = Project(cfg["project"])
    seen = set()
    for book in proj.books():
        text, _ = proj.read(book)
        for ch, span in chapter_spans(text).items():
            for it in chapter_items(text, span, marks, book, ch):
                seen.update(comma_input(it, marks))
                seen.update(it["bare"])
    out = set(seen) | set("0123456789!\"#$%&'()*+,-./:;<=>?@[]_{}|~‌‍")
    for c in seen:
        if ord(c) >= 0x80:
            b = ord(c) & ~0x7F
            out.update(chr(i) for i in range(b, b + 0x80))
    return out


def _tokenizer_info(tok, path):
    t = json.loads((path / "tokenizer.json").read_text(encoding="utf-8"))
    m = t["model"]
    if m["type"] != "WordPiece":
        raise SystemExit(f"{path}: only WordPiece tokenizers can be exported (this one is {m['type']})")
    if t.get("normalizer") not in (None, {}) or (t.get("pre_tokenizer") or {}).get("type") != "Whitespace":
        raise SystemExit(f"{path}: tokenizer normalizer / pre-tokenizer not supported: "
                         f"{t.get('normalizer')} / {t.get('pre_tokenizer')}")
    vocab = sorted(m["vocab"].items(), key=lambda kv: kv[1])
    assert [i for _, i in vocab] == list(range(len(vocab)))
    return [w for w, _ in vocab], dict(
        unk=tok.unk_token_id, cls=tok.cls_token_id, sep=tok.sep_token_id, pad=tok.pad_token_id,
        continuing_subword_prefix=m["continuing_subword_prefix"],
        max_input_chars_per_word=m["max_input_chars_per_word"])


def _prune(model, vocab, tinfo, chars):
    special = {tinfo[k] for k in ("unk", "cls", "sep", "pad")}
    keep = [i for i, t in enumerate(vocab)
            if i in special or set(t[2:] if t.startswith("##") else t) <= chars]
    emb = model.get_input_embeddings()
    new = torch.nn.Embedding(len(keep), emb.weight.shape[1], padding_idx=keep.index(tinfo["pad"]))
    new.weight.data = emb.weight.data[keep].clone()
    model.set_input_embeddings(new)
    remap = {old: n for n, old in enumerate(keep)}
    ids = {k: remap[tinfo[k]] for k in ("unk", "cls", "sep", "pad")}
    return [vocab[i] for i in keep], {**tinfo, **ids}


def _fp16_storage(src, out):
    """Store the large weights as float16, each followed by a Cast back to float32. Results differ from
    float32 by ~0.001 in the logits (no decision changed on 3,274 test words). 8-bit quantization was
    tried too: 195 MB instead of 226 MB and ~30% faster, but it changed 0.4-0.7% of the decisions."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    m = onnx.load(str(src))
    g = m.graph
    inits, casts = [], []
    for t in list(g.initializer):
        if t.data_type == TensorProto.FLOAT and int(np.prod(t.dims)) >= 1024:
            h = numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16), t.name + "_fp16")
            inits.append(h)
            casts.append(helper.make_node("Cast", [h.name], [t.name], to=TensorProto.FLOAT, name=t.name + "_cast"))
            g.initializer.remove(t)
    g.initializer.extend(inits)
    nodes = casts + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.save(m, str(out))


def export_model(cfg, task, marks, chars, log=print):
    src = cfg.model_dir(task)
    out = cfg.work / "onnx" / task
    out.mkdir(parents=True, exist_ok=True)
    tok, model = M.load(src, cfg["trust_remote_code"])
    model = model.to("cpu").eval()
    vocab, tinfo = _tokenizer_info(tok, src)
    n0 = len(vocab)
    vocab, tinfo = _prune(model, vocab, tinfo, chars)
    log(f"{task}: vocabulary {n0} -> {len(vocab)} tokens")
    (out / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    info = dict(task=task, num_labels=M.TASKS[task]["num_labels"], max_len=320, tokenizer=tinfo,
                window=dict(words=M.WIN, stride=M.STRIDE, max_words=M.MAX_WORDS), ends="".join(sorted(marks.end)))
    (out / "model.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    ids = torch.tensor([[tinfo["cls"], 5, 6, 7, tinfo["sep"]]])
    fp32 = out / "model.fp32.onnx"
    torch.onnx.export(_Logits(model), (ids, torch.ones_like(ids)), str(fp32),
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                    "logits": {0: "batch", 1: "seq"}},
                      opset_version=17, dynamo=False)
    onnx_path = out / "model.onnx"
    _fp16_storage(fp32, onnx_path)
    fp32.unlink()
    log(f"{task}: -> {onnx_path} ({onnx_path.stat().st_size / 2**20:.0f} MB)")


def settings(cfg, marks=None):
    """punctuation.json: everything else the plugin needs (marks, rules, calibration)."""
    return plugin_settings(cfg)


def _item(it, off):
    return dict(verse=it["key"][2], idx=it["key"][3], word=it["word"], bare=it["bare"], lead=it["lead"],
                trail=it["trail"], label4=it["label4"], labelc=it["labelc"], vend=it["vend"],
                ts=it["ts"] - off, cs=it["cs"] - off, ce=it["ce"] - off, te=it["te"] - off)


def run(cfg, chapters=(("XXC", 44), ("XXC", 45), ("MAT", 5)), log=print, settings_only=False):
    """settings_only: just rewrite onnx/punctuation.json (after calibrate, or a change of rules or marks)"""
    import csv
    import tempfile
    from pathlib import Path
    from . import suggest
    marks = Marks(cfg)
    proj = Project(cfg["project"])
    out = cfg.work / "onnx"
    out.mkdir(parents=True, exist_ok=True)
    (out / "punctuation.json").write_text(json.dumps(settings(cfg, marks), ensure_ascii=False, indent=1), encoding="utf-8")
    if settings_only:
        log(f"-> {out / 'punctuation.json'}")
        return
    # test chapters (the C# check compares its results with Python's on them): the ones given that the
    # project has, else the first two chapters of the first training book it has
    have = proj.books()
    chapters = [(b, c) for b, c in chapters if b in have]
    if not chapters:
        first = next(b for b, _, _, _ in book_entries(cfg["training"]) if b in have)
        chapters = [(first, c) for c in sorted(chapter_spans(proj.read(first)[0]))[:2]]
    streams = []
    for book, ch in chapters:
        text, _ = proj.read(book)
        span = chapter_spans(text).get(ch)
        if span:
            items = chapter_items(text, span, marks, book, ch)
            streams.append((book, ch, text[span[0]:span[1]], items, span[0]))
    case = dict(ends="".join(sorted(marks.end)), chapters=[])
    for book, ch, raw, items, off in streams:
        case["chapters"].append(dict(name=f"{book} {ch}", book=book, chapter=ch, raw=raw,
                                     items=[_item(it, off) for it in items],
                                     sentence_words=[it["bare"] for it in items],
                                     comma_words=[comma_input(it, marks) for it in items]))
    chars = project_chars(cfg, marks)
    for task in ("sentence", "comma"):
        # Python's results (full vocabulary, PyTorch) for the test chapters, then the export
        tok, model = M.load(cfg.model_dir(task), cfg["trust_remote_code"])
        model = model.to("cpu").eval()
        for c, (book, ch, raw, items, off) in zip(case["chapters"], streams):
            words = c[f"{task}_words"]
            keys = [it["key"] for it in items]
            pred = M.predict(task, tok, model, [(words, [0] * len(words), keys)], marks.end)
            c[f"{task}_logits"] = [np.round(np.asarray(pred[k], dtype=float), 5).tolist() if k in pred else None
                                   for k in keys]
        del model, tok
        export_model(cfg, task, marks, chars, log)
    # Python's suggestions for the test chapters
    with tempfile.TemporaryDirectory() as tmp:
        for c in case["chapters"]:
            f = Path(tmp) / "s.csv"
            suggest.run(cfg, c["book"], str(c["chapter"]), f, log=lambda *a: None)
            c["suggestions"] = [dict(verse=r["verse"], idx=int(r["idx"]), word=r["word"], current=r["current"],
                                     suggested=r["suggested"], prob=float(r["prob"]), level=r["level"],
                                     source=r["source"], reason=r["reason"])
                                for r in csv.DictReader(open(f, encoding="utf-8-sig"))]
    path = out / "test_case.json"
    path.write_text(json.dumps(case, ensure_ascii=False), encoding="utf-8")
    log(f"-> {out / 'punctuation.json'}")
    log(f"-> {path} ({sum(len(c['sentence_words']) for c in case['chapters'])} words, "
        f"{sum(len(c['suggestions']) for c in case['chapters'])} suggestions)")


def install(cfg, log=print):
    """copy the exported models (work/onnx) to <project>/local/PunctuationHelper, where the plugin looks for them.
    Paratext doesn't send/receive the project's "local" folder, so each computer needs its own copy."""
    import shutil
    src = cfg.work / "onnx"
    need = ["punctuation.json", "sentence/model.onnx", "comma/model.onnx"]
    missing = [f for f in need if not (src / f).exists()]
    if missing:
        raise SystemExit(f"{src} has no {', '.join(missing)}: run 'python -m punctuation export' first")
    dst = cfg.project_dir / "local" / "PunctuationHelper"
    files = ["punctuation.json"] + [f"{task}/{name}" for task in ("sentence", "comma")
                                    for name in ("model.onnx", "vocab.txt", "model.json")]
    for f in files:
        (dst / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / f, dst / f)
    log(f"-> {dst} ({sum((dst / f).stat().st_size for f in files) / 2**20:.0f} MB; restart the Punctuation Helper "
        f"window in Paratext if it was open)")
