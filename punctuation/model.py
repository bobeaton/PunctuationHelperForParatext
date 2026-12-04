"""Token-classification models (fine-tuned encoder): one label per word.

  sentence: none / comma / sentence end / question, from the bare words (all punctuation removed).
            Overlapping 64-word windows (the model cannot rely on sentence boundaries it will not see);
            each word is predicted from the window where it sits most centrally.
  comma:    comma / nothing after each word, from the text with its sentence punctuation but no commas.
            Windows are whole sentences packed up to 60 words.
"""
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TASKS = {
    "sentence": {"num_labels": 4, "weights": [1.0, 2.0, 1.5, 2.0]},
    "comma": {"num_labels": 2, "weights": [1.0, 2.0]},   # comma is ~6% of junctions: mild class weight
}
WIN, STRIDE, MAX_WORDS = 64, 32, 60


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _autocast(dev):
    """bfloat16 on a GPU; nothing on the CPU (torch.autocast("cuda") fails when no GPU is visible)"""
    import contextlib
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else contextlib.nullcontext()


def overlap_windows(words, labels, keys, train=False):
    n = len(words)
    if n == 0:
        return []
    starts = list(range(0, max(n - WIN, 0) + 1, STRIDE))
    if starts[-1] + WIN < n:
        starts.append(n - WIN)
    out = []
    for s in starts:
        if train:
            s = max(0, min(n - 1, s + random.randint(-STRIDE // 2, STRIDE // 2)))
        idx = list(range(s, min(s + WIN, n)))
        out.append(([words[i] for i in idx], [labels[i] for i in idx], [keys[i] for i in idx],
                    [min(i - s, s + WIN - 1 - i) for i in idx]))
    return out


def sentence_windows(words, labels, keys, ends):
    sents, cur = [], []
    for i, w in enumerate(words):
        cur.append(i)
        if ends & set(w[-2:]) or len(cur) >= MAX_WORDS:
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    out, win = [], []
    for s in sents:
        if win and len(win) + len(s) > MAX_WORDS:
            out.append(win)
            win = []
        win += s
    if win:
        out.append(win)
    return [([words[i] for i in w], [labels[i] for i in w], [keys[i] for i in w], [0] * len(w)) for w in out]


def windows(task, stream, ends, train=False):
    """stream = (words, labels, keys) of one chapter."""
    words, labels, keys = stream
    if task == "sentence":
        return overlap_windows(words, labels, keys, train)
    return sentence_windows(words, labels, keys, ends)


def _space_words(tok):
    """Some tokenizers (e.g. Gemma's in IndicBERT v3) join pre-split words without a space; then each
    word after the first gets a leading space, so the model sees the text as written."""
    if not hasattr(tok, "_ph_space_words"):
        joined = tok("क ख", add_special_tokens=False)["input_ids"]
        split = tok(["क", "ख"], is_split_into_words=True, add_special_tokens=False)["input_ids"]
        tok._ph_space_words = joined != split
    return tok._ph_space_words


def encode(tok, batch, max_len=320):
    tok.padding_side = "right"          # positions must start at 0 for every row (Gemma counts from the left)
    words = [b[0] for b in batch]
    if _space_words(tok):
        words = [[w if i == 0 else " " + w for i, w in enumerate(ws)] for ws in words]
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=max_len,
              padding=True, return_tensors="pt")
    labels = torch.full(enc["input_ids"].shape, -100, dtype=torch.long)
    first = []   # (batch row, token position, word index) of each word's first sub-token
    for r in range(len(batch)):
        seen = set()
        for p, wid in enumerate(enc.word_ids(r)):
            if wid is not None and wid not in seen:
                seen.add(wid)
                labels[r, p] = batch[r][1][wid]
                first.append((r, p, wid))
    enc["labels"] = labels
    return enc, first


class HeadOnEncoder(torch.nn.Module):
    """A token-classification layer on a base model that has none of its own (e.g. IndicBERT v3, a
    bidirectional Gemma 3 whose code only offers the plain model). Saved as head_model.json (which base
    model) + head_model.pt (all weights)."""

    def __init__(self, base_model, num_labels, trust_remote_code):
        super().__init__()
        from transformers import AutoModel
        m = AutoModel.from_pretrained(base_model, trust_remote_code=trust_remote_code, dtype=torch.float32)
        self.backbone = getattr(m, "model", m)      # a ...ForCausalLM wrapper -> its encoder
        self.dropout = torch.nn.Dropout(0.1)
        self.classifier = torch.nn.Linear(self.backbone.config.hidden_size, num_labels)
        self.base_model, self.num_labels = base_model, num_labels

    def forward(self, input_ids=None, attention_mask=None, **_):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return SimpleNamespace(logits=self.classifier(self.dropout(h)))

    def save_pretrained(self, out):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "head_model.json").write_text(json.dumps({"base_model": self.base_model, "num_labels": self.num_labels}))
        torch.save(self.state_dict(), out / "head_model.pt")


def new_model(base_model, num_labels, trust_remote_code=False):
    from transformers import AutoModelForTokenClassification
    try:
        return AutoModelForTokenClassification.from_pretrained(base_model, num_labels=num_labels,
                                                               trust_remote_code=trust_remote_code)
    except ValueError:      # no token-classification version of this model: put our own layer on top
        return HeadOnEncoder(base_model, num_labels, trust_remote_code)


def train(task, base_model, streams, ends, epochs=2, lr=3e-5, bs=16, seed=0, max_steps=None, log=print,
          trust_remote_code=False):
    """streams: [(words, labels, keys, repeat)] -> (tokenizer, model)."""
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    random.seed(seed)
    torch.manual_seed(seed)
    dev = device()
    spec = TASKS[task]
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=trust_remote_code)
    model = new_model(base_model, spec["num_labels"], trust_remote_code).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def epoch_data():
        d = []
        for words, labels, keys, rep in streams:
            for _ in range(rep):
                d += windows(task, (words, labels, keys), ends, train=True)
        random.shuffle(d)
        return d

    n = len(epoch_data())
    steps = epochs * ((n + bs - 1) // bs)
    if max_steps:
        steps = min(steps, max_steps)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(spec["weights"]).to(dev), ignore_index=-100)
    model.train()
    step = 0
    for ep in range(epochs):
        data = epoch_data()
        for i in range(0, len(data), bs):
            enc, _ = encode(tok, data[i:i + bs])
            enc = {k: v.to(dev) for k, v in enc.items()}
            labels = enc.pop("labels")
            with _autocast(dev):
                logits = model(**enc).logits
            loss = lossf(logits.float().view(-1, spec["num_labels"]), labels.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()
            step += 1
            if step % 200 == 0:
                log(f"  epoch {ep + 1} step {step}/{steps} loss {loss.item():.4f}")
            if step >= steps:
                return tok, model
    return tok, model


@torch.no_grad()
def predict(task, tok, model, streams, ends, bs=32):
    """streams: [(words, labels, keys)] -> {key: logits (4) for sentence, logit(comma) - logit(none) for comma}."""
    dev = next(model.parameters()).device.type
    model.eval()
    best = {}
    wins = [w for s in streams for w in windows(task, s, ends)]
    for i in range(0, len(wins), bs):
        batch = wins[i:i + bs]
        enc, first = encode(tok, batch)
        enc.pop("labels")
        enc = {k: v.to(dev) for k, v in enc.items()}
        with _autocast(dev):
            lg = model(**enc).logits.float().cpu().numpy()
        for r, p, wid in first:
            key, c = batch[r][2][wid], batch[r][3][wid]
            if key not in best or c > best[key][0]:
                best[key] = (c, lg[r, p])
    if task == "comma":
        return {k: float(v[1][1] - v[1][0]) for k, v in best.items()}
    return {k: np.asarray(v[1]) for k, v in best.items()}


def load(path, trust_remote_code=False):
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
    head = Path(path) / "head_model.json"
    if head.exists():
        info = json.loads(head.read_text())
        model = HeadOnEncoder(info["base_model"], info["num_labels"], trust_remote_code)
        model.load_state_dict(torch.load(Path(path) / "head_model.pt", map_location="cpu"))
    else:
        model = AutoModelForTokenClassification.from_pretrained(path, trust_remote_code=trust_remote_code)
    return tok, model.to(device())
