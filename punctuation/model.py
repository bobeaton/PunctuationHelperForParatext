"""Token-classification models (fine-tuned encoder): one label per word.

  sentence: none / comma / sentence end / question, from the bare words (all punctuation removed).
            Overlapping 64-word windows (the model cannot rely on sentence boundaries it will not see);
            each word is predicted from the window where it sits most centrally.
  comma:    comma / nothing after each word, from the text with its sentence punctuation but no commas.
            Windows are whole sentences packed up to 60 words.
"""
import random

import numpy as np
import torch

TASKS = {
    "sentence": {"num_labels": 4, "weights": [1.0, 2.0, 1.5, 2.0]},
    "comma": {"num_labels": 2, "weights": [1.0, 2.0]},   # comma is ~6% of junctions: mild class weight
}
WIN, STRIDE, MAX_WORDS = 64, 32, 60


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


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


def encode(tok, batch, max_len=320):
    enc = tok([b[0] for b in batch], is_split_into_words=True, truncation=True, max_length=max_len,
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


def train(task, base_model, streams, ends, epochs=2, lr=3e-5, bs=16, seed=0, max_steps=None, log=print):
    """streams: [(words, labels, keys, repeat)] -> (tokenizer, model)."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup
    random.seed(seed)
    torch.manual_seed(seed)
    dev = device()
    spec = TASKS[task]
    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForTokenClassification.from_pretrained(base_model, num_labels=spec["num_labels"]).to(dev)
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
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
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
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            lg = model(**enc).logits.float().cpu().numpy()
        for r, p, wid in first:
            key, c = batch[r][2][wid], batch[r][3][wid]
            if key not in best or c > best[key][0]:
                best[key] = (c, lg[r, p])
    if task == "comma":
        return {k: float(v[1][1] - v[1][0]) for k, v in best.items()}
    return {k: np.asarray(v[1]) for k, v in best.items()}


def load(path):
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForTokenClassification.from_pretrained(path).to(device())
    return tok, model
