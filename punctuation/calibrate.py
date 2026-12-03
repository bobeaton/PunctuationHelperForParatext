"""Turn the cross-validation predictions into probabilities and thresholds -> work/calibration.json.

Sentence model: a small logistic regression on its 4 logits + "is this the last word of the verse"
gives a probability per class. For each class (comma excluded: the comma model decides commas) and
position (inside a verse / verse end), the threshold for "certain" is the lowest probability at which
the model's choices of that class, taken from the strongest down, were still right at least
precision.certain of the time; "review" likewise at precision.review.

Comma model: logistic regression on its logit + verse end -> P(comma). "certain" at precision.certain;
adding a comma is suggested for review from comma.review_min_prob, removing one below
comma.remove_review_below / comma.remove_certain_below.
"""
import csv
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from .text import NAMES


def _cv_probs(X, y, groups, multi):
    folds = {g: i % 5 for i, g in enumerate(sorted(set(groups)))}
    fo = np.array([folds[g] for g in groups])
    P = np.zeros((len(y), 4)) if multi else np.zeros(len(y))
    for f in range(5):
        m = fo == f
        if not m.any() or len(set(y[~m])) < 2:
            continue
        lr = LogisticRegression(max_iter=3000).fit(X[~m], y[~m])
        p = lr.predict_proba(X[m])
        if multi:
            P[np.ix_(m, lr.classes_)] = p
        else:
            P[m] = p[:, 1]
    return P


def _threshold(p, ok, want):
    """lowest p (taking the strongest first) where cumulative precision >= want; 1.01 = never."""
    if len(p) == 0:
        return 1.01, 0, 0
    order = np.argsort(-p)
    prec = np.cumsum(ok[order]) / np.arange(1, len(p) + 1)
    good = np.where(prec >= want)[0]
    if not len(good):
        return 1.01, 0, 0
    k = good.max()
    return float(p[order][k]), int(k + 1), int(ok[order][:k + 1].sum())


def _rows(path):
    return [r for r in csv.DictReader(open(path, encoding="utf-8-sig")) if int(r["label"]) >= 0]


def run(cfg):
    want_c, want_r = cfg["precision"]["certain"], cfg["precision"]["review"]
    out = {"sentence": {}, "comma": {}}
    # ---- sentence model
    rows = _rows(cfg.cv_file("sentence"))
    L = np.array([[float(r[f"l{j}"]) for j in range(4)] for r in rows])
    V = np.array([int(r["vend"]) for r in rows])
    Y = np.array([int(r["label"]) for r in rows])
    G = [(r["book"], r["chapter"]) for r in rows]
    X = np.column_stack([L, V])
    P = _cv_probs(X, Y, G, multi=True)
    pred = P.argmax(1)
    print(f"sentence model, {len(Y)} words held out:")
    for c in (1, 2, 3):
        tp = ((pred == c) & (Y == c)).sum()
        print(f"  {NAMES[c]:8} precision {tp / max((pred == c).sum(), 1):.2f} recall {tp / max((Y == c).sum(), 1):.2f}"
              f"  (n={int((Y == c).sum())})")
    thr = {}
    for c in (0, 2, 3):
        for pos in (0, 1):
            m = (V == pos) & (pred == c)
            ok = Y[m] == c
            tc, n, right = _threshold(P[m, c], ok, want_c)
            tr, _, _ = _threshold(P[m, c], ok, want_r)
            thr[f"{c}_{pos}"] = {"certain": tc, "review": tr}
            need = int(((V == pos) & (Y == c)).sum())
            print(f"  {NAMES[c]:8} {'verse end' if pos else 'inside':9} certain p>={tc:.2f} ({right} of {need} found), review p>={tr:.2f}")
    lr = LogisticRegression(max_iter=3000).fit(X, Y)
    coef = np.zeros((4, X.shape[1]))
    icpt = np.full(4, -30.0)
    coef[lr.classes_] = lr.coef_
    icpt[lr.classes_] = lr.intercept_
    out["sentence"] = {"coef": coef.tolist(), "intercept": icpt.tolist(), "thr": thr}
    # ---- comma model
    rows = _rows(cfg.cv_file("comma"))
    X = np.column_stack([[float(r["logit"]) for r in rows], [int(r["vend"]) for r in rows]])
    Y = np.array([int(r["label"]) for r in rows])
    G = [(r["book"], r["chapter"]) for r in rows]
    p = _cv_probs(X, Y, G, multi=False)
    tc, n, right = _threshold(p, Y == 1, want_c)
    print(f"comma model, {len(Y)} words held out, {int(Y.sum())} commas:")
    print(f"  certain p>={tc:.2f}: {n} commas suggested, {right} right = {right / max(Y.sum(), 1):.0%} of all commas found")
    rmin = cfg["comma"]["review_min_prob"]
    m = p >= rmin
    print(f"  review  p>={rmin:.2f}: {int(m.sum())} suggested, precision {(Y[m] == 1).mean() if m.any() else 0:.2f}")
    for t in (cfg["comma"]["remove_certain_below"], cfg["comma"]["remove_review_below"]):
        print(f"  removing commas with p<{t:.2f} would flag {((p < t) & (Y == 1)).sum() / max(Y.sum(), 1):.1%} of correct commas")
    lr = LogisticRegression(max_iter=3000).fit(X, Y)
    out["comma"] = {"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "certain": tc,
                    "review": rmin, "remove_review": cfg["comma"]["remove_review_below"],
                    "remove_certain": cfg["comma"]["remove_certain_below"]}
    cfg.calibration_file.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"-> {cfg.calibration_file}")
