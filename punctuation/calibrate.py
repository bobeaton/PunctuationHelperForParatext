"""Turn the cross-validation predictions into probabilities and thresholds -> work/calibration.json.

Sentence model: a small logistic regression on its 4 logits + "is this the last word of the verse"
gives a probability per class. For adding a sentence end or question mark, per position (inside a verse /
verse end), the threshold for "certain" is the lowest probability at which the model's choices of that
class, taken from the strongest down, were still right at least precision.certain of the time; "review"
likewise at precision.review.

Removing a mark can't be measured that way: cross-validation takes the text's marks as correct, so a
removal there is always a mistake (and "no mark" is right ~98% of the time anyway, which says nothing about
removals). Instead a removal threshold is the one at which removals would contradict at most
removal.certain (or removal.review) of the existing marks of that kind in the held-out text. A weak model
contradicts many correct marks, so its removals come out "never certain" (threshold 1.01 / 0).

Comma model: logistic regression on its logit + verse end -> P(comma). "certain" at precision.certain;
adding a comma is suggested for review from comma.review_min_prob; removing one as above, below a
threshold that is at most comma.review_min_prob.
"""
import csv
import os
import sys
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from .config import calibration_settings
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


def _remove_above(p_flagged, n_marks, rate):
    """Sentence-mark removal: the lowest threshold t such that removing where P(no mark) >= t would
    contradict at most rate * n_marks of the existing (correct) marks. p_flagged: P(no mark) of the marks the
    model would remove (it predicts "no mark" there). 1.01 = never."""
    if n_marks == 0:
        return 1.01
    k = int(rate * n_marks)
    v = np.sort(np.asarray(p_flagged))[::-1]
    return 0.0 if len(v) <= k else min(float(v[k]) + 1e-6, 1.01)


def _remove_below(p_marks, rate):
    """Comma removal: the highest threshold t such that removing where P(comma) < t would flag at most
    rate of the existing (correct) commas. 0 = never."""
    if len(p_marks) == 0:
        return 0.0
    v = np.sort(np.asarray(p_marks))
    k = int(rate * len(v))
    return float(v[k]) if k < len(v) else 1.0


def _band(p, ok, lo, hi):
    """-> (suggestions with lo <= p < hi, how many of them are right)"""
    m = (p >= lo) & (p < hi)
    return int(m.sum()), int(ok[m].sum())


def _shout(text):
    """Bold yellow in a terminal (plain when the output goes to a file)."""
    if not sys.stdout.isatty():
        return text
    os.system("")                       # turns on colours in the Windows console
    return f"\033[1;93m{text}\033[0m"


def _suggest_review_min(p, ok, tc, rmin, want_r, pc, rr_free, rr):
    """Print a value of comma.review_min_prob to try: the lowest at which the comma suggestions between it
    and the certain threshold (the review level) are still right at least precision.review of the time."""
    lo = p < tc
    order = np.argsort(-p[lo])
    pb, okb = p[lo][order], ok[lo][order]
    prec = np.cumsum(okb) / np.arange(1, len(pb) + 1)
    good = np.where(prec >= want_r)[0]
    sugg = round(float(pb[good.max()]), 2) if len(good) else round(tc, 2)
    sugg = min(max(sugg, 0.01), round(tc, 2))
    if abs(sugg - rmin) < 0.02:
        return
    print()
    print(_shout(f'  >>> SUGGESTION: in the settings file, change "review_min_prob" in "comma" from {rmin:.2f} '
                 f'to {sugg:.2f}, then run calibrate again. <<<'))
    print("      (In 'python -m punctuation setup' it's 'Comma review from' on the Advanced tab.)")
    if sugg >= tc - 0.005:
        nb, rb = _band(p, ok, rmin, tc) if rmin < tc else (0, 0)
        print(f"      Below the certain level (p {tc:.2f}) fewer than {want_r:.0%} (precision.review) of added commas "
              f"would be right" + (f": now {nb} suggestions there, only {rb} right" if nb else "") +
              ". So suggest adding commas only at the certain level.")
    else:
        nb, rb = _band(p, ok, sugg, tc)
        print(f"      Then commas from {sugg:.2f} to {tc:.2f} are suggested for review: {nb} suggestions, {rb} right "
              f"({rb / max(nb, 1):.0%}; precision.review asks for {want_r:.0%}).")
    new_rr = min(rr_free, sugg)
    if abs(new_rr - rr) >= 0.005:
        print(f"      Suggestions to remove a comma (review) would then be from p<{new_rr:.2f} instead of p<{rr:.2f}, "
              f"contradicting {int((pc < new_rr).sum())} instead of {int((pc < rr).sum())} of {len(pc)} existing "
              "commas (it is never above review_min_prob).")
    print()


def _rows(path):
    return [r for r in csv.DictReader(open(path, encoding="utf-8-sig")) if int(r["label"]) >= 0]


def run(cfg):
    old = [k for k in ("remove_review_below", "remove_certain_below") if k in cfg["comma"]]
    if old:
        print(f"Note: the settings' comma.{' / comma.'.join(old)} are no longer used: removal thresholds now come "
              "from cross-validation (see 'removal' in the README)", flush=True)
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
    rem_c, rem_r = cfg["removal"]["certain"], cfg["removal"]["review"]
    for pos in (0, 1):
        # "0_pos" is used only to remove an existing sentence end (see suggest.py)
        marks = (V == pos) & (Y == 2)
        flagged = P[marks & (pred == 0), 0]
        tc, tr = _remove_above(flagged, int(marks.sum()), rem_c), _remove_above(flagged, int(marks.sum()), rem_r)
        thr[f"0_{pos}"] = {"certain": tc, "review": tr}
        n_c, n_r = int((flagged >= tc).sum()), int((flagged >= tr).sum())
        print(f"  remove {NAMES[2]} {'verse end' if pos else 'inside':9} certain p>={tc:.2f} (contradicts {n_c} of "
              f"{int(marks.sum())} existing), review p>={tr:.2f} (contradicts {n_r})")
    for c in (2, 3):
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
    if rmin < tc - 0.005:
        nb, rb = _band(p, Y == 1, rmin, tc)
        print(f"          of which {rmin:.2f} to {tc:.2f} (the review level): {nb} suggested, {rb} right "
              f"({rb / max(nb, 1):.0%})")
    elif tc < rmin - 0.005:
        print(f"  Note: commas are already certain from p>={tc:.2f}, below comma.review_min_prob ({rmin:.2f}), so "
              f"there is no review level for adding commas, and the {_band(p, Y == 1, tc, rmin)[0]} places from "
              f"{tc:.2f} to {rmin:.2f} aren't suggested.")
    pc = p[Y == 1]
    rr_free = _remove_below(pc, rem_r)
    rc, rr = (min(_remove_below(pc, rem_c), rmin), min(rr_free, rmin))
    for name, t in (("certain", rc), ("review", rr)):
        print(f"  remove , {name:7} p<{t:.2f}: contradicts {int((pc < t).sum())} of {len(pc)} existing commas")
    _suggest_review_min(p, Y == 1, tc, rmin, want_r, pc, rr_free, rr)
    lr = LogisticRegression(max_iter=3000).fit(X, Y)
    out["comma"] = {"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "certain": tc,
                    "review": rmin, "remove_review": rr, "remove_certain": rc}
    cfg.calibration_file.write_text(json.dumps(out, indent=1), encoding="utf-8")
    (cfg.work / "calibration_settings.json").write_text(json.dumps(calibration_settings(cfg), indent=1), encoding="utf-8")
    print(f"-> {cfg.calibration_file}")
