"""Metrics and bootstrap confidence intervals."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score, cohen_kappa_score


def compute(y, prob):
    """y: (n,) integer labels; prob: (n, K) class probabilities.
    AUROC / AUPRC: positive class for binary tasks, macro one-vs-rest over the classes present otherwise."""
    y = np.asarray(y); prob = np.asarray(prob, dtype=np.float64)
    K = prob.shape[1]
    pred = prob.argmax(1)
    present = [int(c) for c in np.unique(y)]
    per_class = [None] * K
    if K == 2:
        auc = float(roc_auc_score(y, prob[:, 1])); ap = float(average_precision_score(y, prob[:, 1]))
    else:
        aps = []
        for c in present:
            yb = (y == c).astype(int)
            if 0 < yb.sum() < len(yb):
                per_class[c] = float(roc_auc_score(yb, prob[:, c])); aps.append(average_precision_score(yb, prob[:, c]))
        auc = float(np.mean([v for v in per_class if v is not None])); ap = float(np.mean(aps))
    out = dict(auroc=auc, auprc=ap, accuracy=float(accuracy_score(y, pred)),
               f1_macro=float(f1_score(y, pred, average="macro", zero_division=0)),
               kappa_quadratic=float(cohen_kappa_score(y, pred, weights="quadratic")), n=int(len(y)))
    if K == 2:
        tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        out.update(sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1))
    else:
        out["per_class_auroc"] = per_class
    return out


def _auroc(y, prob):
    if prob.shape[1] == 2:
        return roc_auc_score(y, prob[:, 1])
    v = []
    for c in np.unique(y):
        yb = y == c
        if 0 < yb.sum() < len(yb):
            v.append(roc_auc_score(yb, prob[:, c]))
    return float(np.mean(v))


def bootstrap(y, probs, reference=None, n_boot=1000, seed=0):
    """Paired bootstrap over test images. probs: {model: (n, K)}.
    Returns {model: {"auroc_ci95": [lo, hi], "diff_vs_reference": {...}}}; the same resamples are used for every model."""
    y = np.asarray(y); rng = np.random.default_rng(seed); n = len(y)
    names = list(probs); vals = {m: [] for m in names}
    done = 0
    while done < n_boot:
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        for m in names:
            vals[m].append(_auroc(y[idx], probs[m][idx]))
        done += 1
    out = {}
    for m in names:
        v = np.asarray(vals[m]); out[m] = {"auroc_ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
        if reference in probs and m != reference:
            d = np.asarray(vals[reference]) - v     # reference minus this model
            out[m]["diff_vs_reference"] = {"reference": reference, "mean": float(d.mean()),
                                           "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                           "p_two_sided": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))}
    return out
