"""Linear probing: frozen encoder features -> standardise -> logistic regression (C chosen on validation AUROC).
Features are extracted in full precision (float32) so that they agree across GPU models."""
import os
import numpy as np
import torch
from .data import ImageDataset, eval_transform, is_oom, InputError
from .metrics import compute

C_GRID = np.logspace(-4, 1, 11)


@torch.no_grad()
def extract(encoder, size, mean, std, paths, batch_size=64, workers=8, device="cuda"):
    """One feature vector per image, in the order of `paths`."""
    encoder = encoder.to(device).eval()
    while True:
        try:
            if os.environ.get("HEE_TEST_OOM") and batch_size > 8:                 # self-test only
                raise torch.cuda.OutOfMemoryError("simulated")
            return _extract(encoder, size, mean, std, paths, batch_size, workers, device)
        except RuntimeError as e:
            if not is_oom(e) or batch_size == 1:
                raise
            torch.cuda.empty_cache(); batch_size = max(1, batch_size // 2)
            print(f"  out of GPU memory: feature extraction restarts with batch size {batch_size}", flush=True)


def _extract(encoder, size, mean, std, paths, batch_size, workers, device):
    dl = torch.utils.data.DataLoader(ImageDataset(paths, np.zeros(len(paths), dtype=np.int64), eval_transform(size, mean, std)),
                                     batch_size=batch_size, num_workers=workers)
    out = []
    for x, _ in dl:
        f = encoder(x.cuda(non_blocking=True) if device == "cuda" else x)      # float32, no autocast
        out.append(f.float().cpu())
    return torch.cat(out).numpy()


def _full(clf, X, K):
    p = np.zeros((len(X), K)); p[:, clf.classes_] = clf.predict_proba(X)
    return p


def fit_predict(Xtr, ytr, Xva, yva, Xte, K):
    """Returns (test probabilities (n, K), chosen C, validation AUROC, validation AUROC for every C)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best, grid = None, {}
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr)
        v = compute(yva, _full(clf, Xva, K))["auroc"]
        grid[f"{C:.6g}"] = round(float(v), 5)
        if best is None or v > best[0]:
            best = (v, float(C), clf)
    return _full(best[2], Xte, K), best[1], float(best[0]), grid


def cross_validate(X, y, K, folds=5, groups=None, seed=0):
    """Out-of-fold test probabilities for every image. Inside each fold about one seventh of the training part
    (stratified, patient-disjoint when groups are given) is held out to choose C."""
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    outer = (StratifiedGroupKFold(folds, shuffle=True, random_state=seed) if groups is not None
             else StratifiedKFold(folds, shuffle=True, random_state=seed))
    prob = np.zeros((len(y), K)); chosen = []
    for f, (tr, te) in enumerate(outer.split(X, y, groups)):
        ytr, gtr = y[tr], (None if groups is None else groups[tr])
        counts = np.bincount(ytr)
        k_in = min(7, len(set(gtr)) if gtr is not None else int(counts[counts > 0].min()))
        if k_in < 2:
            raise InputError(f"cross-validation fold {f}: too few samples or patients for the inner validation split")
        inner = (StratifiedGroupKFold(k_in, shuffle=True, random_state=seed + f) if gtr is not None
                 else StratifiedKFold(k_in, shuffle=True, random_state=seed + f))
        a, b = None, None
        for cand_a, cand_b in inner.split(X[tr], ytr, gtr):
            if len(np.unique(ytr[cand_a])) >= 2 and len(np.unique(ytr[cand_b])) >= 2:
                a, b = cand_a, cand_b
                break
        if a is None:
            raise InputError(f"cross-validation fold {f}: could not form an inner validation split with at least 2 classes")
        p, C, _, _ = fit_predict(X[tr][a], ytr[a], X[tr][b], ytr[b], X[te], K)
        prob[te] = p; chosen.append(C)
    return prob, chosen
