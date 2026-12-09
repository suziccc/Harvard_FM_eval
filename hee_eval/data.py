"""CSV reading, input checks, image dataset."""
import csv, hashlib, os, random
import numpy as np
import torch
from PIL import Image

SPLITS = ("train", "val", "test")


class InputError(Exception):
    pass


def _as_int(v):
    f = float(v)                      # "1" and "1.0" are both class 1; "1.5" or text is a class name
    if f != int(f):
        raise ValueError(v)
    return int(f)


def load_rgb(path):
    """8-bit RGB image. Greyscale, palette, RGBA and CMYK files are converted; 16-bit files are scaled to 8 bits."""
    with Image.open(path) as im:
        if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            a = np.asarray(im, dtype=np.float32)
            lo, hi = float(a.min()), float(a.max())
            return Image.fromarray(((a - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)).convert("RGB")
        return im.convert("RGB")


def read_csv(csv_path, image_root):
    """Columns: path, label, split (optional), patient_id (optional). Any other column is kept as metadata and
    written next to the per-image predictions (for subgroup analyses).
    path is relative to image_root (or absolute); label is an integer class starting at 0, or a class name
    (names are numbered in alphabetical order); split is train / val / test. Without a split column linear
    probing uses cross-validation and fine-tuning uses an automatic split (see auto_split)."""
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:      # utf-8-sig: files saved by Excel start with a BOM
        rows = [{(k or "").strip().lower(): (v or "") for k, v in r.items()} for r in csv.DictReader(fh)]
    if not rows:
        raise InputError("the CSV has no rows")
    cols = set(rows[0])
    for c in ("path", "label"):
        if c not in cols:
            raise InputError(f"the CSV needs a '{c}' column (found: {sorted(cols)})")
    paths, labels, splits, patients, rel = [], [], [], [], []
    for i, r in enumerate(rows, start=2):
        p = r["path"].strip().replace("\\", "/")
        if not p:
            raise InputError(f"line {i}: the path is empty")
        paths.append(p if os.path.isabs(p) else os.path.join(image_root, p)); rel.append(p)
        if not r["label"].strip():
            raise InputError(f"line {i}: the label is empty")
        labels.append(r["label"].strip())
        if "split" in cols:
            s = r["split"].strip().lower()
            s = {"valid": "val", "validation": "val"}.get(s, s)
            if s not in SPLITS:
                raise InputError(f"line {i}: split '{r['split']}' is not one of train / val / test")
            splits.append(s)
        if "patient_id" in cols:
            patients.append(r["patient_id"].strip())
    if patients:
        if not any(patients):
            patients = []
        else:
            for i, pid in enumerate(patients, start=2):
                if not pid:
                    raise InputError(f"line {i}: patient_id is empty")
    try:
        y, names = [_as_int(v) for v in labels], None
        if min(y) < 0:
            raise InputError("integer labels must be 0, 1, 2, ...")
    except ValueError:
        names = sorted(set(labels))
        y = [names.index(v) for v in labels]
    extra = [c for c in rows[0] if c and c not in ("path", "label", "split", "patient_id")]
    return dict(paths=np.array(paths), y=np.array(y, dtype=np.int64), class_names=names,
                meta={c: [r[c].strip() for r in rows] for c in extra}, rel=rel,
                split=np.array(splits) if splits else None,
                patient=np.array(patients) if patients else None)


def auto_split(y, patient=None, seed=0):
    """Stratified 70 / 10 / 20 split into train / val / test, patient-disjoint when patient ids are given."""
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    def kf(k, s):
        return StratifiedGroupKFold(k, shuffle=True, random_state=s) if patient is not None else StratifiedKFold(k, shuffle=True, random_state=s)
    counts = np.bincount(y)
    min_cls = int(counts[counts > 0].min())
    k_te = min(5, len(set(patient)) if patient is not None else min_cls)
    if k_te < 2:
        raise InputError("too few samples or patients for an automatic train / val / test split")
    rest, te = next(kf(k_te, seed).split(y, y, patient))
    y_rest, p_rest = y[rest], (None if patient is None else patient[rest])
    counts_r = np.bincount(y_rest)
    k_va = min(8, len(set(p_rest)) if p_rest is not None else int(counts_r[counts_r > 0].min()))
    if k_va < 2:
        raise InputError("too few samples or patients for an automatic train / val / test split")
    a, b = next(kf(k_va, seed + 1).split(y_rest, y_rest, p_rest))
    split = {"train": rest[a], "val": rest[b], "test": te}
    for s in ("val", "test"):
        if len(np.unique(y[split[s]])) < 2:
            raise InputError(f"automatic split produced fewer than 2 classes in '{s}'; provide an explicit split column")
    return split


def check(d, log=print):
    """Raises InputError on problems that would make the results wrong; returns a summary without any file names."""
    missing = [p for p in d["paths"] if not os.path.isfile(p)]
    if missing:
        raise InputError(f"{len(missing)} image files not found, e.g. {missing[0]}")
    K = int(d["y"].max()) + 1
    absent = sorted(set(range(K)) - set(d["y"].tolist()))
    if absent:
        raise InputError(f"labels must be consecutive from 0; classes {absent} never appear")
    if K < 2:
        raise InputError("the task needs at least 2 classes")
    summary = {"num_classes": K, "n_images": int(len(d["y"])), "has_patient_id": d["patient"] is not None}
    if d["split"] is not None:
        counts = {}
        for s in SPLITS:
            m = d["split"] == s
            if not m.any():
                raise InputError(f"split '{s}' is empty; provide train, val and test, or drop the split column to use cross-validation")
            counts[s] = np.bincount(d["y"][m], minlength=K).tolist()
        if min(counts["train"]) == 0:
            raise InputError(f"every class needs at least one training image (train counts per class: {counts['train']})")
        for s in ("val", "test"):
            if sum(c > 0 for c in counts[s]) < 2:
                raise InputError(f"split '{s}' needs images from at least 2 classes")
        summary["class_counts"] = counts
        if d["patient"] is not None:
            groups = {s: set(d["patient"][d["split"] == s]) for s in SPLITS}
            leak = (groups["train"] & groups["test"]) | (groups["train"] & groups["val"]) | (groups["val"] & groups["test"])
            if leak:
                raise InputError(f"{len(leak)} patients appear in more than one split; split by patient")
    else:
        summary["class_counts"] = {"all": np.bincount(d["y"], minlength=K).tolist()}
    # unreadable images, exact duplicate files
    seen, dup_within, dup_across = {}, 0, 0
    for i, p in enumerate(d["paths"]):
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception:
            raise InputError(f"cannot read image: {p}")
        h = hashlib.md5()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        k = h.hexdigest()
        if k in seen:
            j = seen[k]
            if d["split"] is not None and d["split"][i] != d["split"][j]:
                dup_across += 1
            else:
                dup_within += 1
        else:
            seen[k] = i
    summary["duplicate_files_within_split"] = dup_within
    summary["duplicate_files_across_splits"] = dup_across
    if dup_across:
        log(f"WARNING: {dup_across} identical image files appear in more than one split; the run continues and "
            f"the count is stored in the results")
    if dup_within:
        log(f"note: {dup_within} identical image files within a split")
    return summary


class ImageDataset(torch.utils.data.Dataset):
    """With `seed`, the random augmentation of image i in epoch e depends only on (seed, e, i): the result is the same
    for any number of data loading processes. Set `.epoch` before each epoch (the loader must restart its workers)."""

    def __init__(self, paths, labels, transform, seed=None):
        self.p, self.y, self.tf, self.seed, self.epoch = paths, labels, transform, seed, 0

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        im = load_rgb(self.p[i])
        if self.seed is not None:
            s = (self.seed * 1_000_003 + self.epoch * 100_003 + int(i)) % (2 ** 32)
            if torch.utils.data.get_worker_info() is not None:
                random.seed(s); np.random.seed(s); torch.manual_seed(s)
                return self.tf(im), int(self.y[i])
            r_st, n_st, t_st = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
            try:
                # main process (--workers 0): seed the CPU generator only. torch.manual_seed would also reseed the GPU
                # generators, which drive drop path, and the run would then differ from one with worker processes.
                random.seed(s); np.random.seed(s); torch.default_generator.manual_seed(s)
                return self.tf(im), int(self.y[i])
            finally:
                random.setstate(r_st); np.random.set_state(n_st); torch.random.set_rng_state(t_st)
        return self.tf(im), int(self.y[i])


def eval_transform(size, mean, std):
    import torchvision.transforms as T
    return T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(mean, std)])


PRECISIONS = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def amp_dtype():
    """Numeric precision of the forward pass: bfloat16 when the GPU supports it natively, float16 (with a gradient
    scaler in fine-tuning) otherwise. The one that was used is written to the log and to the results.
    HEE_PRECISION=fp16|bf16|fp32 overrides the choice; it is meant for our own checks, not for normal use."""
    p = os.environ.get("HEE_PRECISION", "auto")
    if os.environ.get("HEE_TEST_FP16"):          # self-test only
        p = "fp16"
    if p == "auto":
        if not torch.cuda.is_available():
            return torch.float32
        try:                                     # native support only: older GPUs emulate bfloat16, which is slow
            native = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:                        # older PyTorch without that argument
            native = torch.cuda.is_bf16_supported()
        return torch.bfloat16 if native else torch.float16
    if p not in PRECISIONS:
        raise InputError(f"unknown precision '{p}' (choose fp16, bf16 or fp32)")
    return PRECISIONS[p]


def precision_name():
    return {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}[amp_dtype()]


def autocast():
    """Autocast context for the chosen precision (a no-op for fp32)."""
    dt = amp_dtype()
    return torch.autocast("cuda", dtype=dt if dt != torch.float32 else torch.float16, enabled=dt != torch.float32)


def is_oom(e):
    """True for GPU out-of-memory errors, including the ones CUDA libraries raise as plain RuntimeError."""
    return isinstance(e, torch.cuda.OutOfMemoryError) or any(
        m in str(e) for m in ("out of memory", "ALLOC_FAILED", "CUDNN_STATUS_NOT_INITIALIZED"))


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.use_deterministic_algorithms(True, warn_only=True)


Image.MAX_IMAGE_PIXELS = None                    # very large fundus photographs are not "decompression bombs"
