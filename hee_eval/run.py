"""Command line entry point.

    python -m hee_eval.run --csv task.csv --image-root /data --weights /weights --out /out --mode both

Writes <out>/results.json (settings and metrics), <out>/results.txt (the same numbers as a table) and
<out>/predictions_lp.csv / predictions_ft.csv (per test image: CSV row number, file name as written in the CSV, label, metadata columns
and the predicted probabilities of every model). <out>/cache holds features and predictions so that an
interrupted run can be resumed; the cache stays on your side."""
import argparse, glob, hashlib, json, os, platform, sys, time
import numpy as np
import torch
from . import __version__
from .data import read_csv, check, auto_split, precision_name, InputError
from .metrics import compute, bootstrap
from .models import MODELS, DEFAULT_MODELS, REFERENCE, build_encoder, weight_path
from .linprobe import C_GRID


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hash():
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.py"))):
        h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


LOG_FILE = None


def log(*a):
    print(*a, flush=True)
    if LOG_FILE:
        with open(LOG_FILE, "a") as fh:
            print(*a, file=fh)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="CSV with columns path,label[,split]")
    ap.add_argument("--image-root", default=None, help="folder that the paths in the CSV are relative to (default: the CSV's folder)")
    ap.add_argument("--weights", required=True, help="folder with the model weight files")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--mode", choices=["lp", "ft", "both"], default="lp", help="lp = linear probing, ft = full fine-tuning")
    ap.add_argument("--models", default="all", help="comma-separated model names, or 'all'")
    ap.add_argument("--cv", type=int, default=5, help="folds for cross-validation, used when the CSV has no split column (linear probing only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", choices=["auto", "fp16", "bf16", "fp32"], default="auto", help=argparse.SUPPRESS)   # for our own checks
    ap.add_argument("--ft-epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=64, help="batch size for feature extraction")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="data loading processes")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for the confidence intervals")
    ap.add_argument("--task-name", default=None, help="short name for the task, stored in the results")
    a = ap.parse_args(argv)
    if a.precision != "auto":
        os.environ["HEE_PRECISION"] = a.precision

    names = DEFAULT_MODELS if a.models == "all" else list(dict.fromkeys(s.strip() for s in a.models.split(",") if s.strip()))
    if not names:
        sys.exit(f"no models specified. Available: {', '.join(DEFAULT_MODELS)}")
    for n in names:
        if n not in MODELS:
            sys.exit(f"unknown model '{n}'. Available: {', '.join(DEFAULT_MODELS)}")
    modes = ["lp", "ft"] if a.mode == "both" else [a.mode]
    cuda = torch.cuda.is_available()
    if "ft" in modes and not cuda:
        sys.exit("fine-tuning needs a GPU (torch.cuda.is_available() is False)")
    root = a.image_root or os.path.dirname(os.path.abspath(a.csv))
    os.makedirs(os.path.join(a.out, "cache"), exist_ok=True)

    global LOG_FILE
    LOG_FILE = os.path.join(a.out, "log.txt")
    log(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} harvard-eye-eval {__version__} (code {code_hash()}) =====")
    config = {k: v for k, v in vars(a).items() if k not in ("csv", "image_root", "weights", "out")}
    log(f"config: {json.dumps(config)}")
    log(f"environment: python {platform.python_version()}, torch {torch.__version__}, "
        f"GPU {torch.cuda.get_device_name(0) + ', %.0f GB' % (torch.cuda.get_device_properties(0).total_memory / 2**30) if cuda else 'none'}")
    log(f"precision: linear probing fp32, fine-tuning {precision_name()}" + (" (this GPU has no native bfloat16)" if cuda and precision_name() == "fp16" and a.precision == "auto" else ""))
    try:
        d = read_csv(a.csv, root)
        log(f"checking {len(d['y'])} images ...")
        summary = check(d, log)
    except InputError as e:
        sys.exit(f"input error: {e}")
    K = summary["num_classes"]
    log(f"{summary['n_images']} images, {K} classes, counts per class: {summary['class_counts']}")
    if d["class_names"]:
        log("classes: " + ", ".join(f"{i} = {c}" for i, c in enumerate(d["class_names"])))
    use_cv = d["split"] is None
    skipped = [n for n in names if weight_path(n, a.weights) and not os.path.exists(weight_path(n, a.weights))]
    for n in skipped:
        log(f"WARNING: {n} is skipped, weight file not found: {weight_path(n, a.weights)}")
    names = [n for n in names if n not in skipped]
    if not names:
        sys.exit("no weight files found in " + a.weights + ". See README, 'Weights'.")

    weights_sha = {}
    for n in names:
        w = weight_path(n, a.weights)
        if w:
            weights_sha[n] = sha256(w)

    csv_sha = sha256(a.csv)
    chash = code_hash()
    key = hashlib.sha256((csv_sha + f"|{a.seed}|{a.cv}|{a.ft_epochs}|{precision_name()}|{chash}").encode()).hexdigest()[:12]
    idx = None
    if use_cv:
        if "ft" in modes:
            try:
                idx = auto_split(d["y"], d["patient"], a.seed)   # used by fine-tuning only
            except InputError as e:
                sys.exit(f"input error: {e}")
            log("no split column: linear probing uses %d-fold cross-validation, fine-tuning uses an automatic 70 / 10 / 20 split "
                "(train %d, val %d, test %d images)" % (a.cv, len(idx["train"]), len(idx["val"]), len(idx["test"])))
    else:
        idx = {s: np.where(d["split"] == s)[0] for s in ("train", "val", "test")}
    y_evals = {}
    if "lp" in modes:
        y_evals["lp"] = d["y"] if use_cv else d["y"][idx["test"]]
    if "ft" in modes:
        y_evals["ft"] = d["y"][idx["test"]]
    results, all_probs = {}, {}
    for mode in modes:
        probs, infos = {}, {}
        for n in names:
            wtag = weights_sha.get(n, "random")[:8]
            cache = os.path.join(a.out, "cache", f"{mode}__{n}__{key}__{wtag}.npz")
            if os.path.exists(cache):
                z = np.load(cache, allow_pickle=False)
                probs[n], infos[n] = z["prob"], json.loads(str(z["info"]))
                log(f"[{mode}] {n}: loaded from cache")
                continue
            t0 = time.time()
            log(f"[{mode}] {n} ...")
            if mode == "lp":
                from .linprobe import extract, fit_predict, cross_validate
                fcache = os.path.join(a.out, "cache", f"feats__{n}__{key}__{wtag}.npy")
                if os.path.exists(fcache):
                    X = np.load(fcache)
                    cost = json.load(open(fcache + ".json")) if os.path.exists(fcache + ".json") else {}
                else:
                    enc, size, mean, std = build_encoder(n, a.weights)
                    if cuda:
                        torch.cuda.reset_peak_memory_stats()
                    te = time.time()
                    X = extract(enc, size, mean, std, d["paths"], a.batch_size, a.workers, "cuda" if cuda else "cpu")
                    te = time.time() - te
                    cost = dict(extract_seconds=round(te, 1), images=int(len(X)), images_per_second=round(len(X) / max(te, 1e-9), 1),
                                peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
                                peak_gpu_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None)
                    with open(fcache + ".tmp", "wb") as fh:
                        np.save(fh, X)
                    os.replace(fcache + ".tmp", fcache)
                    json.dump(cost, open(fcache + ".json", "w"))
                    del enc
                    if cuda:
                        torch.cuda.empty_cache()
                tf = time.time()
                if use_cv:
                    p, Cs = cross_validate(X, d["y"], K, a.cv, d["patient"], a.seed)
                    info = dict(protocol=f"{a.cv}-fold cross-validation", C=Cs, feature_dim=int(X.shape[1]))
                else:
                    p, C, v, grid = fit_predict(X[idx["train"]], d["y"][idx["train"]], X[idx["val"]], d["y"][idx["val"]], X[idx["test"]], K)
                    info = dict(protocol="train / val / test", C=C, val_auroc=v, val_auroc_per_C=grid, feature_dim=int(X.shape[1]))
                    log(f"  chosen C {C:g}, val AUROC {v:.4f}; per C: {grid}")
                info.update(cost, classifier_seconds=round(time.time() - tf, 1), precision="fp32")
                log(f"  time: features {cost.get('extract_seconds')} s ({cost.get('images_per_second')} images/s), classifier "
                    f"{info['classifier_seconds']} s; peak GPU memory {cost.get('peak_gpu_gb')} GB")
                info["config"] = dict(input_size=MODELS[n][1], resize="bicubic, no crop", scaler="StandardScaler",
                                      classifier="LogisticRegression (L2, max_iter 3000)", C_grid=sorted(float(c) for c in C_GRID),
                                      selection="validation AUROC")
            else:
                from .finetune import finetune
                sp = lambda s: (d["paths"][idx[s]], d["y"][idx[s]])
                p, info = finetune(n, a.weights, sp("train"), sp("val"), sp("test"), K, seed=a.seed, epochs=a.ft_epochs,
                                   workers=a.workers, log=log)
                info["protocol"] = "automatic 70 / 10 / 20 split" if use_cv else "train / val / test"
                log(f"  time: {info['seconds'] / 60:.1f} min for {info['epochs_run']} epochs ({info['seconds_per_epoch']:.0f} s per epoch); "
                    f"peak GPU memory {info['peak_gpu_gb']} GB (reserved {info['peak_gpu_reserved_gb']} GB)")
            info["seconds"] = round(time.time() - t0)
            with open(cache + ".tmp", "wb") as fh:
                np.savez(fh, prob=p, info=json.dumps(info))
            os.replace(cache + ".tmp", cache)
            probs[n], infos[n] = p, info
        log(f"[{mode}] bootstrap ({a.n_boot} resamples) ...")
        y_eval = y_evals[mode]
        boot = bootstrap(y_eval, probs, REFERENCE, a.n_boot, a.seed)
        results[mode] = {n: {**compute(y_eval, probs[n]), **boot[n], "info": infos[n]} for n in names}
        all_probs[mode] = dict(prob=probs, rows=np.arange(len(d["y"])) if (use_cv and mode == "lp") else idx["test"])

    res_path = os.path.join(a.out, "results.json")
    if os.path.exists(res_path):
        try:
            with open(res_path) as fh:
                prev_modes = set(json.load(fh).get("results", {})) - set(modes)
            if prev_modes:
                log(f"note: overwriting previous results.json that also contained {sorted(prev_modes)}; run with --mode both to combine modes")
        except Exception:
            pass
    meta = dict(kit_version=__version__, code_hash=chash, task_name=a.task_name, csv_sha256=csv_sha, data=summary,
                cross_validation=bool(use_cv), config=config, seed=a.seed, n_boot=a.n_boot, models=names, skipped_models=skipped,
                class_names=d["class_names"], metadata_columns=list(d["meta"]), weights_sha256=weights_sha,
                reference_model=REFERENCE if REFERENCE in names else None,
                environment=dict(python=platform.python_version(), torch=torch.__version__,
                                 timm=__import__("timm").__version__, sklearn=__import__("sklearn").__version__,
                                 numpy=np.__version__, gpu=torch.cuda.get_device_name(0) if cuda else None))
    with open(res_path + ".tmp", "w") as fh:
        json.dump(dict(meta=meta, results=results), fh, indent=1)
    os.replace(res_path + ".tmp", res_path)
    # per-image predictions on the test images, for computing further metrics later: CSV row number, file name,
    # true label, the metadata columns of the input CSV, and the predicted probability of every class for every model
    import csv as _csv
    for mode in modes:
        rows_idx = all_probs[mode]["rows"]
        with open(os.path.join(a.out, f"predictions_{mode}.csv"), "w", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(["row", "path", "label"] + list(d["meta"]) + [f"{n}:p{c}" for n in names for c in range(K)])
            for j, i in enumerate(rows_idx):
                w.writerow([int(i) + 2, d["rel"][i], int(d["y"][i])] + [d["meta"][c][i] for c in d["meta"]]
                           + [f"{all_probs[mode]['prob'][n][j, c]:.6f}" for n in names for c in range(K)])
    lines = []
    diff_hdr = f"   difference vs {REFERENCE}" if REFERENCE in names else ""
    for mode in modes:
        lines.append({"lp": "Linear probing", "ft": "Full fine-tuning"}[mode] + f" (n = {len(y_evals[mode])})")
        lines.append(f"  {'model':26s} {'AUROC':>7s} {'95% CI':>17s} {'AUPRC':>7s} {'acc':>7s}{diff_hdr}")
        for n in names:
            r = results[mode][n]; dv = r.get("diff_vs_reference")
            diff = (f"   {dv['mean']:+.3f} [{dv['ci95'][0]:+.3f}, {dv['ci95'][1]:+.3f}]" if dv else "")
            lines.append(f"  {n:26s} {r['auroc']:7.3f}   [{r['auroc_ci95'][0]:.3f}, {r['auroc_ci95'][1]:.3f}] {r['auprc']:7.3f} {r['accuracy']:7.3f}{diff}")
        lines.append("")
    lines.append("Time and GPU memory" + (f" ({torch.cuda.get_device_name(0)}, linear probing fp32, fine-tuning {precision_name()})" if cuda else ""))
    lines.append(f"  {'model':26s} {'mode':>4s} {'minutes':>8s} {'peak GPU GB':>12s}   detail")
    for mode in modes:
        for n in names:
            i = results[mode][n]["info"]
            if mode == "lp":
                det = f"features {i.get('extract_seconds')} s ({i.get('images_per_second')} images/s), classifier {i.get('classifier_seconds')} s"
            else:
                det = f"{i.get('epochs_run')} epochs, {i.get('seconds_per_epoch')} s per epoch, batch chunk {i.get('micro_batch')}"
            pk = i.get("peak_gpu_gb")
            lines.append(f"  {n:26s} {mode:>4s} {i['seconds'] / 60:8.1f} {pk if pk is not None else float('nan'):12.1f}   {det}")
    lines.append("")
    with open(os.path.join(a.out, "results.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    log("\n" + "\n".join(lines))
    # one archive with everything to send back
    import re, zipfile
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", a.task_name) if a.task_name else "task"
    zname = f"harvard_eye_fm_results_{tag}_{time.strftime('%Y%m%d_%H%M')}.zip"
    for old in glob.glob(os.path.join(a.out, f"harvard_eye_fm_results_{tag}_*.zip")):
        os.remove(old)
    log(f"done. Please send back {zname} from the output folder")
    with zipfile.ZipFile(os.path.join(a.out, zname + ".tmp"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["results.json", "results.txt", "log.txt"] + [f"predictions_{m}.csv" for m in modes]:
            z.write(os.path.join(a.out, f), f)
    os.replace(os.path.join(a.out, zname + ".tmp"), os.path.join(a.out, zname))


if __name__ == "__main__":
    try:
        main()
    except InputError as e:
        sys.exit(f"input error: {e}")
