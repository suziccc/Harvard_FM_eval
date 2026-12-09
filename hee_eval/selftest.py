"""Self-test on synthetic images: checks the environment, the GPU and (optionally) that every weight file loads.

    python -m hee_eval.selftest [--weights /weights]

Takes a minute or two. It uses a small randomly initialised network, so its numbers mean nothing."""
import argparse, csv, json, os, sys, tempfile
import numpy as np
import torch
from PIL import Image


def make_dataset(folder, n_per_class=40, classes=3, seed=0):
    rng = np.random.default_rng(seed); rows = []
    colours = [(200, 60, 40), (60, 160, 60), (60, 80, 200)]
    os.makedirs(os.path.join(folder, "images"), exist_ok=True)
    for c in range(classes):
        for i in range(n_per_class):
            img = rng.integers(0, 60, (256, 256, 3)).astype(np.uint8)
            x, y = rng.integers(40, 180, 2)
            img[y:y + 60, x:x + 60] = np.clip(np.array(colours[c]) + rng.integers(-20, 20, 3), 0, 255)
            name = f"images/c{c}_{i:03d}.png"
            Image.fromarray(img).save(os.path.join(folder, name))
            split = "train" if i < n_per_class * 0.6 else "val" if i < n_per_class * 0.8 else "test"
            rows.append((name, c, split, f"p{c}_{i}"))
    with open(os.path.join(folder, "task.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["path", "label", "split", "patient_id"]); w.writerows(rows)
    return os.path.join(folder, "task.csv")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=None, help="if given, every weight file in this folder is loaded and run once")
    a = ap.parse_args(argv)
    from .run import main as run
    from .models import DEFAULT_MODELS, build_encoder, weight_path
    cuda = torch.cuda.is_available()
    print(f"torch {torch.__version__}, GPU: {torch.cuda.get_device_name(0) if cuda else 'none'}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = make_dataset(tmp)
        out = os.path.join(tmp, "out")
        run(["--csv", csv_path, "--weights", tmp, "--out", out, "--models", "selftest-vit-tiny",
             "--mode", "both" if cuda else "lp", "--ft-epochs", "2", "--n-boot", "50", "--workers", "2"])
        r = json.load(open(os.path.join(out, "results.json")))
        assert "lp" in r["results"] and 0.0 <= r["results"]["lp"]["selftest-vit-tiny"]["auroc"] <= 1.0
        # no split column and class names as labels: cross-validation for linear probing, automatic split for fine-tuning
        rows = list(csv.DictReader(open(csv_path)))
        cv_csv = os.path.join(tmp, "task_cv.csv")
        with open(cv_csv, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["path", "label", "patient_id"]); w.writerows((x["path"], "class_" + "bca"[int(x["label"])], x["patient_id"]) for x in rows)
        run(["--csv", cv_csv, "--weights", tmp, "--out", os.path.join(tmp, "out_cv"), "--models", "selftest-vit-tiny",
             "--mode", "both" if cuda else "lp", "--ft-epochs", "2", "--n-boot", "50", "--workers", "2"])
        r = json.load(open(os.path.join(tmp, "out_cv", "results.json")))
        assert r["meta"]["class_names"] == ["class_a", "class_b", "class_c"]
    print("pipeline self-test passed", flush=True)
    if a.weights:
        ok = True
        for n in DEFAULT_MODELS:
            w = weight_path(n, a.weights)
            if not os.path.exists(w):
                print(f"  {n}: MISSING {w}"); ok = False; continue
            m, size, _, _ = build_encoder(n, a.weights)
            m = m.eval().to("cuda" if cuda else "cpu")
            with torch.no_grad():
                f = m(torch.zeros(1, 3, size, size, device="cuda" if cuda else "cpu"))
            print(f"  {n}: loaded, input {size}, feature dimension {f.shape[1]}", flush=True)
            del m
        if not ok:
            sys.exit("some weight files are missing")
        print("all weight files load", flush=True)


if __name__ == "__main__":
    main()
