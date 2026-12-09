"""Download all model weights into the weights folder.

    HF_TOKEN=... python download_weights.py --weights /weights

Our two models and EVA02-CLIP need no account. Three public models are gated on Hugging Face: with your own account, open each page and accept the terms,
then create a read token and set HF_TOKEN:
    https://huggingface.co/YukunZhou/RETFound_mae_natureCFP        (retfound-mae-cfp)
    https://huggingface.co/YukunZhou/retfound_dinov3               (retfound-dinov3)
    https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m  (dinov3-orig)
EVA02-CLIP (timm/eva02_large_patch14_clip_336.merged2b) needs no account.
A model that cannot be downloaded is reported and skipped by the evaluation."""
import argparse, hashlib, os, shutil
import torch

# name -> (kind, source, file name in the weights folder)
OURS_REPO = "harrinium/Harvard-Eye-FM"
PUBLIC = {
    "harvard-eye-fm-clip": ("ours", "harvard-eye-fm-clip.pth", "88b005508e4a74c4b45b8ca9d446ec50bff32341dd6d9b259f28472c9dec344d"),
    "harvard-eye-fm-dinov3": ("ours", "harvard-eye-fm-dinov3.pth", "f16256b7870d38857f2791bc46b750e35bb37a6e924e36c2ff9754ababedd281"),
    "retfound-mae-cfp": ("hf", ("YukunZhou/RETFound_mae_natureCFP", "RETFound_mae_natureCFP.pth"), "RETFound_mae_natureCFP.pth"),
    "retfound-dinov3": ("hf", ("YukunZhou/retfound_dinov3", "retfound_dinov3.pth"), "retfound_dinov3.pth"),
    "eva02-clip-orig": ("timm", "eva02_large_patch14_clip_336.merged2b", "eva02_large_patch14_clip_336.merged2b.pth"),
    "dinov3-orig": ("timm", "vit_large_patch16_dinov3.lvd1689m", "dinov3_vitl16_lvd1689m.pth"),
    "retfound-dinov2-meh": ("hf", ("YukunZhou/RETFound_dinov2_meh", "RETFound_dinov2_meh.pth"), "RETFound_dinov2_meh.pth"),
}
DEFAULT = ["harvard-eye-fm-clip", "harvard-eye-fm-dinov3", "retfound-mae-cfp", "retfound-dinov3", "eva02-clip-orig", "dinov3-orig"]   # retfound-dinov2-meh only on request

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--weights", required=True)
ap.add_argument("--models", default="all", help="comma-separated model names to download, or 'all'")
a = ap.parse_args()
os.makedirs(a.weights, exist_ok=True)
CACHE = os.path.join(a.weights, ".download_cache")      # temporary; keeps downloads off /tmp and the home directory
os.environ["HF_HOME"] = CACHE
want = DEFAULT if a.models == "all" else [s.strip() for s in a.models.split(",") if s.strip() in PUBLIC]
failed = []
for name in want:
    kind, src, fname = PUBLIC[name]
    if kind == "ours":
        src, sha, fname = src, fname, src
    dst = os.path.join(a.weights, fname); tmp = dst + ".tmp"
    if os.path.exists(dst):
        print("exists", dst); continue
    print("downloading", name, flush=True)
    try:
        if kind == "ours":
            from huggingface_hub import hf_hub_download
            shutil.copy(hf_hub_download(OURS_REPO, src), tmp)          # public repository, no token needed
            h = hashlib.sha256()
            with open(tmp, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
            if h.hexdigest() != sha:
                raise RuntimeError("checksum mismatch, the download is damaged; run again")
        elif kind == "hf":
            from huggingface_hub import hf_hub_download
            shutil.copy(hf_hub_download(*src), tmp)
        else:
            import timm
            torch.save(timm.create_model(src, pretrained=True, num_classes=0).state_dict(), tmp)
        os.replace(tmp, dst)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        failed.append(name)
        if kind == "ours":
            hint = "Check the internet connection and run again."
        else:
            page = src[0] if kind == "hf" else "timm/" + src
            hint = f"If the model is gated, accept the terms on https://huggingface.co/{page} and set HF_TOKEN."
        print(f"  FAILED ({type(e).__name__}: {str(e)[:200]}). {hint}", flush=True)
shutil.rmtree(CACHE, ignore_errors=True)
print("done:", sorted(f for f in os.listdir(a.weights) if f.endswith(".pth")))
if failed:
    raise SystemExit("not downloaded: " + ", ".join(failed))
