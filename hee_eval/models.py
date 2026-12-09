"""Model registry: the image encoders and how each checkpoint is loaded into a timm backbone."""
import os
import torch
import timm

FUNDUS_MEAN, FUNDUS_STD = (0.485, 0.293, 0.196), (0.260, 0.180, 0.142)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

EVA = "eva02_large_patch14_clip_336"
DV2 = "vit_large_patch14_dinov2"
DV3 = "vit_large_patch16_dinov3"
DV3Q = "vit_large_patch16_dinov3_qkvb"
MAE = "vit_large_patch16_224"

# name -> (timm architecture, input size, mean, std, loader, weight file inside the weights directory)
MODELS = {
    "harvard-eye-fm-clip": (EVA, 336, FUNDUS_MEAN, FUNDUS_STD, "state", "harvard-eye-fm-clip.pth"),
    "eva02-clip-orig":       (EVA, 336, CLIP_MEAN, CLIP_STD, "state", "eva02_large_patch14_clip_336.merged2b.pth"),   # starting point of harvard-eye-fm-clip
    "harvard-eye-fm-dinov3":    (DV3, 224, FUNDUS_MEAN, FUNDUS_STD, "state", "harvard-eye-fm-dinov3.pth"),
    "dinov3-orig":           (DV3, 224, IMNET_MEAN, IMNET_STD, "state_token", "dinov3_vitl16_lvd1689m.pth"),             # starting point of harvard-eye-fm-dinov3
    "retfound-dinov3":       (DV3Q, 224, IMNET_MEAN, IMNET_STD, "retfound_dinov3", "retfound_dinov3.pth"),
    "retfound-mae-cfp":      (MAE, 224, IMNET_MEAN, IMNET_STD, "retfound_mae", "RETFound_mae_natureCFP.pth"),
    # not run by default
    "retfound-dinov2-meh":   (DV2, 224, IMNET_MEAN, IMNET_STD, "retfound_dinov2", "RETFound_dinov2_meh.pth"),
    # random weights, for the self-test only
    "selftest-vit-tiny":     ("vit_tiny_patch16_224", 224, IMNET_MEAN, IMNET_STD, "random", None),
}
OPTIONAL_MODELS = ["retfound-dinov2-meh"]             # available with --models, not part of "all"
DEFAULT_MODELS = [m for m in MODELS if not m.startswith("selftest") and m not in OPTIONAL_MODELS]
REFERENCE = "harvard-eye-fm-clip"   # paired differences are reported against this model


def weight_path(name, weights_dir):
    f = MODELS[name][5]
    return None if f is None else os.path.join(weights_dir, f)


def _check(missing, unexpected, name, allowed=()):
    missing = [k for k in missing if not k.startswith("head") and k not in allowed]
    if missing or unexpected:
        raise RuntimeError(f"{name}: checkpoint does not match the architecture "
                           f"(missing {missing[:5]}, unexpected {list(unexpected)[:5]})")


def build_encoder(name, weights_dir, drop_path=0.0):
    """Returns (timm model with num_classes=0, input size, mean, std)."""
    arch, size, mean, std, loader, _ = MODELS[name]
    kw = dict(num_classes=0, drop_path_rate=drop_path)
    if arch == DV2:
        kw.update(img_size=size)
    path = weight_path(name, weights_dir)
    if loader == "random":
        torch.manual_seed(0)
        return timm.create_model(arch, pretrained=False, **kw), size, mean, std
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name}: weight file not found: {path} (see README, 'Weights')")
    from timm.layers import resample_abs_pos_embed
    if loader in ("state", "state_token"):   # plain state dict of the image encoder; state_token: CLS-token pooling (upstream DINOv3)
        if loader == "state_token":
            kw.update(global_pool="token")
        m = timm.create_model(arch, pretrained=False, **kw)
        sd = torch.load(path, map_location="cpu", weights_only=True)
        if "pos_embed" in sd and sd["pos_embed"].shape != m.pos_embed.shape:
            sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], m.patch_embed.grid_size,
                                                     num_prefix_tokens=0 if m.no_embed_class else m.num_prefix_tokens)
        _check(*m.load_state_dict(sd, strict=False), name)
    elif loader == "retfound_mae":   # RETFound (Nature 2023): ViT-L/16, average pooling + fc_norm as in RETFound's models_vit
        m = timm.create_model(arch, pretrained=False, global_pool="avg", fc_norm=True, **kw)
        sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
        sd = {k: v for k, v in sd.items() if not (k.startswith("decoder") or k in ("mask_token", "norm.weight", "norm.bias"))}
        _check(*m.load_state_dict(sd, strict=False), name, allowed=("fc_norm.weight", "fc_norm.bias"))
    elif loader == "retfound_dinov2":  # teacher backbone, CLS token
        m = timm.create_model(arch, pretrained=False, **kw)
        sd = torch.load(path, map_location="cpu", weights_only=False)["teacher"]
        sd = {k[9:]: v for k, v in sd.items() if k.startswith("backbone.") and k != "backbone.mask_token"}
        sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], m.patch_embed.grid_size, num_prefix_tokens=1)
        _check(*m.load_state_dict(sd, strict=False), name)
    elif loader == "retfound_dinov3":  # official DINOv3 ViT-L/16 layout (no register tokens) -> timm
        m = timm.create_model(arch, pretrained=False, num_reg_tokens=0, global_pool="token", **kw)
        sd = torch.load(path, map_location="cpu", weights_only=False)["teacher"]
        sd = {k[9:].replace(".ls1.gamma", ".gamma_1").replace(".ls2.gamma", ".gamma_2"): v.float() for k, v in sd.items()
              if k.startswith("backbone.") and k not in ("backbone.mask_token", "backbone.rope_embed.periods")}
        for k in [k for k in sd if k.endswith("attn.qkv.bias")]:   # timm: q_bias / v_bias; the k bias is masked upstream
            b = sd.pop(k); d = b.shape[0] // 3
            sd[k.replace("qkv.bias", "q_bias")], sd[k.replace("qkv.bias", "v_bias")] = b[:d], b[2 * d:]
        _check(*m.load_state_dict(sd, strict=False), name)
    else:
        raise ValueError(loader)
    return m, size, mean, std
