"""Full fine-tuning with the RETFound recipe.

50 epochs, batch size 16, base lr 5e-3 (lr = base lr x batch / 256), 10 warm-up epochs then cosine (per iteration),
AdamW with weight decay 0.05, layer-wise lr decay 0.65, drop path 0.2, label smoothing 0.1,
RandAugment rand-m9-mstd0.5-inc1, random erasing 0.25, no mixup.
The epoch with the best validation AUROC is kept; its test predictions are returned.
If the GPU runs out of memory the batch is split and gradients are accumulated, so the effective batch size stays 16."""
import math, time
import numpy as np
import torch
import torch.nn as nn
import os, warnings
from .data import ImageDataset, eval_transform, amp_dtype, autocast, is_oom, seed_everything
from .metrics import compute
from .models import build_encoder


def _fixed_posterize(img, bits, **kw):
    from PIL import ImageOps
    return img if bits >= 8 else ImageOps.posterize(img, max(1, int(bits)))


def _patch_posterize():
    # recent Pillow rejects posterize with 0 bits, which RandAugment can request
    import timm.data.auto_augment as aa
    for k, v in list(aa.NAME_TO_OP.items()):
        if v is aa.posterize:
            aa.NAME_TO_OP[k] = _fixed_posterize


def finetune(name, weights_dir, d_train, d_val, d_test, K, seed=0, epochs=50, warmup=10, batch_size=16, base_lr=5e-3,
             layer_decay=0.65, weight_decay=0.05, drop_path=0.2, smoothing=0.1, workers=8, log=print):
    """d_*: (paths, labels). Returns (test probabilities (n, K), info dict)."""
    from timm.data import create_transform
    from timm.optim import create_optimizer_v2
    _patch_posterize()
    warnings.filterwarnings("ignore", message=".*deterministic.*")
    seed_everything(seed)
    torch.cuda.reset_peak_memory_stats()
    m, size, mean, std = build_encoder(name, weights_dir, drop_path=drop_path)
    m.reset_classifier(K)
    nn.init.trunc_normal_(m.head.weight, std=2e-5); nn.init.zeros_(m.head.bias)
    m = m.cuda()
    ttf = create_transform(size, is_training=True, auto_augment="rand-m9-mstd0.5-inc1", re_prob=0.25,
                           re_mode="pixel", re_count=1, interpolation="bicubic", mean=mean, std=std)
    etf = eval_transform(size, mean, std)
    g = torch.Generator(); g.manual_seed(seed)
    ds_tr = ImageDataset(*d_train, ttf, seed=seed)
    # no persistent workers: each epoch starts new workers that see the current ds_tr.epoch
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=True,
                                        num_workers=workers, generator=g)
    ds_ev = {s: ImageDataset(*d, etf) for s, d in (("val", d_val), ("test", d_test))}
    if len(dl_tr) == 0:
        raise RuntimeError(f"fewer than {batch_size} training images")
    lr = base_lr * batch_size / 256
    opt = create_optimizer_v2(m, "adamw", lr=lr, weight_decay=weight_decay, layer_decay=layer_decay)
    for gr in opt.param_groups:
        gr.setdefault("lr_scale", 1.0)
    crit = nn.CrossEntropyLoss(label_smoothing=smoothing)
    dtype = amp_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    steps_ep, micro, eval_bs = len(dl_tr), batch_size, 64

    @torch.no_grad()
    def predict(ds):
        nonlocal eval_bs
        m.eval()
        while True:
            try:
                dl = torch.utils.data.DataLoader(ds, batch_size=eval_bs, num_workers=workers)
                P = []
                for x, _ in dl:
                    with autocast():
                        P.append(m(x.cuda(non_blocking=True)).float().softmax(-1).cpu())
                return torch.cat(P).numpy()
            except RuntimeError as e:
                if not is_oom(e) or eval_bs == 1:
                    raise
                P = None
                torch.cuda.empty_cache()
                eval_bs = max(1, eval_bs // 2)
                log(f"  out of GPU memory during evaluation: retrying with batch size {eval_bs}")

    def step(x, y):
        nonlocal micro
        while True:
            try:
                opt.zero_grad(set_to_none=True); total = 0.0
                if os.environ.get("HEE_TEST_OOM") and micro == batch_size:       # self-test only
                    raise torch.cuda.OutOfMemoryError("simulated")
                for c in range(0, len(x), micro):
                    xb, yb = x[c:c + micro].cuda(non_blocking=True), y[c:c + micro].cuda(non_blocking=True)
                    with autocast():
                        loss = crit(m(xb), yb) * (len(xb) / len(x))
                    scaler.scale(loss).backward(); total += loss.detach().item()
                scaler.step(opt); scaler.update()
                return total
            except RuntimeError as e:
                if not is_oom(e) or micro == 1:
                    raise
                xb = yb = loss = None
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                if scaler.is_enabled() and hasattr(scaler, "_per_optimizer_states"):
                    scaler._per_optimizer_states.pop(id(opt), None)
                micro = max(1, micro // 2)
                log(f"  out of GPU memory: gradients are now accumulated over chunks of {micro} (effective batch stays {batch_size})")

    best, curve, history, t0 = None, [], [], time.time()
    y_val = np.asarray(d_val[1])
    for ep in range(epochs):
        m.train(); losses = []
        ds_tr.epoch = ep
        for it, (x, y) in enumerate(dl_tr):
            e = ep + it / steps_ep
            f = e / warmup if e < warmup else 0.5 * (1 + math.cos(math.pi * (e - warmup) / max(1, epochs - warmup)))
            for gr in opt.param_groups:
                gr["lr"] = lr * f * gr["lr_scale"]
            losses.append(step(x, y))
        loss = float(np.mean(losses))                      # mean training loss of the epoch
        pv = predict(ds_ev["val"]); mv = compute(y_val, pv)
        v = mv["auroc"]
        val_loss = float(-np.log(np.clip(pv[np.arange(len(y_val)), y_val], 1e-12, None)).mean())
        curve.append(round(float(v), 5))
        history.append(dict(epoch=ep + 1, train_loss=round(loss, 5), lr=lr * f, val_loss=round(val_loss, 5),
                            val_auroc=round(float(v), 5), val_accuracy=round(float(mv["accuracy"]), 5),
                            micro_batch=micro, seconds=round(time.time() - t0)))
        if best is None or v > best[0]:
            best = (float(v), ep + 1, predict(ds_ev["test"]))     # test predictions of the validation-selected epoch only
        log(f"  {name} epoch {ep + 1}/{epochs} lr {lr * f:.2e} train loss {loss:.4f} val loss {val_loss:.4f} "
            f"val AUROC {v:.4f} val acc {mv['accuracy']:.4f} ({time.time() - t0:.0f}s)")
    config = dict(epochs=epochs, warmup_epochs=warmup, batch_size=batch_size, base_lr=base_lr, lr=lr, schedule="linear warm-up, cosine (per iteration)",
                  optimizer="adamw", weight_decay=weight_decay, layer_decay=layer_decay, drop_path=drop_path, label_smoothing=smoothing,
                  auto_augment="rand-m9-mstd0.5-inc1", random_erasing=0.25, head_init_std=2e-5, input_size=size, mean=list(mean), std=list(std),
                  n_train=len(d_train[1]), n_val=len(d_val[1]), n_test=len(d_test[1]), steps_per_epoch=steps_ep, workers=workers, seed=seed)
    info = dict(config=config, history=history,
                best_epoch=best[1], val_auroc=best[0], val_curve=curve, seconds=round(time.time() - t0),
                micro_batch=micro, amp=str(dtype).replace("torch.", ""), grad_scaler=bool(scaler.is_enabled()), seed=seed, epochs=epochs,
                epochs_run=len(history), seconds_per_epoch=round((time.time() - t0) / max(1, len(history)), 1),
                peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1),
                peak_gpu_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 1))
    del m, opt
    torch.cuda.empty_cache()
    return best[2], info
