"""Option 3: direct full-resolution regression from the sunspot map.

Why the diffusion route was abandoned
-------------------------------------
Four independent defects were found and fixed in the latent-conditioning route
(learning rate, input scale, EMA lag, loss share -- see
SPOT_COND_IMPLEMENTATION.md 6.1-6.5), yet a 500-step run still scored *worse*
than the unconditioned control on spot localisation. The measurements that
explain it:

  * sunspots occupy **28 of 900** latent cells (3%), and zeroing those cells
    changes the decoded image by only **1.6x** the background change -- the VAE
    latent carries the position, but weakly;
  * at the pixel level the same spots are **1812 px median**, 7% of the disc,
    i.e. a very strong signal.

So the bottleneck is the 30x30 latent, not the optimiser. Predicting the image
at full resolution removes it: no VAE, no diffusion noise, a plain supervised
U-Net that maps (sunspot map, light curve) -> image.

What this model is
------------------
A compact residual U-Net trained with L1 + gradient loss on the *disc only*:

    input  : [4, 240, 240]   spot map at t-1, t, t+1, plus a disc mask
             + 16 light-curve scalars appended as a broadcast channel
    output : [1, 240, 240]   one frame

Frames are predicted independently (the sun is nearly static over 12 h except
for the spots, which the map already tracks), which keeps the model small and
lets a single checkpoint cover every frame.

Usage::

    python ../evaluation/train_spot_unet.py --epochs 60 --batch 8
    python ../evaluation/train_spot_unet.py --eval-only --ckpt out/spot_unet.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, "sunspot-with-sora")
# Two supported layouts:
#   full repo  ->  <root>/sunspot-with-sora/origin_opensora/opensora
#   handoff zip->  <root>/origin_opensora/opensora
for _cand in (os.path.join(REPO, "origin_opensora"), os.path.join(ROOT, "origin_opensora")):
    if os.path.isdir(os.path.join(_cand, "opensora")):
        sys.path.insert(0, _cand)
        break
else:
    raise SystemExit(
        "cannot find origin_opensora/opensora next to the code; expected either "
        f"{os.path.join(REPO, 'origin_opensora')} or {os.path.join(ROOT, 'origin_opensora')}"
    )
sys.path.insert(0, HERE)

# Imported from the light ``spot_metrics`` rather than ``decide_spot_cond``: the
# latter pulls in the Open-Sora registry (diffusion stack), which the U-Net does
# not otherwise need. Keeping this dependency out is what makes the transferable
# bundle runnable with just torch/numpy/scipy.
from spot_metrics import frame_metrics  # noqa: E402

from opensora.datasets.datasets import SunObservationDataset  # noqa: E402
from opensora.datasets.spot_mask import build_spot_mask  # noqa: E402

DISC_FRAC = 0.476
RES = 240


# --------------------------------------------------------------------- data
def disc_mask(res: int) -> np.ndarray:
    yy, xx = np.mgrid[:res, :res]
    r = np.sqrt((yy - res / 2 + 0.5) ** 2 + (xx - res / 2 + 0.5) ** 2)
    return (r < DISC_FRAC * res).astype(np.float32)


def build_split(root: str, split: str, spot_csv: str, num_frames: int, res: int,
                gt_mask: bool = False, mask_scale: float = 1.0):
    """Load a split once into memory: maps, fluxes, images.

    ``gt_mask=True`` replaces the rasterised token map with the ground-truth dark
    region extracted from the image itself. That is **not usable at inference**
    (you cannot have the target), but as a diagnostic it separates two very
    different failures:

      * GT mask works  -> the architecture/loss are fine and the only broken
        part is the token -> pixel geometry (`spot_mask.py`);
      * GT mask fails  -> the model or the objective is the problem.
    """
    ds = SunObservationDataset(
        time_series_dir=os.path.join(root, split, "figure", "360p", "L16-S8"),
        brightness_dir=os.path.join(root, split, "brightness", "L16-S8"),
        spot_csv=spot_csv, num_frames=num_frames,
    )
    xs, fs, ys = [], [], []
    for i in range(len(ds)):
        s = ds[i]
        cond = np.asarray(s["text"], dtype=np.float32).reshape(-1)
        img = s["video"].mean(0).numpy()               # [16, 240, 240]
        t = min(num_frames, img.shape[0])
        if gt_mask:
            # Local-contrast detection: the limb and the off-disc sky both sit at
            # the clamp floor, so a global threshold is not enough.
            #
            # `uniform_filter` (O(n)) instead of `median_filter` (O(n*k^2)):
            # for 186 windows x 16 frames of 240x240 a size-25 median filter takes
            # >2 min of pure CPU and dominated the whole run, while a box blur of
            # the same radius is effectively free. The background estimate is
            # only used to find regions that are locally *darker*, so the
            # smoothing kernel shape does not matter.
            m = np.zeros((t, res, res), dtype=np.float32)
            inner = disc_mask(res) > 0
            for f in range(t):
                a = img[f]
                bg = ndimage.uniform_filter(a, size=25)
                m[f] = ((a < bg - 0.30) & inner).astype(np.float32)
            m = ndimage.gaussian_filter(m, sigma=(0, 2.0, 2.0))
        else:
            # Map at full resolution, gain 1 (the U-Net sees it directly, so the
            # amplitude no longer has to fight a noisy latent).
            #
            # ``mask_scale`` rescales the *area* of each Gaussian blob. Measured
            # on the validation split, ``scale=1`` renders blobs whose total area
            # is only 0.11x the true dark area, i.e. the mask is ~7x too small.
            # ``scale=10`` brings the area ratio to 1.09x (geometry-correct).
            m = build_spot_mask(cond[num_frames:], num_frames, grid=res, gain=1.0,
                                area_scale=mask_scale)
        m = m / (m.max() + 1e-6)                       # scale-free
        xs.append(m[:t]); ys.append(img[:t])
        fs.append(cond[:num_frames])
    return xs, fs, ys, ds.sequence_dirs


def make_input(maps: np.ndarray, flux: np.ndarray, f: int, dmask: np.ndarray):
    """[4, H, W] tensor: 3 temporal neighbourhood samples + disc, plus flux."""
    t = maps.shape[0]
    fr = [maps[min(max(f + d, 0), t - 1)] for d in (-2, 0, 2)]
    fl = np.full((RES, RES), float(flux.mean()), dtype=np.float32)
    return np.stack([*fr, dmask, fl], axis=0)          # 5 channels


# -------------------------------------------------------------------- model
class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
        )

    def forward(self, x):
        return self.net(x)


class SpotUNet(nn.Module):
    """Small residual U-Net: 5 -> 1 channel at 240x240, with a residual base.

    Single output channel, not three: the target is a grey-scale mean over the
    RGB channels, so a 3-channel head only triples the parameters without adding
    information (and the earlier version silently learned to emit the same value
    three times).
    """

    def __init__(self, cin=5, base=32):
        super().__init__()
        self.e1 = ConvBlock(cin, base)
        self.e2 = ConvBlock(base, base * 2)
        self.e3 = ConvBlock(base * 2, base * 4)
        self.bott = ConvBlock(base * 4, base * 4)
        self.d3 = ConvBlock(base * 8, base * 2)
        self.d2 = ConvBlock(base * 4, base)
        self.d1 = ConvBlock(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)
        # Baseline: mean brightness, so the net only learns detail.
        self.base_val = nn.Parameter(torch.zeros(1, 1, 1, 1))

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        b = self.bott(F.avg_pool2d(e3, 2))
        b = F.interpolate(b, scale_factor=2, mode="nearest")
        d3 = self.d3(torch.cat([b, e3], 1))
        d3 = F.interpolate(d3, scale_factor=2, mode="nearest")
        d2 = self.d2(torch.cat([d3, e2], 1))
        d2 = F.interpolate(d2, scale_factor=2, mode="nearest")
        d1 = self.d1(torch.cat([d2, e1], 1))
        return self.base_val + self.out(d1)


# --------------------------------------------------------------------- loss
def grad_loss(pred, gt):
    """L1 on finite differences: keeps the limb and spot edges sharp."""
    px = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    gx = gt[:, :, :, 1:] - gt[:, :, :, :-1]
    py = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    gy = gt[:, :, 1:, :] - gt[:, :, :-1, :]
    return (px - gx).abs().mean() + (py - gy).abs().mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--spot-weight", type=float, default=20.0,
                    help="extra loss weight inside the spot map")
    ap.add_argument("--offdisc-weight", type=float, default=2.0,
                    help=("loss weight outside the disc. Without this the model "
                          "received NO supervision off-limb (the disc mask zeroed "
                          "it) and learned to output -0.86 instead of -1.0, which "
                          "visibly brightened the whole frame."))
    ap.add_argument("--bias-weight", type=float, default=0.0,
                    help=("weight on a per-frame MEAN-matching term. Measured on "
                          "a converged run: the disc-mean error was +0.058 while "
                          "the patch-level std matched the target (0.240 vs "
                          "0.239). That is a pure DC offset, not missing detail, "
                          "and because it lifts the whole frame it compress the "
                          "apparent spot contrast. 0 disables the term."))
    ap.add_argument("--gt-mask", action="store_true",
                    help=("DIAGNOSTIC ONLY: feed the ground-truth dark region "
                          "instead of the token rasterisation. Isolates an "
                          "architecture problem from a token-geometry problem; "
                          "the resulting model cannot be used for inference."))
    ap.add_argument("--mask-scale", type=float, default=1.0,
                    help=("area multiplier for the token->pixel Gaussian blobs. "
                          "Measured: 1.0 gives blobs 0.11x the true dark area, "
                          "10.0 gives 1.09x (geometry-correct). This changes the "
                          "INPUT only; it does not retrain the calibration."))
    ap.add_argument(
        "--resume", default="",
        help=("initialise the weights from a previous checkpoint and keep "
              "training. Used to re-balance an already-trained model (e.g. raise "
              "--spot-weight on a run that converged with the right brightness "
              "but weak spots) instead of restarting from random init."),
    )
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt", default=os.path.join(HERE, "out", "spot_unet.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "spot_unet_results.json"))
    args = ap.parse_args()

    root = os.environ.get("SUNSPOT_DATA_ROOT", "")
    spot_csv = os.environ.get("SUNSPOT_SPOT_CSV", "")
    if not root:
        raise SystemExit("SUNSPOT_DATA_ROOT is not set; run `source ../env.sh` first")
    device = "cuda"
    os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)

    t0 = time.time()
    print(f"input mask: {'GROUND TRUTH (diagnostic)' if args.gt_mask else 'token rasterisation'}"
          f"  (mask_scale={args.mask_scale})")
    tr_x, tr_f, tr_y, _ = build_split(root, "training", spot_csv, args.frames, RES,
                                     gt_mask=args.gt_mask, mask_scale=args.mask_scale)
    va_x, va_f, va_y, va_names = build_split(root, "validation", spot_csv, args.frames, RES,
                                            gt_mask=args.gt_mask, mask_scale=args.mask_scale)
    print(f"data: {len(tr_x)} train / {len(va_x)} val windows  ({time.time() - t0:.0f}s)")

    dmask = disc_mask(RES)
    # Pre-render every (window, frame) sample: cheap enough to keep in RAM.
    def flatten(X, Fn, Y):
        ins, gts, masks = [], [], []
        for k in range(len(X)):
            maps, flux, img = X[k], Fn[k], Y[k]
            for f in range(maps.shape[0]):
                ins.append(make_input(maps, flux, f, dmask))
                gts.append(img[f][None])                 # [1,H,W]
                masks.append(maps[f][None])
        return (np.stack(ins).astype(np.float32),
                np.stack(gts).astype(np.float32),
                np.stack(masks).astype(np.float32))

    trI, trG, trM = flatten(tr_x, tr_f, tr_y)
    vaI, vaG, vaM = flatten(va_x, va_f, va_y)
    print(f"samples: train {len(trI)}  val {len(vaI)}")

    model = SpotUNet(cin=5, base=args.base).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"model: {n_par / 1e6:.2f} M params")

    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        # The checkpoint may come from the 3-channel head used in the first
        # version; keep the single-channel output of this run and only reuse the
        # shared trunk so an old checkpoint is still usable.
        own = model.state_dict()
        compatible = {k: v for k, v in state.items()
                      if k in own and own[k].shape == v.shape}
        skipped = [k for k in state if k not in compatible]
        model.load_state_dict(compatible, strict=False)
        print(f"resumed from {args.resume}")
        print(f"  loaded {len(compatible)}/{len(state)} tensors"
              + (f"  (skipped {len(skipped)}: {skipped[:3]})" if skipped else ""))
        if not skipped and "base" in ck:
            print(f"  note: checkpoint base={ck['base']}  current base={args.base}")

    if not args.eval_only:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        it = 0
        for ep in range(args.epochs):
            perm = np.random.permutation(len(trI))
            tot, nb = 0.0, 0
            for b in range(0, len(perm), args.batch):
                idx = perm[b:b + args.batch]
                xi = torch.from_numpy(trI[idx]).to(device)
                yi = torch.from_numpy(trG[idx]).to(device)
                mi = (torch.from_numpy(trM[idx]).to(device) > 0).float()
                pred = model(xi)
                # Supervision over the WHOLE frame. Previously the disc mask
                # zeroed the loss off-limb, so the sky was unconstrained and the
                # model drifted to -0.86 instead of -1.0 -- which brightened the
                # background and made every reconstruction look washed out.
                dm = torch.from_numpy(dmask)[None, None].to(device)
                w = torch.where(mi > 0, args.spot_weight, 1.0)
                w = torch.where(dm > 0, w, args.offdisc_weight)
                # Smooth L1 (Huber): plain L1 has a median-seeking optimum, which
                # for a field that is 99.5% quiet photosphere biases the output
                # toward the background and erases the spots.
                l1 = (w * F.smooth_l1_loss(pred, yi, beta=0.1, reduction="none")).mean()
                lg = grad_loss(pred, yi)
                loss = l1 + 0.5 * lg
                if args.bias_weight > 0:
                    # Match the per-sample mean over the disc. The pixel loss
                    # already penalises deviation, but on a field that is 99.5%
                    # quiet photosphere the optimum of a robust loss sits slightly
                    # brighter than the truth, and that DC offset is what made the
                    # reconstructions look washed out.
                    dm_b = dm.expand_as(pred)
                    pred_mean = (pred * dm_b).sum((1, 2, 3)) / dm_b.sum((1, 2, 3))
                    gt_mean = (yi * dm_b).sum((1, 2, 3)) / dm_b.sum((1, 2, 3))
                    loss = loss + args.bias_weight * (pred_mean - gt_mean).abs().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item(); nb += 1
            sched.step()
            print(f"  epoch {ep + 1:3d}/{args.epochs}  loss={tot / max(1, nb):.5f}")
        torch.save({"model": model.state_dict(), "base": args.base}, args.ckpt)
        print(f"saved {args.ckpt}")

    # ------------------------------------------------------------- evaluate
    # Reload through ``load_any`` so a 3-channel checkpoint (the retained
    # ``out/spot_unet.pt``) can be evaluated by this script too.
    from load_spot_unet import load_any
    model = load_any(args.ckpt, device=device)
    preds = []
    with torch.no_grad():
        for b in range(0, len(vaI), args.batch):
            xi = torch.from_numpy(vaI[b:b + args.batch]).to(device)
            preds.append(model(xi).cpu().numpy()[:, 0])
    P = np.concatenate(preds)

    # Per-window metrics, reusing the project's canonical definitions.
    rows, k = [], 0
    for w in range(len(va_x)):
        t = va_x[w].shape[0]
        g = vaG[k:k + t, 0]; p = P[k:k + t]; k += t
        fr = []
        for f in range(t):
            m = frame_metrics(g[f], p[f])
            if m:
                fr.append(m)
        if not fr:
            continue
        rows.append(dict(
            window=va_names[w],
            contrast=float(np.nanmean([r["contrast"] for r in fr])),
            iou=float(np.mean([r["iou"] for r in fr])),
            localized=float(np.mean([r["localized"] for r in fr])),
            detect=float(np.mean([r["detect"] for r in fr])),
            frame=float(np.append(g, p).std()),
        ))
    if not rows:
        raise SystemExit("no validation frames with a GT spot")

    def agg(key):
        v = [r[key] for r in rows if not np.isnan(r[key])]
        return float(np.mean(v)) if v else float("nan")

    # Global PSNR on the disc for a sanity check.
    psnrs = []
    dm = disc_mask(RES) > 0
    for a, b in zip(vaG[:, 0], P):
        mse = float(((a[dm] - b[dm]) ** 2).mean())
        psnrs.append(10 * np.log10(4.0 / max(mse, 1e-12)))   # data range 2.0

    res = dict(params=n_par, contrast=agg("contrast"), iou=agg("iou"),
               localized=agg("localized"), detect=agg("detect"),
               psnr=float(np.mean(psnrs)), windows=len(rows))
    print()
    print("=" * 74)
    print("SPOT U-NET (option 3, full resolution)")
    print("=" * 74)
    print(f"  windows          : {res['windows']}")
    print(f"  contrast         : {res['contrast']:+.4f}   (GT +0.807, uncond -0.027)")
    print(f"  IoU              : {res['iou']:.4f}   (VAE ceiling 0.77)")
    print(f"  localized        : {res['localized']:.3f}   (uncond 0.102)")
    print(f"  detect           : {res['detect']:.3f}")
    print(f"  PSNR (disc)      : {res['psnr']:.2f} dB")
    with open(args.out, "w") as fh:
        json.dump(dict(summary=res, per_window=rows), fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
