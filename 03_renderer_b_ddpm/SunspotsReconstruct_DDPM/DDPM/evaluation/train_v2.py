# -*- coding: utf-8 -*-
"""Train the U-Net variants for steps 1-3 of the fix plan.

One trainer, three independent switches, so each step can be attributed:

``--augment``   step 1: re-rasterise the spot tokens with a per-epoch jitter
                (position, area, one group dropped).  Attacks the memorisation
                measured as ``iou_best`` 0.093 on training windows vs 0.029 on
                held-out windows that contain *larger* spots.
``--film``      step 2: per-frame brightness in channel 4 plus a FiLM route from
                the whole 16-point light curve into every block.  The baseline
                writes ``flux.mean()`` into that channel, discarding the rise and
                fall of the curve.
``--depth``     step 3: an explicit "reach the ground-truth depth" penalty on GT
                spot pixels.  ``SmoothL1`` on a field that is 99.5 % quiet
                photosphere has its optimum at the conditional median, so the
                deepest prediction is -0.40 against a -0.60 threshold.

Checkpoint selection is by held-out ``iou_best``, the rim-free metric that
survives the limb-ring artefact described in ``ddpm_metrics``.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import data_v2
import ddpm_paths as P
import ddpm_metrics as M
import spot_unet_v2 as U2


# --------------------------------------------------------------------- loss
def grad_loss(pred, gt):
    px = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    gx = gt[:, :, :, 1:] - gt[:, :, :, :-1]
    py = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    gy = gt[:, :, 1:, :] - gt[:, :, :-1, :]
    return (px - gx).abs().mean() + (py - gy).abs().mean()


def depth_term(pred, gt, disc_inner_eroded: torch.Tensor, thr: float,
               margin: float) -> torch.Tensor:
    """Penalise a prediction that is *brighter* than the truth inside a spot.

    One-sided on purpose: the measured failure is under-darkening (deepest
    prediction -0.40 vs a -0.60 threshold), never an over-dark rim.  Squaring the
    positive gap makes the gradient grow with the shortfall, so a half-shaded spot
    pulls harder than a nearly-correct one -- which a robust L1 does not do.
    """
    spot = (gt <= thr) & disc_inner_eroded
    if not bool(spot.any()):
        return pred.sum() * 0.0
    gap = F.relu(pred - (gt + margin))
    return (gap * gap)[spot].mean()


# ---------------------------------------------------------------------- eval
def evaluate(model, split: data_v2.Split, device: str, thr: float,
             batch: int = 16, limit: int = 0) -> dict:
    """Per-window rim-free metrics, via the shared evaluator."""
    import eval_variants

    model.eval()
    out = eval_variants.score_windows(eval_variants.unet_predictor(model),
                                      split, device, thr, limit)
    model.train()
    return out


# -------------------------------------------------------------------- train
def run(args) -> dict:
    P.ensure_dirs()
    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) \
        else ("cuda" if args.device == "cuda" else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    aug = dict(on=bool(args.augment), shift=args.aug_shift,
               scale=args.aug_scale, drop=args.aug_drop)
    tr = data_v2.Split("training", augment=aug, seed=args.seed)
    va = data_v2.Split("validation")

    model = U2.SpotUNetV2(cin=5, base=args.base, film=bool(args.film)).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    tag = args.tag or _tag(args)
    ckpt = os.path.join(P.OUT_DIR, f"{tag}.pt")
    print(f"[{tag}] params {n_par/1e6:.2f} M  device {dev}  "
          f"augment={bool(args.augment)} film={bool(args.film)} "
          f"depth={args.depth_weight:g}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    disc = torch.from_numpy(tr.disc).to(dev)[None, None]
    inner_er = torch.from_numpy(M.SpotScorer(tr.res).inner_eroded).to(dev)[None, None]

    best = dict(iou_best=-1.0, epoch=-1, summary=None)
    hist = []
    for ep in range(args.epochs):
        t0 = time.time()
        tr.start_epoch(ep)
        order = tr.order(rng)
        if args.windows:
            keep = set(rng.choice(tr.n_win, size=min(args.windows, tr.n_win),
                                  replace=False).tolist())
            order = np.array([i for i in order if int(i) // tr.t in keep])
        tot, nb = 0.0, 0
        for s in range(0, order.size, args.batch):
            b = tr.batch(order[s:s + args.batch])
            x = torch.from_numpy(b["x"]).to(dev)
            y = torch.from_numpy(b["y"]).to(dev)
            spot = torch.from_numpy(b["spot"]).to(dev) > 0
            cond = torch.from_numpy(b["wflux"]).to(dev)

            pred = model(x, cond)
            w = torch.where(spot, args.spot_weight, 1.0)
            w = torch.where(disc > 0, w, args.offdisc_weight)
            loss = (w * F.smooth_l1_loss(pred, y, beta=0.1, reduction="none")).mean()
            loss = loss + 0.5 * grad_loss(pred, y)
            if args.bias_weight > 0:
                db = disc.expand_as(pred)
                loss = loss + args.bias_weight * (
                    ((pred * db).sum((1, 2, 3)) / db.sum((1, 2, 3)))
                    - ((y * db).sum((1, 2, 3)) / db.sum((1, 2, 3)))).abs().mean()
            if args.depth_weight > 0:
                loss = loss + args.depth_weight * depth_term(
                    pred, y, inner_er > 0, args.depth_thr, args.depth_margin)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            nb += 1
        sched.step()

        line = (f"  ep {ep + 1:3d}/{args.epochs}  loss {tot / max(1, nb):.5f}"
                f"  {time.time() - t0:.1f}s")
        if (ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs:
            ev = evaluate(model, va, dev, args.thr, limit=args.eval_limit)
            s = ev["summary"]
            ib = s["iou_best"] or 0.0
            line += (f"  | val iou_best {ib:.4f}  contrast* {_f(s['contrast_matched'])}"
                     f"  pred_px {_f(s['pred_px'], 1)}")
            hist.append(dict(epoch=ep + 1, **{k: s[k] for k in
                                              ("iou_best", "contrast_matched",
                                               "iou", "pred_px", "gt_px",
                                               "corr_flat", "psnr")}))
            if ib > best["iou_best"]:
                best = dict(iou_best=ib, epoch=ep + 1, summary=s)
                U2.save(ckpt, model, dict(tag=tag, args=vars(args)))
                line += "  *"
        print(line, flush=True)

    U2.save(os.path.join(P.OUT_DIR, f"{tag}_last.pt"), model,
            dict(tag=tag, args=vars(args)))
    result = dict(tag=tag, args=vars(args), params=n_par,
                  best_epoch=best["epoch"], best_iou_best=best["iou_best"],
                  best_summary=best["summary"], history=hist,
                  checkpoint=ckpt if best["epoch"] > 0 else "")
    with open(os.path.join(P.DATA_DIR, f"{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"[{tag}] best ep {best['epoch']}  iou_best {best['iou_best']:.4f}"
          f"  -> {ckpt}")
    return result


def _f(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def _tag(a) -> str:
    bits = []
    if a.augment:
        bits.append("aug")
    if a.film:
        bits.append("film")
    if a.depth_weight > 0:
        bits.append("depth")
    return "v2_" + ("_".join(bits) if bits else "plain")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--windows", type=int, default=0,
                    help="train on a random subset of this many windows (smoke runs)")

    ap.add_argument("--augment", action="store_true", help="step 1")
    ap.add_argument("--aug-shift", type=float, default=0.0)
    ap.add_argument("--aug-scale", type=float, default=2.0)
    ap.add_argument("--aug-drop", type=float, default=0.0)

    ap.add_argument("--film", action="store_true", help="step 2")
    ap.add_argument("--spot-weight", type=float, default=20.0)
    ap.add_argument("--offdisc-weight", type=float, default=2.0)
    ap.add_argument("--bias-weight", type=float, default=0.0)

    ap.add_argument("--depth-weight", type=float, default=0.0, help="step 3")
    ap.add_argument("--depth-thr", type=float, default=M.SPOT_THR)
    ap.add_argument("--depth-margin", type=float, default=0.05)

    ap.add_argument("--thr", type=float, default=M.SPOT_THR)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-limit", type=int, default=0)
    args = ap.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
