# -*- coding: utf-8 -*-
"""Train the pixel-space DDPM (step 4 of the fix plan).

Same data pipeline, same conditioning, same evaluator as the U-Net variants, so
the comparison is architectural and nothing else.

Model selection is by held-out ``iou_best`` after DDIM sampling, not by the
training loss: a better ``v``-MSE does not imply darker spots.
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
import ddpm_spot as D
import ddpm_metrics as M
import eval_variants


def evaluate(model, split, device, thr, ab, steps, limit) -> dict:
    model.eval()
    out = eval_variants.score_windows(
        eval_variants.ddpm_predictor(model, ab, steps=steps),
        split, device, thr, limit)
    model.train()
    return out


def run(args) -> dict:
    P.ensure_dirs()
    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) \
        else ("cpu" if args.device == "cpu" else "cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    aug = dict(on=bool(args.augment), shift=args.aug_shift,
               scale=args.aug_scale, drop=args.aug_drop)
    tr = data_v2.Split("training", augment=aug, seed=args.seed)
    va = data_v2.Split("validation")

    model = D.DDPMUNet(cin=6, base=args.base).to(dev)
    ab = D.cosine_schedule(D.T_STEPS).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    tag = args.tag or "ddpm"
    ckpt = os.path.join(P.OUT_DIR, f"{tag}.pt")
    print(f"[{tag}] params {n_par/1e6:.2f} M  device {dev}  T={D.T_STEPS}  "
          f"augment={bool(args.augment)}  ddim={args.ddim_steps}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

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
            x0 = torch.from_numpy(b["y"]).to(dev)
            cond_x = torch.from_numpy(b["x"]).to(dev)
            cond_f = torch.from_numpy(b["wflux"]).to(dev)
            bs = x0.shape[0]

            t = torch.randint(0, D.T_STEPS, (bs,), device=dev)
            eps = torch.randn_like(x0)
            noisy, _ = D.q_sample(x0, t, eps, ab)
            target, _ = D.v_target(x0, t, eps, ab)

            pred = model(D.make_input(cond_x, noisy), t, cond_f)
            loss = F.mse_loss(pred, target)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            nb += 1
        sched.step()

        line = (f"  ep {ep + 1:3d}/{args.epochs}  v-mse {tot / max(1, nb):.5f}"
                f"  {time.time() - t0:.1f}s")
        if (ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs:
            ev = evaluate(model, va, dev, args.thr, ab, args.ddim_steps,
                          args.eval_limit)
            sm = ev["summary"]
            ib = sm["iou_best"] or 0.0
            line += (f"  | val iou_best {ib:.4f}"
                     f"  contrast* {_f(sm['contrast_matched'])}"
                     f"  pred_px {_f(sm['pred_px'], 1)}")
            hist.append(dict(epoch=ep + 1, **{k: sm[k] for k in
                                              ("iou_best", "contrast_matched",
                                               "iou", "pred_px", "gt_px",
                                               "corr_flat", "psnr")}))
            if ib > best["iou_best"]:
                best = dict(iou_best=ib, epoch=ep + 1, summary=sm)
                D.save(ckpt, model, dict(tag=tag, args=vars(args)))
                line += "  *"
        print(line, flush=True)

    D.save(os.path.join(P.OUT_DIR, f"{tag}_last.pt"), model,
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--tag", default="ddpm")
    ap.add_argument("--windows", type=int, default=0)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--aug-shift", type=float, default=0.0)
    ap.add_argument("--aug-scale", type=float, default=2.0)
    ap.add_argument("--aug-drop", type=float, default=0.0)
    ap.add_argument("--thr", type=float, default=M.SPOT_THR)
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-limit", type=int, default=24)
    args = ap.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
