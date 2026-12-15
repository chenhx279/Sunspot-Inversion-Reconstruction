"""Local inference for the delivered spot U-Net (``evaluation/out/spot_unet.pt``).

This is the runnable form of the snippet in ``README.md`` 4.2. It accepts three
kinds of input and always writes the same artefacts:

  1. a dataset window       ``--split validation --window 7``
  2. an explicit spot map   ``--prompt-json prompt.json``  (flux + sunspot groups)
  3. pre-built tokens       ``--tokens-npy tokens.npy [--flux-json flux.json]``

For every window it writes

    <out>/<name>/sample.npz     gt, pred, pred_raw, input_maps, flux, disc
    <out>/<name>/panel.png      GT | prediction | input spot map | overlay
    <out>/<name>/metrics.json   per-frame spot metrics + PSNR

``sample.npz`` deliberately reuses the array names of the diffusion project's
``evaluation/samples/<tag>/<window>/sample.npz`` (written by
``sunspot_Sora/transfer_unpacked/evaluation/collect_samples.py``) so the two
models' samples can be compared side by side.

Two things are easy to get wrong and are handled here:

* the checkpoint has a 3-channel head, so it must be loaded through
  ``load_any`` -- a plain ``load_state_dict`` raises ``size mismatch for
  base_val``. See ``README.md`` 4.1.
* the off-disc sky must be pinned to -1.0 with ``fix_offdisc``, otherwise it
  renders at -0.75 and every panel looks washed out. The metrics are always
  computed on the *raw* prediction, because ``fix_offdisc`` only touches pixels
  outside the disc and therefore cannot change them. See ``README.md`` 6.4.

Usage::

    source env.sh

    # a validation window, all 16 frames
    python evaluation/infer_spot_unet.py --split validation --window 0

    # a window chosen by name, a few frames only, into a custom folder
    python evaluation/infer_spot_unet.py \
        --split validation --window 2023-05-01T120000 \
        --frames 0,4,8,12 --out out_w0

    # an arbitrary spot configuration
    python evaluation/infer_spot_unet.py --prompt-json prompt.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ``train_spot_unet`` resolves origin_opensora itself and works from both the
# handoff bundle layout and the full repository.
from train_spot_unet import (  # noqa: E402
    RES, build_split, disc_mask, make_input,
)
from load_spot_unet import fix_offdisc, load_any  # noqa: E402
from spot_metrics import frame_metrics  # noqa: E402
from opensora.datasets.spot_mask import build_spot_mask  # noqa: E402

#: Reported threshold. Must equal the GT threshold used by the report; -0.98
#: only matches the deepest umbra pixels and makes a working model look dead
#: (README.md 6.1).
GT_THR = -0.60


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    return requested


def infer(maps: np.ndarray, flux: np.ndarray, dmask: np.ndarray,
          model, device: str) -> np.ndarray:
    """Raw prediction for every frame of one window, ``[T, H, W]``."""
    t = maps.shape[0]
    batch = np.stack([make_input(maps, flux, f, dmask) for f in range(t)])
    with torch.no_grad():
        out = model(torch.from_numpy(batch).to(device))
    return out.cpu().numpy()[:, 0]


def window_metrics(gt: np.ndarray, pred: np.ndarray, inner: np.ndarray,
                   thr: float = GT_THR, frame_ids=None) -> list[dict]:
    """Per-frame spot metrics plus disc PSNR, computed on the raw prediction."""
    if frame_ids is None:
        frame_ids = list(range(gt.shape[0]))
    rows = []
    for i, f in enumerate(range(gt.shape[0])):
        m = frame_metrics(gt[f], pred[f], thr=thr)
        mse = float(((gt[f][inner] - pred[f][inner]) ** 2).mean())
        rows.append(dict(
            frame=frame_ids[i],
            has_spot=bool(m),
            iou=(m or {}).get("iou", float("nan")),
            contrast=(m or {}).get("contrast", float("nan")),
            gt_area=(m or {}).get("gt_area", 0.0),
            psnr_disc=10 * np.log10(4.0 / max(mse, 1e-12)),
        ))
    return rows


def save_panel(path, name, gt, pred, maps, inner, thr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = gt.shape[0]
    fig, axes = plt.subplots(n, 4, figsize=(12.6, 2.6 * n))
    if n == 1:
        axes = axes[None]
    for f in range(n):
        g, p = gt[f], pred[f]
        gs = inner & (g <= thr)
        ps = inner & (p <= thr)

        ax = axes[f, 0]
        ax.imshow(g, cmap="gray", vmin=-1, vmax=0.2)
        ax.set_ylabel(f"{name}\nf{f}", fontsize=7.5, ha="right", va="center",
                      rotation=0)
        if f == 0:
            ax.set_title("ground truth", fontsize=9.5)

        ax = axes[f, 1]
        ax.imshow(p, cmap="gray", vmin=-1, vmax=0.2)
        if f == 0:
            ax.set_title("prediction (sky pinned)", fontsize=9.5)

        ax = axes[f, 2]
        ax.imshow(maps[f], cmap="magma")
        if f == 0:
            ax.set_title("input: spot map", fontsize=9.5)

        ax = axes[f, 3]
        ax.imshow(g, cmap="gray", vmin=-1, vmax=0.2)
        ax.imshow(np.where(gs, 1, np.nan), cmap="autumn", alpha=0.7)
        ax.imshow(np.where(ps, 1, np.nan), cmap="cool", alpha=0.5)
        if f == 0:
            ax.set_title(f"truth (orange) vs pred (cyan), thr {thr:+.2f}",
                         fontsize=9.5)

        for a in axes[f]:
            a.set_xticks([])
            a.set_yticks([])

    fig.suptitle(f"Local inference — {name}   ({n} frame{'s' if n > 1 else ''}, "
                 f"threshold {thr:+.2f})", fontsize=10.5, y=0.998)
    fig.tight_layout(rect=[0.02, 0, 1, 0.975])
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_prompt_panel(path, name, pred, maps, inner, thr):
    """Panel for prompt mode, where there is no ground truth to compare against."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = pred.shape[0]
    fig, axes = plt.subplots(n, 3, figsize=(9.4, 2.6 * n))
    if n == 1:
        axes = axes[None]
    for f in range(n):
        ps = inner & (pred[f] <= thr)

        ax = axes[f, 0]
        ax.imshow(pred[f], cmap="gray", vmin=-1, vmax=0.2)
        ax.set_ylabel(f"f{f}", fontsize=8, ha="right", va="center", rotation=0)
        if f == 0:
            ax.set_title("prediction (sky pinned)", fontsize=9.5)

        ax = axes[f, 1]
        ax.imshow(maps[f], cmap="magma")
        if f == 0:
            ax.set_title("input: spot map", fontsize=9.5)

        ax = axes[f, 2]
        ax.imshow(pred[f], cmap="gray", vmin=-1, vmax=0.2)
        ax.imshow(np.where(ps, 1, np.nan), cmap="cool", alpha=0.6)
        if f == 0:
            ax.set_title(f"predicted spots @ {thr:+.2f}  ({int(ps.sum())} px)",
                         fontsize=9.5)

        for a in axes[f]:
            a.set_xticks([])
            a.set_yticks([])

    fig.suptitle(f"Local inference — {name}   (synthetic input, "
                 f"threshold {thr:+.2f})", fontsize=10.5, y=0.998)
    fig.tight_layout(rect=[0.02, 0, 1, 0.975])
    fig.savefig(path, dpi=170)
    plt.close(fig)



def write_window(out_root, name, gt, pred_raw, pred, maps, flux, dmask,
                 inner, thr, device, params, frame_ids=None):
    folder = os.path.join(out_root, name)
    os.makedirs(folder, exist_ok=True)

    arrays = dict(
        pred=pred.astype(np.float32),
        pred_raw=pred_raw.astype(np.float32),
        input_maps=maps.astype(np.float32),
        flux=flux.astype(np.float32),
        disc=dmask.astype(np.float32),
    )
    if gt is not None:
        arrays["gt"] = gt.astype(np.float32)
    np.savez_compressed(os.path.join(folder, "sample.npz"), **arrays)

    rows = (window_metrics(gt, pred_raw, inner, thr, frame_ids)
            if gt is not None else [])
    summary = dict(
        window=name,
        device=device,
        checkpoint=params["ckpt"],
        mask_scale=params["mask_scale"],
        threshold=thr,
        frames=list(range(maps.shape[0])) if frame_ids is None else frame_ids,
        frames_with_gt_spot=sum(r["has_spot"] for r in rows),
        params=params.get("prompt"),
        metrics=rows,
    )
    with open(os.path.join(folder, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    if gt is not None:
        save_panel(os.path.join(folder, "panel.png"), name, gt, pred, maps,
                   inner, thr)
    else:
        save_prompt_panel(os.path.join(folder, "panel.png"), name, pred, maps,
                          inner, thr)
    return folder, summary


def load_prompt(path):
    """Read ``{"flux": [16 floats], "groups": [[lon, lat, area], ...]}``.

    ``tokens`` may be given instead of ``groups``: either ``[16][46]`` or a flat
    ``752``-element condition vector. Groups are written in token space, i.e.
    ``lon``/``lat`` normalised to [-1, 1] and ``area`` as ``sqrt(A)/sqrt(p99)``
    (the same units as ``spot_params_tokens.csv``).

    ``n_groups`` is optional and only stored in token slot 0. ``build_spot_mask``
    never reads it -- it keys occupancy off ``area > 0`` -- so the U-Net output is
    unaffected by it; it exists only so the same prompt file stays usable if it is
    later replayed through the diffusion model.
    """
    with open(path, "r", encoding="utf-8") as fh:
        spec = json.load(fh)

    flux = np.asarray(spec.get("flux", [0.0] * 16), dtype=np.float32).reshape(-1)
    if flux.size != 16:
        raise SystemExit(f"{path}: 'flux' must have 16 values, got {flux.size}")

    if "tokens" in spec:
        tok = np.asarray(spec["tokens"], dtype=np.float32)
        if tok.size == 752:                 # flux block + spot block
            tok = tok[16:]
        tok = tok.reshape(16, 46)
    else:
        groups = spec.get("groups", [])
        row = np.zeros(46, dtype=np.float32)
        row[0] = float(spec.get("n_groups", 0.0))
        for g, (lon, lat, area) in enumerate(groups[:15]):
            row[1 + 3 * g + 0] = float(lon)
            row[1 + 3 * g + 1] = float(lat)
            row[1 + 3 * g + 2] = float(area)
        tok = np.repeat(row[None], 16, axis=0)
    return flux, tok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=os.path.join(HERE, "out", "spot_unet.pt"))
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--split", default="validation", choices=("validation", "training"))
    ap.add_argument("--window", default="",
                    help="index into the split, or the window directory name")
    ap.add_argument("--frames", default="all",
                    help="'all' or a comma separated list, e.g. 0,4,8,12")
    ap.add_argument("--prompt-json", default="",
                    help="infer on an explicit spot configuration instead of a window")
    ap.add_argument("--tokens-npy", default="",
                    help="(16,46) or (752,) spot tokens; needs --flux-json or --flux")
    ap.add_argument("--flux-json", default="",
                    help="JSON with a 16-element 'flux' list, for --tokens-npy mode")
    ap.add_argument("--flux", default="",
                    help="comma separated 16 flux values, for --tokens-npy mode")
    ap.add_argument("--prompt-name", default="prompt")
    ap.add_argument("--mask-scale", type=float, default=1.0,
                    help="must match the value the checkpoint was trained with")
    ap.add_argument("--thr", type=float, default=GT_THR,
                    help="spot threshold; apply the SAME value to GT and prediction")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "local_inference_out"))
    args = ap.parse_args()

    device = resolve_device(args.device)
    args.out = os.path.abspath(args.out)
    dmask = disc_mask(RES)
    inner, outer = dmask > 0, dmask == 0

    model = load_any(args.ckpt, device=device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"loaded {os.path.abspath(args.ckpt)}")
    print(f"  params {n_par:,}   device {device}   mask_scale {args.mask_scale}")
    print(f"  threshold {args.thr:+.2f}   disc pixels {int(inner.sum())}")

    params = dict(ckpt=os.path.abspath(args.ckpt), mask_scale=args.mask_scale)

    # ------------------------------------------------------------------ inputs
    if args.prompt_json:
        flux, tokens = load_prompt(args.prompt_json)
        maps = build_spot_mask(tokens, 16, grid=RES, gain=1.0,
                               area_scale=args.mask_scale)
        maps = maps / (maps.max() + 1e-6)
        gt = None
        name = args.prompt_name
        print(f"\nprompt: {args.prompt_json}")
        print(f"  groups {int(np.count_nonzero(tokens[0, 1:]))//3}   "
              f"mask non-zero cells {int((maps > 0).any(0).sum())}   "
              f"flux mean {flux.mean():+.4f}")
        params["prompt"] = dict(flux=flux.tolist(), tokens=tokens.tolist())

    elif args.tokens_npy:
        tokens = np.load(args.tokens_npy).astype(np.float32).reshape(-1)
        if tokens.size == 752:
            tokens = tokens[16:]
        tokens = tokens.reshape(16, 46)
        if args.flux_json:
            _, flux = load_prompt(args.flux_json)
        elif args.flux:
            flux = np.asarray([float(v) for v in args.flux.split(",")],
                              dtype=np.float32)
        else:
            raise SystemExit("--tokens-npy needs --flux-json or --flux")
        if flux.size != 16:
            raise SystemExit(f"flux must have 16 values, got {flux.size}")
        maps = build_spot_mask(tokens, 16, grid=RES, gain=1.0,
                               area_scale=args.mask_scale)
        maps = maps / (maps.max() + 1e-6)
        gt = None
        name = args.prompt_name
        print(f"\ntokens: {args.tokens_npy}")
        params["prompt"] = dict(flux=flux.tolist(), tokens=tokens.tolist())

    else:
        root = os.environ.get("SUNSPOT_DATA_ROOT", "")
        spot_csv = os.environ.get("SUNSPOT_SPOT_CSV", "")
        if not root:
            raise SystemExit("SUNSPOT_DATA_ROOT is not set; run `source env.sh` first")
        if args.window == "":
            raise SystemExit("give --window, or --prompt-json, or --tokens-npy")
        print(f"\ndata: {root}  split={args.split}")
        X, F, Y, names = build_split(root, args.split, spot_csv, 16, RES,
                                     mask_scale=args.mask_scale)
        if args.window.lstrip("-").isdigit():
            k = int(args.window)
            if not -len(names) <= k < len(names):
                raise SystemExit(f"--window {k} out of range: 0..{len(names) - 1}")
        else:
            if args.window not in names:
                near = [n for n in names if args.window[:10] in n][:5]
                raise SystemExit(f"no window named {args.window!r}; "
                                 f"similar: {near or names[:3]}")
            k = names.index(args.window)
        maps, flux, gt = X[k], F[k], Y[k]
        name = names[k]
        params["prompt"] = None
        print(f"  window {k} = {name}   frames {maps.shape[0]}")

    # --------------------------------------------------------------- inference
    pred_raw = infer(maps, flux, dmask, model, device)
    pred = np.stack([fix_offdisc(p, outer, -1.0) for p in pred_raw])

    if args.frames != "all":
        keep = [int(v) for v in args.frames.split(",") if v.strip() != ""]
        bad = [f for f in keep if not 0 <= f < maps.shape[0]]
        if bad:
            raise SystemExit(f"--frames {bad} out of range 0..{maps.shape[0] - 1}")
        print(f"  keeping frames {keep}")
        frame_ids = list(keep)
        maps = maps[keep]
        pred, pred_raw = pred[keep], pred_raw[keep]
        gt = None if gt is None else gt[keep]
        name = f"{name}_f{'-'.join(str(f) for f in keep)}"
    else:
        frame_ids = list(range(maps.shape[0]))
    flux_kept = flux

    # ------------------------------------------------------------------ report
    if gt is not None:
        rows = window_metrics(gt, pred_raw, inner, args.thr, frame_ids)
        hit = [r for r in rows if r["has_spot"]]
        print(f"\n{len(rows)} frame(s), {len(hit)} with a GT spot at {args.thr:+.2f}")
        print(f"{'frame':>6}{'GT px':>8}{'IoU':>8}{'contrast':>10}{'PSNR':>9}")
        for r in rows:
            print(f"{r['frame']:>6}{r['gt_area']:>8.0f}{r['iou']:>8.3f}"
                  f"{r['contrast']:>+10.3f}{r['psnr_disc']:>9.2f}")
        if hit:
            print(f"\nmean over spot frames: IoU {np.mean([r['iou'] for r in hit]):.3f}"
                  f"   contrast {np.nanmean([r['contrast'] for r in hit]):+.3f}")
        all_psnr = [r["psnr_disc"] for r in rows]
        print(f"mean disc PSNR: {np.mean(all_psnr):.2f} dB")
    else:
        print("\nno ground truth (synthetic input) — prediction-only statistics")
        print(f"{'frame':>6}{'spot px':>9}{'depth':>9}{'disc mean':>11}")
        for i in range(pred_raw.shape[0]):
            ps = inner & (pred_raw[i] <= args.thr)
            depth = float(pred_raw[i][ps].mean()) if ps.any() else float("nan")
            print(f"{frame_ids[i]:>6}{int(ps.sum()):>9}{depth:>+9.3f}"
                  f"{float(pred_raw[i][inner].mean()):>+11.4f}")

    raw_sky = float(pred_raw[:, outer].mean())
    print(f"\nsky before fix: {raw_sky:+.3f}   after fix: "
          f"{float(pred[:, outer].mean()):+.3f}   (truth -1.000)")
    print(f"disc mean: pred {float(pred_raw[:, inner].mean()):+.4f}"
          + (f"   truth {float(gt[:, inner].mean()):+.4f}" if gt is not None else ""))

    folder, summary = write_window(args.out, name, gt, pred_raw, pred, maps,
                                   flux_kept, dmask, inner, args.thr, device,
                                   params, frame_ids)
    print(f"\nwrote {folder}")
    for f in ("sample.npz", "metrics.json", "panel.png"):
        p = os.path.join(folder, f)
        if os.path.exists(p):
            print(f"  {f:14s} {os.path.getsize(p) / 1024:9.1f} KB")


if __name__ == "__main__":
    main()
