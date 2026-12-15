# -*- coding: utf-8 -*-
"""Which knob makes the U-Net *see* a sunspot?  A one-variable-at-a-time sweep.

The end-to-end chain produces ``pred_px == 0`` on 14 of the 15 rising-limb
windows, i.e. the renderer never crosses ``SPOT_THR`` anywhere but the limb ring.
This script asks which adjustment fixes that, and it deliberately measures the
question with the rim-free metrics (``sr_unet.SpotRenderer.frame_spots``) rather
than with ``frame_metrics``, whose IoU is dominated by the limb ring.

Four knobs are available without touching the trained weights:

``mask_scale``
    ``build_spot_mask(area_scale=...)``.  The rasterised Gaussian gets
    ``sigma ~ sqrt(area_scale)``, so this widens the input blob.  The checkpoint
    was trained at 1.0, so anything else is a distribution shift -- but it is the
    only knob that changes how *big a signal* reaches the network.
``gain``
    **Provably a no-op here.**  ``build_spot_mask`` returns ``out * gain`` and
    ``SpotRenderer.build_mask`` then divides by ``max()``, so the two cancel
    exactly.  It is listed only so nobody tries it again.
``thr``
    Only relabels the prediction; ``iou_best`` already searches the prediction's
    own percentiles, so if ``iou_best`` is 0 no threshold can help.
``stretch``
    Post-hoc amplification of the residual, ``m + k*(pred - m)``.  This raises
    the spot depth linearly, but ``iou_best`` is scale-equivariant, so it cannot
    change *where* the spots are.  The sweep makes that separation explicit
    instead of guessing.

Two token sources are scored side by side, exactly as in ``oracle_check``:

``oracle``  detected sunspot groups from ``spot_params_tokens.csv`` (the best
            mask the U-Net can ever receive);
``pinn``    what the light curve actually produced.

If the two behave the same at every ``mask_scale``, the bottleneck is the
renderer, not the inversion.

Usage::

    python -m SunspotsReconstruct.sens_sweep --set figures15_rising --device cpu
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import sr_config, sr_paths, sr_report


def _windows_from_summary(path: str) -> list[str]:
    """Window names out of a ``viz_30`` ``summary*.json``."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    rows = data["windows"] if isinstance(data, dict) else data
    return [r["window"] for r in rows]


def _oracle_tokens(stem, timestamps, csv_path):
    from opensora.datasets.spot_condition import SpotTokenTable

    table = SpotTokenTable(csv_path)
    flat = np.asarray(table.sequence(timestamps), dtype=np.float32).reshape(-1)
    return flat.reshape(len(timestamps), -1)


def _score(renderer, gt, pred_raw, thr) -> dict:
    """Score one window on the frame with the most rim-free GT spot."""
    f = int(np.argmax([int(renderer.spots(gt[i], thr).sum())
                       for i in range(gt.shape[0])]))
    fr = dict(renderer.frame_spots(gt[f], pred_raw[f], thr))
    fr["frame"] = f
    fr["pred_min_inner"] = float(
        np.asarray(pred_raw[f])[renderer.inner_eroded].min())
    # GT-spot pixels that receive *any* darkening, at a threshold 4x shallower
    # than SPOT_THR: separates "barely responding" from "not responding".
    g = renderer.spots(gt[f], thr)
    fr["gt_px_shallow"] = int(
        (np.asarray(pred_raw[f])[g] <= -0.15).sum()) if g.any() else 0
    mse = float(((gt[f][renderer.inner] - pred_raw[f][renderer.inner]) ** 2).mean())
    fr["psnr"] = 10 * np.log10(4.0 / max(mse, 1e-12))
    return fr


def _stretch(pred, mask, k):
    """Amplify the residual around the disc median, frame by frame."""
    arr = np.asarray(pred)
    if k == 1.0:
        return arr
    if arr.ndim == 2:
        m = float(np.median(arr[mask]))
        return m + k * (arr - m)
    med = np.array([float(np.median(f[mask])) for f in arr]).reshape(-1, 1, 1)
    return med + k * (arr - med)


def _render(renderer, tokens, z, scale, norm):
    """Mask -> prediction, with the map normalisation exposed as a knob.

    ``norm="window"`` is what the trainer and ``SpotRenderer.build_mask`` do:
    divide by the max over the whole (T, H, W) window.  That is a per-window gain
    stage, so a window containing one huge group compresses every other group in
    the same window.  ``norm="frame"`` divides each frame by its own max and
    ``norm="none"`` leaves ``build_spot_mask``'s raw output untouched, so the
    amplitude keeps the token's own ``sqrt(A)/sqrt(p99)`` scale.
    """
    import torch

    renderer.mask_scale = scale
    maps = renderer._build_spot_mask(
        np.asarray(tokens, np.float32), int(np.asarray(tokens).shape[0]),
        grid=renderer.T.RES, gain=1.0, area_scale=scale)
    if norm == "window":
        maps = maps / (maps.max() + 1e-6)
    elif norm == "frame":
        mx = maps.reshape(maps.shape[0], -1).max(1).reshape(-1, 1, 1)
        maps = maps / (mx + 1e-6)
    elif norm != "none":
        raise SystemExit(f"unknown --norms value {norm!r}")
    batch = np.stack([renderer.T.make_input(maps, z, f, renderer.disc)
                      for f in range(maps.shape[0])])
    with torch.no_grad():
        raw = renderer.model(torch.from_numpy(batch).to(renderer.device))
    return raw.cpu().numpy()[:, 0], int((maps > 0).any(0).sum())


def _agg(rows: list[dict]) -> dict:
    def m(key, nd=3):
        v = [r[key] for r in rows
             if r.get(key) is not None and np.isfinite(r[key])]
        return float(np.mean(v)) if v else None

    return dict(n=len(rows),
                hit=sum(1 for r in rows if r["pred_px"] > 0),
                pred_px=m("pred_px", 2), pred_min_inner=m("pred_min_inner"),
                gt_px_shallow=m("gt_px_shallow", 2),
                contrast_matched=m("contrast_matched"), iou=m("iou"),
                iou_best=m("iou_best"), corr_flat=m("corr_flat"),
                psnr=m("psnr", 2))


def _v(v, nd=3, sign="+") -> str:
    return "n/a" if v is None else f"{v:{sign}.{nd}f}"


def _print_scale(sources, scales, norms, by_key, thr) -> dict:
    print()
    print("=" * 96)
    print(f"mask_scale / normalisation sweep  (thr {thr:+.2f}, rim-free disc)")
    print("=" * 96)
    print(f"{'source':>8}{'scale':>7}{'norm':>8}{'pred_px':>9}{'win>0':>7}"
          f"{'min_inner':>11}{'gt<-.15':>9}{'contrast*':>11}{'IoU*':>8}"
          f"{'IoU*best':>10}{'corr*':>8}{'PSNR':>8}")
    table = {}
    for s in sources:
        for sc in scales:
            for nm in norms:
                row = _agg(by_key[(s, sc, nm)])
                table[f"{s}|{sc:g}|{nm}"] = row
                print(f"{s:>8}{sc:>7g}{nm:>8}{_v(row['pred_px'], 2):>9}"
                      f"{row['hit']:>4}/{row['n']:<2}"
                      f"{_v(row['pred_min_inner']):>11}"
                      f"{_v(row['gt_px_shallow'], 2):>9}"
                      f"{_v(row['contrast_matched']):>11}{_v(row['iou'], 3):>8}"
                      f"{_v(row['iou_best'], 3):>10}{_v(row['corr_flat']):>8}"
                      f"{_v(row['psnr'], 2, ''):>8}")
    print("=" * 96)
    print(f"min_inner = deepest value anywhere on the rim-free disc (SPOT_THR "
          f"{thr:+.2f}).")
    print("win>0     = windows with at least one predicted spot pixel.")
    print("gt<-.15   = mean count of GT-spot pixels receiving even a shallow "
          "darkening.")
    print("IoU*best  = per-frame self-selected threshold; scale-equivariant, so it "
          "measures placement, not depth.")
    return table


def _print_stretch(amp_rows, stretch) -> dict:
    print()
    print("=" * 96)
    print("post-hoc residual stretch   m + k*(p - m)   (mask_scale 1, pinn tokens)")
    print("=" * 96)
    print(f"{'k':>6}{'pred_px':>9}{'min_inner':>11}{'gt<-.15':>9}"
          f"{'contrast*':>11}{'IoU*':>8}{'IoU*best':>10}{'corr*':>8}")
    table = {}
    for k in stretch:
        row = _agg(amp_rows[k])
        table[f"{k:g}"] = row
        print(f"{k:>6g}{_v(row['pred_px'], 2):>9}{_v(row['pred_min_inner']):>11}"
              f"{_v(row['gt_px_shallow'], 2):>9}"
              f"{_v(row['contrast_matched']):>11}{_v(row['iou'], 3):>8}"
              f"{_v(row['iou_best'], 3):>10}{_v(row['corr_flat']):>8}")
    print("=" * 96)
    print("k>1 multiplies the depth but cannot move the spots: contrast* grows "
          "roughly linearly while IoU*/IoU*best stay put.")
    return table


def _figure(cases, path, thr, scales):
    """Grid: one row per window, one column per ``mask_scale``.

    Deliberately puts the honest numbers in each title, because the point of the
    figure is that ``pred_px`` grows while ``IoU*``/``iou_best`` do not: the extra
    dark pixels are not on the spot.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = len(cases)
    fig, axes = plt.subplots(n, len(scales) + 1,
                             figsize=(2.35 * (len(scales) + 1), 2.35 * n))
    if n == 1:
        axes = axes[None]
    for i, c in enumerate(cases):
        ax = axes[i, 0]
        ax.imshow(c["gt"], cmap="gray", vmin=-1, vmax=0.2)
        ax.set_ylabel(f"{c['window']}\nf{c['frame']}", fontsize=7, rotation=0,
                      ha="right", va="center")
        if i == 0:
            ax.set_title("ground truth", fontsize=9)
        ax.text(0.03, 0.03, f"GT {c['gt_px']} px", transform=ax.transAxes,
                fontsize=6.5, color="#ffd400")
        for j, sc in enumerate(scales):
            ax = axes[i, j + 1]
            ax.imshow(c["pred"][sc], cmap="gray", vmin=-1, vmax=0.2)
            m = c["metrics"][sc]
            ib = m["iou_best"] or 0.0
            iou = m["iou"] or 0.0
            ax.set_title(f"mask_scale {sc:g}   pred {m['pred_px']} px\n"
                         f"IoU* {iou:.3f}   IoU*best {ib:.3f}", fontsize=7)
        for a in axes[i]:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"Sensitivity knob: larger mask_scale darkens more pixels but "
                 f"does not move them onto the spot (thr {thr:+.2f}, rim-free)",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", default="figures15_rising",
                    help="folder under out/ holding a summary*.json")
    ap.add_argument("--summary", default="", help="explicit summary json")
    ap.add_argument("--split", default="validation",
                    help="only used when no summary json is found")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--scales", default="1,2,4,7,10")
    ap.add_argument("--norms", default="window",
                    help="mask normalisation: window (as trained), frame, none")
    ap.add_argument("--stretch", default="2,4,8")
    ap.add_argument("--sources", default="oracle,pinn")
    ap.add_argument("--thr", type=float, default=sr_config.SPOT_THR)
    ap.add_argument("--preset", default=sr_config.DEFAULT_PRESET)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--spot-csv", default=sr_config.UNET_SPOT_CSV)
    ap.add_argument("--refine-epochs", type=int, default=sr_config.PINN_REFINE_EPOCHS)
    ap.add_argument("--out", default="out/sens_sweep.json")
    ap.add_argument("--figure", default="",
                    help="optional path for a per-window ablation grid")
    ap.add_argument("--figure-scales", default="1,4,10")
    ap.add_argument("--figure-windows", type=int, default=5,
                    help="how many windows to draw into --figure")
    args = ap.parse_args(argv)

    sr_paths.setup()
    from . import sr_pinn, sr_unet, sr_window

    here = os.path.dirname(os.path.abspath(__file__))
    summary = args.summary or os.path.join(here, "out", args.set, "summary15.json")
    if not os.path.exists(summary):
        summary = os.path.join(here, "out", args.set, "summary30.json")
    root = sr_config.resolve_data_root(args.preset)
    if os.path.exists(summary):
        stems = _windows_from_summary(summary)
        print(f"windows: {len(stems)} from {summary}")
    else:
        stems = sr_window.list_windows(root, args.split)
        print(f"windows: {len(stems)} from the {args.split} split")
    if args.limit:
        stems = stems[:args.limit]

    scales = [float(v) for v in args.scales.split(",") if v.strip()]
    stretch = [float(v) for v in args.stretch.split(",") if v.strip()]
    norms = [n.strip() for n in args.norms.split(",") if n.strip()]
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]

    pinn = sr_pinn.PinnInverter(refine_epochs=args.refine_epochs, device=args.device)
    renderer = sr_unet.SpotRenderer(device=args.device, mask_scale=1.0)
    print(f"device {renderer.device}   thr {args.thr:+.2f}   "
          f"checkpoint {os.path.basename(renderer.ckpt)}")

    def stem_path(stem: str) -> str | None:
        """A summary mixes splits, so look the window up rather than assume one."""
        for split in (args.split, "training", "validation"):
            p = os.path.join(root, split, "brightness", "L16-S8", stem + ".npz")
            if os.path.exists(p):
                return p
        return None

    collected = {(s, sc, nm): [] for s in sources for sc in scales
                 for nm in norms}
    amp_rows = {k: [] for k in stretch}
    fig_scales = [float(v) for v in args.figure_scales.split(",") if v.strip()]
    fig_cases = []
    for i, stem in enumerate(stems):
        path = stem_path(stem)
        if path is None:
            print(f"[{i + 1}/{len(stems)}] {stem}: no npz, skipped")
            continue
        w = sr_window.from_npz(path, preset=args.preset)
        gt = renderer.load_gt(w)
        if gt is None:
            print(f"[{i + 1}/{len(stems)}] {stem}: no ground truth, skipped")
            continue
        rec = pinn.run(w)
        tokens = dict(oracle=_oracle_tokens(stem, w.timestamps, args.spot_csv),
                      pinn=rec["_tokens"])

        notes = []
        want_fig = (args.figure and len(fig_cases) < args.figure_windows
                    and "pinn" in sources)
        fig_row = None
        if want_fig:
            f = int(np.argmax([int(renderer.spots(gt[k], args.thr).sum())
                               for k in range(gt.shape[0])]))
            fig_row = dict(window=stem, frame=f, gt=gt[f].copy(),
                           gt_px=int(renderer.spots(gt[f], args.thr).sum()),
                           pred={}, metrics={})
        for s in sources:
            for sc in scales:
                for nm in norms:
                    raw, cells = _render(renderer, tokens[s], w.z, sc, nm)
                    fr = _score(renderer, gt, raw, args.thr)
                    fr.update(window=stem, source=s, mask_scale=sc, norm=nm,
                              mask_cells=cells)
                    collected[(s, sc, nm)].append(fr)
                    if fig_row is not None and s == "pinn" and sc in fig_scales:
                        fig_row["pred"][sc] = raw[fig_row["frame"]].copy()
                        fig_row["metrics"][sc] = dict(
                            pred_px=fr["pred_px"], iou=fr["iou"],
                            iou_best=fr["iou_best"])
                    if s == "pinn" and sc == 1.0 and nm == norms[0]:
                        for k in stretch:
                            fr2 = _score(renderer, gt,
                                         _stretch(raw, renderer.inner, k),
                                         args.thr)
                            fr2.update(window=stem, source=s, mask_scale=1.0,
                                       norm=nm, stretch=k)
                            amp_rows[k].append(fr2)
                    if s == "pinn":
                        ib = fr["iou_best"] if fr["iou_best"] is not None else 0.0
                        notes.append(f"s{sc:g}/{nm[:1]}:{fr['pred_px']}px/{ib:.3f}")
        if fig_row is not None and len(fig_row["pred"]) == len(fig_scales):
            fig_cases.append(fig_row)
        print(f"[{i + 1}/{len(stems)}] {stem}  " + "  ".join(notes), flush=True)

    scale_tbl = _print_scale(sources, scales, norms, collected, args.thr)
    amp_tbl = _print_stretch(amp_rows, stretch)

    fig_path = ""
    if args.figure and fig_cases:
        fig_path = (args.figure if os.path.isabs(args.figure)
                    else os.path.join(here, args.figure))
        _figure(fig_cases, fig_path, args.thr, fig_scales)
        print(f"\nfigure -> {fig_path}")

    payload = dict(threshold=args.thr, scales=scales, norms=norms,
                   sources=sources, stretch=stretch,
                   windows=len(collected[(sources[0], scales[0], norms[0])]),
                   summary_file=summary, scale_table=scale_tbl,
                   stretch_table=amp_tbl, figure=fig_path,
                   rows=[r for sc in scales for s in sources for nm in norms
                         for r in collected[(s, sc, nm)]])
    dst = args.out if os.path.isabs(args.out) else os.path.join(here, args.out)
    sr_report.write_json(dst, payload)
    print(f"\n-> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
