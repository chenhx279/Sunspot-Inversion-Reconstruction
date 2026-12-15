# -*- coding: utf-8 -*-
"""Comparison figures for the fix ladder.

Four figures, each answering one question:

``figA_side_by_side``  Is the darkening in the right *place*?  One row per window,
                       columns = ground truth then one prediction per variant.
``figB_metrics``       Which variant wins, and on which metric?  Per-window
                       ``iou_best`` against the ground-truth spot area, plus a
                       summary table drawn as bars.
``figC_depth``         Is the darkening *deep* enough?  Distribution, per variant,
                       of the darkest value reached anywhere on the rim-free disc.
                       The -0.60 threshold is drawn, because "below it or not" is
                       the whole question.
``figD_lightcurve``    What does the conditioning look like?  The 16-point window
                       with the frame that figA shows marked.

Usage::

    python viz_compare.py            # picks every checkpoint found in out/
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

import data_v2
import ddpm_metrics as M
import ddpm_paths as P
import eval_variants

#: Display order and colours for the variants.
STYLE = [
    ("baseline_v1", "baseline (v1)", "#7F7F7F"),
    ("v2_plain", "per-frame flux", "#56B4E9"),
    ("v2_aug", "+ area aug", "#0072B2"),
    ("v2_aug_film", "+ FiLM", "#009E73"),
    ("v2_aug_film_depth", "+ depth ×2", "#E69F00"),
    ("v2_aug_film_depth025", "+ depth ×0.25", "#CC79A7"),
    ("ddpm", "pixel DDPM", "#D55E00"),
]


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rcParams

    rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 170, "savefig.bbox": "tight",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.linewidth": 0.7, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True,
        "grid.color": "k", "grid.alpha": 0.10, "grid.linewidth": 0.5,
        "figure.facecolor": "white",
    })
    return plt


def available(out_dir: str, only: str = "") -> list[tuple[str, str, str, str]]:
    """(name, label, colour, path) for every checkpoint that exists.

    ``only`` restricts the list to the given names.  Pass it whenever a training
    run may still be writing checkpoints: this function happily returns a path
    that is being overwritten right now, and ``torch.load`` on a partially
    rewritten file segfaults (measured: exit code 0xC0000005) rather than raising.
    """
    wanted = {s.strip() for s in only.split(",") if s.strip()} or None
    found = []
    for name, label, colour in STYLE:
        if wanted is not None and name not in wanted:
            continue
        p = os.path.join(out_dir, f"{name}.pt")
        if os.path.exists(p):
            found.append((name, label, colour, p))
    return found


def collect(variants, split, device, thr, n_show=6):
    """Score every variant once and keep the predictions needed for plotting."""
    scorer = M.SpotScorer(split.res)
    gt_area = np.array([int(scorer.spots(np.asarray(split._gt[w, f]), thr).sum())
                        for w in range(split.n_win) for f in range(split.t)]
                       ).reshape(split.n_win, split.t).max(1)
    order = np.argsort(-gt_area)[:n_show]

    res = {}
    for name, label, colour, path in variants:
        fn, kind, _ = eval_variants.load_predictor(path, device,
                                                   ddim_steps=50)
        r = eval_variants.score_windows(fn, split, device, thr)
        preds, gts, frames, mins = {}, {}, {}, []
        for w in range(split.n_win):
            idx = w * split.t + np.arange(split.t)
            b = split.batch(idx)
            pred = fn(torch.from_numpy(b["x"]), torch.from_numpy(b["wflux"]),
                      device)
            f = int(r["windows"][w]["frame"])
            preds[w] = pred[f]
            gts[w] = b["y"][f, 0]
            frames[w] = f
            mins.append(float(pred[f][scorer.inner_eroded].min()))
        res[name] = dict(label=label, colour=colour, kind=kind, path=path,
                         summary=r["summary"], rows=r["windows"],
                         preds=preds, gts=gts, frames=frames,
                         depth_min=np.array(mins), gt_area=gt_area)
    return res, scorer, order


def fig_side_by_side(res, scorer, order, path):
    plt = _style()
    names = list(res)
    ncol = 1 + len(names)
    fig, axes = plt.subplots(len(order), ncol,
                             figsize=(2.15 * ncol, 2.15 * len(order)))
    if len(order) == 1:
        axes = axes[None]
    for i, w in enumerate(order):
        ax = axes[i, 0]
        ax.imshow(res[names[0]]["gts"][w], cmap="gray", vmin=-1, vmax=0.35)
        ax.set_ylabel(f"{split_name(res, w)[:15]}\nf{res[names[0]]['frames'][w]:02d}",
                      fontsize=6.5, rotation=0, ha="right", va="center")
        if i == 0:
            ax.set_title("ground truth", fontsize=9)
        g = scorer.spots(res[names[0]]["gts"][w])
        ax.text(0.03, 0.03, f"{int(g.sum())} px", transform=ax.transAxes,
                fontsize=6.5, color="#ffd400")
        for j, n in enumerate(names, start=1):
            ax = axes[i, j]
            pred = res[n]["preds"][w]
            ax.imshow(pred, cmap="gray", vmin=-1, vmax=0.35)
            fr = res[n]["rows"][w]
            ib = fr["iou_best"] or 0.0
            lo = float(pred[scorer.inner_eroded].min())
            ax.set_title(f"{res[n]['label']}\nIoU*{ib:.3f} min{lo:+.2f}",
                         fontsize=6.8)
        for a in axes[i]:
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle("Same window, same conditioning: where the darkening actually lands\n"
                 f"(rim-free disc, {len(order)} windows with the most ground-truth spot area)",
                 fontsize=10.5, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(path)
    plt.close(fig)
    return path


def split_name(res, w):
    return list(res.values())[0]["rows"][w]["window"]


def fig_metrics(res, path, thr):
    plt = _style()
    names = list(res)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0),
                             gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    for i, n in enumerate(names):
        r = res[n]
        x = r["gt_area"].astype(float)
        y = np.array([(w["iou_best"] or 0.0) for w in r["rows"]])
        ax.scatter(x, y, s=22, alpha=0.75, color=r["colour"],
                   label=f"{r['label']} ({y.mean():.3f})",
                   marker="os^DvP"[i % 6], linewidths=0)
    ax.axhline(0, color="k", lw=0.6, alpha=0.4)
    ax.set_xlabel("ground-truth spot pixels (rim-free, best frame)")
    ax.set_ylabel(r"$iou_{best}$ (threshold searched per frame)")
    ax.set_title("Localisation: does the spot class come out anywhere near the truth?")
    ax.legend(fontsize=6.8, loc="upper left", frameon=False)

    ax = axes[1]
    keys = [("iou_best", r"$iou_{best}$"), ("contrast_matched", "contrast*"),
            ("iou", r"$iou$@thr"), ("pred_px", "pred px /100")]
    width = 0.8 / len(names)
    xs = np.arange(len(keys))
    for i, n in enumerate(names):
        s = res[n]["summary"]
        vals = []
        for k, _ in keys:
            v = s.get(k)
            if v is None:
                v = 0.0
            vals.append(v / 100.0 if k == "pred_px" else v)
        ax.bar(xs + (i - (len(names) - 1) / 2) * width, vals, width,
               color=res[n]["colour"], label=res[n]["label"], linewidth=0)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in keys])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title(f"Summary over {res[names[0]]['summary']['n_windows']} validation windows")
    ax.legend(fontsize=6.5, frameon=False, ncol=2)
    fig.suptitle(f"Rim-free metrics at threshold {thr:+.2f}", fontsize=10.5, y=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_depth(res, path, thr):
    plt = _style()
    names = list(res)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.7),
                             gridspec_kw=dict(width_ratios=[1, 1]))
    ax = axes[0]
    bins = np.linspace(-1.0, 0.1, 46)
    for n in names:
        ax.hist(res[n]["depth_min"], bins=bins, alpha=0.55,
                color=res[n]["colour"], label=res[n]["label"], linewidth=0)
    ax.axvline(thr, color="k", ls="--", lw=1.0)
    ax.text(thr + 0.01, ax.get_ylim()[1] * 0.92, f"threshold {thr:+.2f}",
            fontsize=7.5, rotation=90, va="top")
    ax.set_xlabel("darkest value anywhere on the rim-free disc")
    ax.set_ylabel("windows")
    ax.set_title("Can any prediction cross the reporting threshold at all?")
    ax.legend(fontsize=6.8, frameon=False)

    ax = axes[1]
    for i, n in enumerate(names):
        r = res[n]
        reach = float((r["depth_min"] <= thr).mean() * 100)
        ax.bar(i, reach, color=r["colour"], linewidth=0)
        ax.text(i, reach + 1.5, f"{reach:.0f}%", ha="center", fontsize=7)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([res[n]["label"] for n in names], rotation=25,
                       ha="right", fontsize=7)
    ax.set_ylabel("% of windows reaching the threshold")
    ax.set_title("Fraction of windows where a spot pixel exists after thresholding")
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_lightcurve(res, split, path):
    plt = _style()
    order = np.argsort(-res[list(res)[0]]["gt_area"])[:6]
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 4.0))
    t = np.arange(split.t)
    for ax, w in zip(axes.ravel(), order):
        y = split.flux[w]
        ax.plot(t, y, "-o", ms=3, color="#333333", lw=1.0)
        f = res[list(res)[0]]["frames"][w]
        ax.plot([f], [y[f]], "o", ms=7, mfc="none", mec="#D55E00", mew=1.6)
        ax.set_title(f"{split.names[w]}\n(frame {f}, GT spot "
                     f"{int(res[list(res)[0]]['gt_area'][w])} px)", fontsize=8)
        ax.set_xlabel("frame")
        ax.set_ylabel("brightness")
    fig.suptitle("Input: the 16-point light-curve window "
                 "(circled = frame shown in the side-by-side figure)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--thr", type=float, default=M.SPOT_THR)
    ap.add_argument("--n-show", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0,
                    help="score only the first N validation windows (smoke runs)")
    ap.add_argument("--only", default="",
                    help="comma separated variant names, e.g. v2_plain,v2_aug.  "
                         "Pass it while any training run may still be writing "
                         "checkpoints into out/: loading a half-rewritten file "
                         "segfaults instead of raising")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    P.add_opensora()
    P.ensure_dirs()
    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) \
        else ("cpu" if args.device == "cpu" else "cuda")
    variants = available(P.OUT_DIR, args.only)
    if not variants:
        raise SystemExit(f"no checkpoints in {P.OUT_DIR}")
    print("variants:", ", ".join(v[0] for v in variants))

    split = data_v2.Split(args.split)
    if args.limit:
        split.n_win = min(args.limit, split.n_win)
    res, scorer, order = collect(variants, split, dev, args.thr, args.n_show)
    out = args.out or P.FIG_DIR
    os.makedirs(out, exist_ok=True)
    made = [
        fig_side_by_side(res, scorer, order, os.path.join(out, "figA_side_by_side.png")),
        fig_metrics(res, os.path.join(out, "figB_metrics.png"), args.thr),
        fig_depth(res, os.path.join(out, "figC_depth.png"), args.thr),
        fig_lightcurve(res, split, os.path.join(out, "figD_lightcurve.png")),
    ]
    summary = {n: {k: res[n]["summary"][k] for k in
                   ("iou_best", "contrast_matched", "iou", "pred_px", "gt_px",
                    "corr_flat", "psnr", "n_windows", "n_pred_nonzero")}
               for n in res}
    # A --limit run covers only a slice of the split, so letting it write the
    # shared comparison.json would silently replace a full-split result with a
    # subset.  Name a sliced run after its slice instead.
    if args.limit:
        cpath = os.path.join(P.DATA_DIR, f"comparison_subset{args.limit}.json")
    else:
        cpath = os.path.join(P.DATA_DIR, "comparison.json")
    with open(cpath, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    for p in made:
        print(f"  {p}  ({os.path.getsize(p) / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
