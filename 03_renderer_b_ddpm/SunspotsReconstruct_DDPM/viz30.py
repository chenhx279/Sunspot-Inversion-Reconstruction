# -*- coding: utf-8 -*-
"""Thirty light-curve windows, end to end: the figures, not the JSON.

This is ``SunspotsReconstruct/viz_30.py`` with the renderer swapped for the
pixel-space DDPM (``sr_render.DDPMRenderer``).  The window selection, the
representative-frame rule, every metric, the layout and the wording of the
panels are the project's own, so the two sheets can be laid side by side and
only the model differs.

``fig1_light_curves.png``
    30 input curves on one grid, coloured by whether the window's activity
    amplitude sits inside the PINN's calibration range;
``fig2_lightcurve_to_image.png``
    **the headline figure** -- one row per window, four columns::

        light curve window | original image | reconstruction | input spot map

    Same layout, column proportions, header style, row labels and IoU annotation
    as ``SunspotsReconstruct/out/figures30``.  Two deliberate changes, both
    because this figure is about the *chain*: the first column carries the light
    curve that drove the whole row, and the fourth (truth-vs-pred overlay)
    column is dropped so the spot map the DDPM actually received can be shown;
``fig3_recovered_parameters.png``
    what the PINN returned across the year: N, CMD, latitude, disc-area;
``fig4_diagnostics.png``
    where the end-to-end error comes from: contrast against window amplitude and
    against true spot area, the flux-fit/IoU relation, and the flag histogram;
``fig5_scale_ablation.png``
    the same windows rendered at ``mask_scale`` 1 / 2 / 4.  ``data_v2`` rasterises
    the training masks at **1.0**, so 2 and 4 are a distribution shift; the panel
    exists to show what that shift buys (more dark pixels) and what it cannot buy
    (placement).

One row of ``fig2`` is one **window**, so the three image columns show a single
representative frame -- the one with the most true spot pixels, i.e. the frame
where a correct answer is actually observable.  Which frame was used is printed
in the row label so the figure cannot be misread as a per-frame guarantee.

Usage::

    python -m SunspotsReconstruct_DDPM.viz30 --n 30
    python -m SunspotsReconstruct_DDPM.viz30 --n 30 --split validation --out out/figures30

    # exactly the windows of the reference sheet
    python -m SunspotsReconstruct_DDPM.viz30 --windows-from ..\\SunspotsReconstruct\\out\\figures30
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import os

import numpy as np

from . import sr_config, sr_paths, sr_report

_NAVY = "#1f4e79"
_RED = "#c00000"
_GREY = "0.55"

#: Below this many rim-free ground-truth spot pixels a window has nothing
#: scorable: at 240x240 the 2020 trough peaks at 8 px, while the 2024 maximum
#: has a median of 143.  Same order as the upstream ``MIN_BLOB = 10``.
MIN_GT_PX = 10

#: Compact axis labels for the flag histogram -- the full gate names are 25+
#: characters and push ``tight_layout`` past the point where it can fit them.
_FLAG_SHORT = {    "amplitude_out_of_domain": "amp > identifiability limit",
    "deficit_beyond_calibration": "deficit > calibration max",
    "short_window": "short window (7.5 d)",
    "latitude_not_determined": "latitude undetermined",
    "latitude_on_grid_point": "latitude on grid point",
    "source_near_limb": "source near limb",
    "n_not_identifiable": "N not identifiable",
    "n_ambiguous": "N ambiguous",
    "sources_collapsed": "sources collapsed",
    "poor_flux_fit": "poor flux fit",
    "tokens_empty_despite_sources": "tokens empty",
    "mask_empty": "mask empty",
    "sky_repaired": "sky repaired",
    "gt_comparison": "compared to GT",
}


# --------------------------------------------------------------------- helpers
def _parse_ts(ts) -> _dt.datetime:
    """``20240711_120000`` (or the opensora ``YYYY-MM-DD HH:MM:SS``) -> datetime."""
    s = str(ts).strip().replace("-", "").replace(":", "").replace(" ", "_")
    s = s.replace("T", "_")
    for fmt in ("%Y%m%d_%H%M%S", "%Y%m%d_%H%M", "%Y%m%d"):
        try:
            return _dt.datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"cannot parse timestamp {ts!r}")


def _spread(items, n):
    """Evenly spaced subset of ``items`` -- not the first ``n``."""
    if n >= len(items):
        return list(items)
    idx = np.unique(np.linspace(0, len(items) - 1, n).round().astype(int))
    return [items[i] for i in idx]


def _amp(deficit: np.ndarray) -> float:
    return float(np.percentile(deficit, 99) - np.percentile(deficit, 1))


def _activity_scan(stems, root, split, preset, thr, want_gt=True, verbose=True):
    """Per-window ``(amplitude, rim-free GT spot px on its best frame)``.

    Both numbers are needed *before* anything is run, because "low activity" and
    "something to find" are independent properties: the 2020 trough is the
    quietest subset in the project and also has no spot at 240x240.  Selecting on
    amplitude alone therefore returns a sheet where every row is unscorable.

    ``want_gt=False`` skips the frames entirely when only ``--max-amp`` is asked
    for.  When it is needed the renderer is built on the CPU on purpose: it is
    used only for its disc masks and its PNG loader, never for inference, and
    building it on the GPU would compete with the actual run for what memory is
    free.
    """
    from . import sr_render, sr_window

    renderer = sr_render.DDPMRenderer(device="cpu") if want_gt else None
    scan = {}
    for i, stem in enumerate(stems):
        w = sr_window.from_dataset(root, split, stem, preset=preset)
        if renderer is None:
            scan[stem] = (_amp(w.deficit), None)
            continue
        gt = renderer.load_gt(w)
        scan[stem] = (
            _amp(w.deficit),
            -1 if gt is None else
            int(max(int(renderer.spots(gt[k], thr).sum())
                    for k in range(gt.shape[0]))))
        if verbose and (i + 1) % 25 == 0:
            print(f"  scanned {i + 1}/{len(stems)}", flush=True)
    return scan


#: Filled by ``collect``: the PINN tokens and the input curve per window, so the
#: ``mask_scale`` ablation can re-render without re-running the PINN (the refine
#: step, not the renderer, is the expensive half of the chain).
TOKENS: dict[str, tuple[np.ndarray, np.ndarray]] = {}

#: The renderer of the last ``collect`` call; ``fig5`` needs it again.
RENDERER: list = [None]


# ------------------------------------------------------------------- collection
def collect(n, split, preset, out_dir, device, mask_scale, no_gt, verbose=True,
            date_from=None, date_to=None, stems=None,
            max_amp=None, min_gt_px=None, ddim_steps=None, seed=None,
            seed_avg=None):
    """Run the chain on ``n`` evenly spaced windows; return lightweight records.

    Only the *representative frame* of each window is kept.  Holding all 16
    frames of 30 windows as float32 would cost ~450 MB for images nobody will
    look at, so the rest is dropped as each window finishes.

    ``date_from``/``date_to`` are inclusive ``YYYYMMDD`` bounds on the window
    start date, applied before the even spread.  They exist so a regime (e.g.
    the 2020 solar-cycle minimum) can be selected by time rather than by
    hand-picking stems, which would not be reproducible.

    ``max_amp``/``min_gt_px`` additionally keep only windows that are quiet
    *and* still contain something to reconstruct -- see ``_activity_scan``.
    """
    from . import sr_pipeline, sr_window

    root = sr_config.resolve_data_root(preset)
    all_stems = list(stems) if stems else sr_window.list_windows(root, split,
                                                                preset)
    if not all_stems:
        raise SystemExit(f"no windows under {root}/{split}")

    stems = [s for s in all_stems
             if (date_from is None or s[:8] >= str(date_from))
             and (date_to is None or s[:8] <= str(date_to))]
    if not stems:
        raise SystemExit(
            f"no {split} windows between {date_from} and {date_to}; "
            f"available {all_stems[0][:8]} .. {all_stems[-1][:8]}")

    if max_amp is not None or min_gt_px is not None:
        scan = _activity_scan(stems, root, split, preset, sr_config.SPOT_THR,
                              want_gt=min_gt_px is not None, verbose=verbose)
        kept = [s for s in stems
                if (max_amp is None or scan[s][0] <= max_amp)
                and (min_gt_px is None or scan[s][1] >= min_gt_px)]
        if verbose:
            print(f"activity filter (amp <= {max_amp}, GT spot px >= "
                  f"{min_gt_px}): {len(kept)}/{len(stems)} windows kept",
                  flush=True)
        if not kept:
            raise SystemExit(
                f"no window in {stems[0][:8]}..{stems[-1][:8]} passes "
                f"amp <= {max_amp} and GT spot px >= {min_gt_px}")
        stems = kept

    picks = _spread(stems, n)
    if verbose:
        filtered = "" if len(stems) == len(all_stems) else \
            f" (filtered from {len(all_stems)})"
        print(f"{len(stems)}{filtered} {split} windows in range "
              f"{stems[0][:8]}..{stems[-1][:8]}; using {len(picks)} "
              f"({picks[0]} .. {picks[-1]})", flush=True)

    recon = sr_pipeline.LightCurveReconstructor(
        device=device, mask_scale=mask_scale,
        ddim_steps=sr_config.RENDER_STEPS if ddim_steps is None else ddim_steps,
        seed=sr_config.RENDER_SEED if seed is None else seed,
        seed_avg=sr_config.RENDER_SEED_AVG if seed_avg is None else seed_avg)
    RENDERER[0] = recon.renderer
    cases = []
    for i, stem in enumerate(picks):
        w = sr_window.from_dataset(root, split, stem, preset=preset)
        r = recon.run(w, out_dir=os.path.join(out_dir, "windows", stem),
                      save=False, with_gt=not no_gt)
        TOKENS[w.name] = (np.array(r.pinn["_tokens"], np.float32),
                          np.array(w.z, np.float32))

        inner = r.render["disc"] > 0
        thr = sr_config.SPOT_THR
        # Pick the frame where a correct answer is actually observable, using the
        # rim-free spot count: the limb ring is present in every frame and, being
        # the largest dark feature on a quiet sun, it wins argmax on any raw
        # threshold count.
        if r.gt is not None:
            per_frame = np.array([int(recon.renderer.spots(r.gt[i], thr).sum())
                                  for i in range(r.gt.shape[0])])
        else:
            per_frame = np.array([int(recon.renderer.spots(
                r.render["images"][i], thr).sum())
                for i in range(r.render["images"].shape[0])])
        f = int(np.argmax(per_frame))
        gt_px = int(per_frame[f])
        fr = (recon.renderer.frame_spots(r.gt[f], r.render["images_raw"][f], thr)
              if r.gt is not None else dict(
                  gt_px=gt_px, pred_px=0, inter_px=0, iou=None, coverage=None,
                  contrast_inner=None, corr=None, iou_best=None, thr_best=None))

        cmp_ = r.comparison or {}
        # Per-frame numbers from the upstream metric (which is what the rest of
        # the project reports); the displayed frame's own contrast is the
        # meaningful quality signal, see fig2's note.
        pf = {row["frame"]: row for row in (cmp_.get("per_frame") or [])
              if row.get("has_spot")}
        case = dict(
            window=w.name,
            start=_parse_ts(w.timestamps[0]),
            t_hours=(np.arange(w.T) * w.step_hours).tolist(),
            deficit=np.asarray(w.deficit, float).tolist(),
            span_days=float(w.span_days),
            n=int(r.pinn["n"]),
            n_written=int(r.pinn["n_written"]),
            amp=(float(r.pinn["activity_amp"])
                 if r.pinn.get("activity_amp") is not None else _amp(w.deficit)),
            flux_r2=r.pinn["flux_r2"],
            sources=[dict(cmd=c["cmd_deg"], lat=c["lat_deg"],
                          area=c["area_msh"], mu=c["mu"],
                          umbra=c["area_umbra_msh"],
                          lat_ok=bool(c["lat_determined"]))
                     for c in r.pinn["sources"]],
            flags=[c["code"] for c in r.flags],
            frame=f,
            gt_px=gt_px,
            gt_px_all=int(per_frame.max()),
            pred_px=fr["pred_px"],
            inter_px=fr["inter_px"],
            mask_cells=int(r.render["mask_nonzero_cells"]),
            iou=fr["iou"],
            coverage=fr["coverage"],
            iou_upstream=cmp_.get("iou_mean"),
            # The frame's own graded contrast: pred(quiet) - pred(gt spot).
            # ``contrast`` from upstream is limb-dominated; see
            # SpotRenderer.contrast_inner.  ``contrast_inner`` is the honest one.
            contrast_frame=(pf.get(f) or {}).get("contrast"),
            contrast=cmp_.get("contrast_mean"),
            contrast_inner=fr["contrast_inner"],
            contrast_matched=fr["contrast_matched"],
            corr=fr["corr"],
            corr_flat=fr["corr_flat"],
            iou_best=fr["iou_best"],
            thr_best=fr["thr_best"],
            psnr=cmp_.get("psnr_disc"),
            mae=cmp_.get("mae_disc"),
            # The DDPM-specific number: how dark the sample gets inside the
            # rim-free disc.  A regression stops at the conditional median
            # (~-0.27 here), a diffusion sample can in principle saturate, and
            # this is the only column that says whether it did.
            min_inner=float(np.asarray(r.render["images_raw"][f])
                            [recon.renderer.inner_eroded].min()),
            ddim_steps=int(r.render.get("ddim_steps") or 0),
            _gt=(None if r.gt is None else r.gt[f].copy()),
            _pred=r.render["images"][f].copy(),
            _raw=r.render["images_raw"][f].copy(),
            _mask=r.render["masks"][f].copy(),
        )
        cases.append(case)
        if verbose:
            iou = "n/a" if case["iou"] is None else f"{case['iou']:.3f}"
            print(f"[{i + 1}/{len(picks)}] {w.name}  f{f:02d}  N={case['n']}  "
                  f"amp={case['amp']:.1e}  IoU {iou}", flush=True)
        del r

    _null_corr(cases, recon.renderer)
    return cases


def _null_corr(cases, renderer):
    """Leave-one-out null for ``corr_flat``.

    ``corr_flat`` cannot be read on its own: every frame of every date shares a
    residual azimuthal pattern (limb-darkening plus the 240x240 resample), so a
    prediction correlates with *any* ground-truth frame at r ~ 0.3.  Correlating
    each prediction with the other windows' ground truth measures that floor;
    only the excess over it is evidence of localisation.
    """
    have = [c for c in cases if c["_gt"] is not None]
    for c in cases:
        if not have:
            c["corr_null"] = None
            continue
        vals = [renderer.corr_flat(d["_gt"], c["_raw"])
                for d in have if d is not c]
        vals = [v for v in vals if v is not None]
        c["corr_null"] = float(np.mean(vals)) if vals else None


# ---------------------------------------------------------------------- fig 1
def fig_light_curves(cases, path, dpi=170, label=""):
    """Input curves, coloured by calibration-domain status."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncol = 5
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13.4, 2.05 * nrow),
                             sharex=True)
    axes = np.atleast_2d(axes)
    band = sr_config.PINN_DOMAIN_P90 * 1e4          # plotted in units of 1e-4

    for k, c in enumerate(cases):
        ax = axes[k // ncol, k % ncol]
        t = np.asarray(c["t_hours"], float)
        y = np.asarray(c["deficit"], float) * 1e4
        out = c["amp"] > sr_config.AMP_IDENTIFIABLE
        col = _RED if out else _NAVY
        ax.axhspan(-band, band, color="0.88", zorder=0, lw=0)
        ax.axhline(0.0, color=_GREY, lw=0.7, zorder=1)
        ax.plot(t, y, "-o", ms=2.4, lw=1.1, color=col, zorder=3)
        ax.axvline(t[c["frame"]], color="0.35", lw=0.7, ls="--", zorder=2)
        ax.set_title(c["window"], fontsize=7, pad=2.5)
        ax.text(0.035, 0.94,
                f"N={c['n']}   amp {c['amp']:.1e}"
                f"{'  >limit' if out else ''}",
                transform=ax.transAxes, va="top", fontsize=5.6,
                color=col if out else "0.25")
        ax.tick_params(labelsize=5.4, length=1.6, pad=1.5)
        ax.set_xlim(t[0] - 8, t[-1] + 8)
        if k // ncol == nrow - 1:
            ax.set_xlabel("hours from window start", fontsize=6)
        if k % ncol == 0:
            ax.set_ylabel("dF_rel  [1e-4]", fontsize=6)
    for k in range(len(cases), nrow * ncol):
        axes[k // ncol, k % ncol].set_axis_off()

    fig.suptitle(
        (f"{label}\n" if label else "")
        + "The input light-curve windows "
        f"({len(cases)} windows, {cases[0]['span_days']:.1f} d each)\n"
        f"grey band = PINN calibration p90 (+-{sr_config.PINN_DOMAIN_P90:.1e});  "
        f"red = activity amplitude above the {sr_config.AMP_IDENTIFIABLE:.1e} "
        f"identifiability limit (N and areas are lower bounds there);  "
        f"dashed line = frame shown in fig2",
        fontsize=9.5, y=0.998)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------- fig 2
def fig_lightcurve_to_image(cases, path, dpi=190, row_in=1.78, thr=None,
                            split="validation", label=""):
    """THE figure: light curve | original | reconstruction | spot map, 30 rows.

    Layout follows ``viz_spot_unet_samples.py`` (4 columns, headers on row 0,
    ``name`` + ``fNN`` as a two-line ylabel, IoU/coverage text box on the
    prediction panel, two-line suptitle).  Row height is compressed from 2.45 to
    ``row_in`` because there are 30 rows instead of 15.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    thr = sr_config.SPOT_THR if thr is None else float(thr)
    rows = len(cases)
    fig_h = row_in * rows + 0.95
    fig = plt.figure(figsize=(12.4, fig_h))
    gs = GridSpec(rows, 4, figure=fig, width_ratios=[1.62, 1.0, 1.0, 1.0],
                  left=0.068, right=0.996, bottom=0.016,
                  top=1.0 - 0.72 / fig_h, hspace=0.10, wspace=0.035)

    for r, c in enumerate(cases):
        # ---- column 1: the conditioning light curve -------------------------
        ax = fig.add_subplot(gs[r, 0])
        t = np.asarray(c["t_hours"], float)
        y = np.asarray(c["deficit"], float) * 1e4
        out = c["amp"] > sr_config.AMP_IDENTIFIABLE
        col = _RED if out else _NAVY
        ax.axhspan(-sr_config.PINN_DOMAIN_P90 * 1e4,
                   sr_config.PINN_DOMAIN_P90 * 1e4, color="0.90", lw=0, zorder=0)
        ax.axhline(0.0, color=_GREY, lw=0.6, zorder=1)
        ax.plot(t, y, "-o", ms=2.1, lw=1.0, color=col, zorder=3)
        ax.axvline(t[c["frame"]], color="0.30", lw=0.75, ls="--", zorder=2)
        ax.set_xlim(t[0] - 9, t[-1] + 9)
        pad = 0.12 * max(np.ptp(y), 1e-9)
        ax.set_ylim(y.min() - pad, y.max() + pad)
        ax.set_ylabel(f"{c['window']}\nf{c['frame']}", fontsize=6.0,
                      ha="center", va="center", labelpad=4.5)
        ax.tick_params(labelsize=5.0, length=1.5, pad=1.2)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3, prune="both"))
        ax.text(0.028, 0.955,
                f"N={c['n']}   amp {c['amp']:.1e}",
                transform=ax.transAxes, va="top", fontsize=5.4,
                color=col if out else "0.22")
        if r == 0:
            ax.set_title("light curve window (input)", fontsize=9.5)
        if r == rows - 1:
            ax.set_xlabel("hours from window start", fontsize=6)

        # ---- column 2: original image --------------------------------------
        ax_gt = fig.add_subplot(gs[r, 1])
        ax = ax_gt
        if c["_gt"] is not None:
            ax.imshow(c["_gt"], cmap="gray", vmin=-1, vmax=0.2)
        else:
            ax.imshow(np.full((4, 4), -1.0), cmap="gray", vmin=-1, vmax=0.2)
            ax.text(0.5, 0.5, "no ground truth\nfor this window",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=7, color="0.45")
        if r == 0:
            ax.set_title("original image (ground truth)", fontsize=9.5)

        # ---- column 3: reconstruction --------------------------------------
        ax = fig.add_subplot(gs[r, 2])
        ax_pred = ax
        ax.imshow(c["_pred"], cmap="gray", vmin=-1, vmax=0.2)
        if c["_gt"] is not None and c["gt_px_all"] < MIN_GT_PX:
            # Saying "IoU 0.00" here would claim the model failed; there was
            # nothing above the threshold to find in the first place.
            note = "no GT spot in\nany frame of this window"
        elif c["_gt"] is None:
            note = "no ground truth"
        else:
            cf = c["contrast_inner"]
            note = (f"rim-free contrast {cf:+.2f}\nGT spot {c['gt_px']} px"
                    if cf is not None else f"GT spot {c['gt_px']} px")
        ax.text(0.03, 0.96, note, transform=ax.transAxes, va="top",
                fontsize=6.2, color="w",
                bbox=dict(fc="black", alpha=0.55, pad=2, lw=0))
        if r == 0:
            ax.set_title("reconstruction (light curve only)", fontsize=9.5)

        # ---- column 4: the spot map handed to the DDPM ---------------------
        ax = fig.add_subplot(gs[r, 3])
        ax_mask = ax
        ax.imshow(c["_mask"], cmap="magma", vmin=0.0, vmax=1.0)
        if r == 0:
            ax.set_title("input: spot map fed to the DDPM", fontsize=9.5)

        for a in (ax_gt, ax_pred, ax_mask):
            a.set_xticks([])
            a.set_yticks([])

    n_ok = sum(1 for c in cases if c["gt_px_all"] >= MIN_GT_PX)
    iou_m = (float(np.mean([c["iou"] for c in cases if c["iou"] is not None]))
             if n_ok else float("nan"))
    con = [c["contrast_inner"] for c in cases if c["contrast_inner"] is not None]
    steps = cases[0].get("ddim_steps") if cases else 0
    fig.suptitle(
        (f"{label}  |  " if label else "")
        + f"Light curve -> sunspot parameters -> solar disc, one row per window "
        f"({rows} {split} windows)\n"
        + (f"columns 2-4 show the frame with the most ground-truth spot pixels   |   "
           f"mean rim-free contrast {np.mean(con):+.3f}" if con else "columns 2-4 show frame 0")
        + f"   |   {rows - n_ok}/{rows} windows have no scorable spot at all   |   "
          f"pixel DDPM, DDIM {steps} steps, sky pinned to -1.0",
        fontsize=10.0, y=0.9985)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------- fig 3
def fig_parameters(cases, path, dpi=170, label=""):
    """What the PINN returned, as a function of time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    d = [c["start"] for c in cases]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.4))

    # (a) number of sources ---------------------------------------------------
    ax = axes[0, 0]
    ns = [c["n"] for c in cases]
    ax.vlines(d, 0, ns, color=_NAVY, lw=1.4)
    ax.plot(d, ns, "o", ms=4.2, color=_NAVY, label="N from the light curve")
    equiv = [c for c in cases if c["n"] == c["n_written"]]
    ax.plot([c["start"] for c in equiv], [c["n"] for c in equiv], "o", ms=4.2,
            mfc="white", mec=_NAVY, mew=1.1,
            label="N also passed to the renderer")
    blocked = [c for c in cases if c["n"] and not c["n_written"]]
    if blocked:
        ax.plot([c["start"] for c in blocked], [c["n"] for c in blocked], "x",
                ms=7, color=_RED, mew=1.5,
                label="all sources blocked by the mu/SNR gate")
    ax.set_ylim(0, max(ns + [1]) + 0.9)
    ax.set_ylabel("recovered N", fontsize=8.5)
    ax.set_title("(a) number of sunspot groups per window", fontsize=8.8)
    ax.legend(fontsize=6.6, loc="upper right", framealpha=0.9)

    # (b) central meridian distance -------------------------------------------
    ax = axes[0, 1]
    for c in cases:
        for s in c["sources"]:
            if s["cmd"] is None:
                continue
            ax.plot(c["start"], s["cmd"], "o", ms=4.2, color=_NAVY)
    ax.axhline(0, color=_GREY, lw=0.7, ls=":")
    ax.set_ylabel("CMD  [deg]", fontsize=8.5)
    ax.set_title("(b) recovered central meridian distance\n"
                 "one marker per source", fontsize=8.8)

    # (c) latitude ------------------------------------------------------------
    ax = axes[1, 0]
    grid = {round(float(g), 6) for g in sr_config.COUNT_LAT_GRID}
    for c in cases:
        for s in c["sources"]:
            if s["lat"] is None:
                continue
            on_grid = round(abs(float(s["lat"])), 6) in {abs(g) for g in grid}
            ax.plot(c["start"], s["lat"], "o", ms=4.2,
                    mfc="white" if (on_grid or not s["lat_ok"]) else _NAVY,
                    mec=_RED if not s["lat_ok"] else _NAVY, mew=1.1)
    for g in sorted({abs(v) for v in grid }):
        ax.axhline(g, color="0.85", lw=0.6, ls="--", zorder=0)
        ax.axhline(-g, color="0.85", lw=0.6, ls="--", zorder=0)
    ax.set_ylabel("latitude  [deg]", fontsize=8.5)
    ax.set_ylim(-40, 40)
    ax.set_title("(c) recovered latitude\nhollow = grid value or Fisher "
                 "1-sigma > 15 deg (not a measurement)", fontsize=8.8)

    # (d) area ----------------------------------------------------------------
    ax = axes[1, 1]
    for c in cases:
        for s in c["sources"]:
            if s["area"] is None or s["area"] <= 0:
                continue
            ax.plot(c["start"], s["area"], "o", ms=4.6, color=_NAVY)
            if s["umbra"] and s["umbra"] > 0:
                ax.plot(c["start"], s["umbra"], "_", ms=5.5, color="#e08a00")
    ax.set_yscale("log")
    ax.set_ylabel("area  [MSH]", fontsize=8.5)
    med = np.median([s["area"] for c in cases for s in c["sources"]
                     if s["area"] and s["area"] > 0] or [np.nan])
    ax.axhline(med, color=_RED, lw=0.8, ls="--")
    ax.text(0.985, med * 1.12, f"median {med:.0f} MSH", fontsize=6.8,
            color=_RED, ha="right", transform=ax.get_yaxis_transform())
    ax.set_title("(d) recovered disc-area  (navy = total, orange = umbra)\n"
                 + (f"region: {label}" if label else "no region label"),
                 fontsize=8.8)

    for ax in axes.ravel():
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.tick_params(labelsize=7.4)
        ax.grid(alpha=0.18, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    fig.suptitle(f"Light-curve inversion: what the PINN returned"
                 + (f" ({label})" if label else ""), fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------- fig 4
def fig_diagnostics(cases, path, dpi=170, label=""):
    """Where the end-to-end error comes from."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [c for c in cases if c["contrast"] is not None]
    amp = np.array([c["amp"] for c in ok], float)
    # contrast_matched is the panel's subject: rim-free and annulus-matched, so
    # neither the limb ring nor the centre-to-limb gradient can supply it.  The
    # upstream number is kept only for scale.
    con = np.array([np.nan if c["contrast_matched"] is None
                    else c["contrast_matched"] for c in ok], float)
    con_limb = np.array([c["contrast"] for c in ok], float)
    corr = np.array([np.nan if c["corr_flat"] is None else c["corr_flat"]
                     for c in ok], float)
    null = np.array([np.nan if c.get("corr_null") is None else c["corr_null"]
                     for c in ok], float)
    pred_all = np.array([c["pred_px"] for c in cases], float)
    pred_px = np.array([c["pred_px"] for c in ok], float)
    iou_up = np.array([np.nan if c["iou_upstream"] is None else c["iou_upstream"]
                       for c in cases], float)
    pred_all = np.array([c["pred_px"] for c in cases], float)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))

    # (a) contrast vs window amplitude ---------------------------------------
    ax = axes[0, 0]
    fin = np.isfinite(con)
    if fin.any():
        out = amp > sr_config.AMP_IDENTIFIABLE
        ax.axvline(sr_config.AMP_IDENTIFIABLE, color=_RED, lw=1.0, ls="--")
        ax.scatter(amp[fin & ~out], con[fin & ~out], s=34, color=_NAVY,
                   label="inside calibration")
        ax.scatter(amp[fin & out], con[fin & out], s=34, color=_RED, marker="^",
                   label="amplitude above limit")
        ax.axhline(con[fin].mean(), color=_GREY, lw=0.8)
        ax.text(0.985, con[fin].mean(), f"mean {con[fin].mean():+.3f}",
                fontsize=7, color="0.35", ha="right", va="bottom")
        # Upstream's limb-inclusive number, for scale.
        ax.scatter(amp, con_limb, s=22, color="0.55", marker="s",
                   label="upstream metric (limb-inclusive)")
        ax.legend(fontsize=6.6, loc="upper left")
        ax.set_xscale("log")
    else:
        ax.text(0.5, 0.5, "no window in this set has a\nscorable ground-truth "
                          "spot\n\nat 240$^2$ the spots are below\nthe "
                          "resolution floor", transform=ax.transAxes,
                ha="center", va="center", fontsize=8.5, color="0.35")
    ax.set_xlabel("window activity amplitude  p99-p1  (dF_rel)", fontsize=8)
    ax.set_ylabel("annulus-matched rim-free contrast", fontsize=8)
    ax.set_title("(a) localisation quality vs how active the window is\n"
                 "navy/red = matched, grey = upstream metric (limb-inclusive)",
                 fontsize=8.8)

    # (b) the threshold problem: IoU with nothing under the threshold --------
    ax = axes[0, 1]
    mm = np.isfinite(iou_up)
    zero = pred_all <= 0
    if mm.any():
        ax.scatter(pred_all[mm & ~zero], iou_up[mm & ~zero], s=34, color=_NAVY,
                   label="prediction has pixels below the threshold")
        ax.scatter(pred_all[mm & zero], iou_up[mm & zero], s=40, color=_RED,
                   marker="v",
                   label="no predicted pixel <= thr, yet IoU > 0")
        ax.axvline(0, color="0.5", lw=0.7, ls=":")
        ax.legend(fontsize=6.8, loc="upper right")
    ax.set_xlabel("predicted spot pixels on the rim-free disc  (thr %.2f)"
                  % sr_config.SPOT_THR, fontsize=8)
    ax.set_ylabel("upstream frame_metrics IoU", fontsize=8)
    n_limb = int((mm & zero).sum())
    ax.set_title("(b) why the -0.60 IoU is not a spot score\n"
                 f"{n_limb} window(s) score IoU > 0 with zero spot pixels: "
                 "the score is the limb ring", fontsize=8.8)

    # (c) correlation against its own null ------------------------------------
    ax = axes[1, 0]
    mmm = np.isfinite(corr) & np.isfinite(null)
    if mmm.any():
        lo = min(corr[mmm].min(), null[mmm].min(), 0.0) - 0.05
        hi = max(corr[mmm].max(), null[mmm].max(), 0.1) + 0.05
        ax.plot([lo, hi], [lo, hi], color=_GREY, lw=0.9, ls="--", zorder=0)
        ax.scatter(null[mmm], corr[mmm], s=34, color=_NAVY)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.text(0.03, 0.95, "above the line = better than chance",
                transform=ax.transAxes, fontsize=7, color="0.35", va="top")
    ax.set_xlabel("null: corr against OTHER windows' ground truth", fontsize=8)
    ax.set_ylabel("corr(pred, its own GT), radial profile removed", fontsize=8)
    ax.set_title("(c) how much of the correlation is real?\n"
                 "the shared azimuthal pattern alone gives the x axis",
                 fontsize=8.8)

    # (d) flag histogram -----------------------------------------------------
    ax = axes[1, 1]
    counts = {}
    for c in cases:
        for f in c["flags"]:
            counts[f] = counts.get(f, 0) + 1
    counts = dict(sorted(counts.items(), key=lambda kv: kv[1]))
    names = list(counts)
    ax.barh([_FLAG_SHORT.get(k, k) for k in names],
            [counts[k] for k in names], color=_NAVY, height=0.62)
    for i, k in enumerate(names):
        ax.text(counts[k] + 0.08, i, str(counts[k]), va="center", fontsize=7,
                color="0.25")
    ax.set_xlabel(f"windows flagged  (out of {len(cases)})", fontsize=8)
    ax.set_xlim(0, len(cases) + 1.5)
    ax.tick_params(labelsize=7.2)
    ax.set_title("(d) validity flags that fired", fontsize=8.8)

    for ax in axes.ravel():
        ax.grid(alpha=0.18, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    fig.suptitle("Diagnostics: the spots are in roughly the right place but "
                 "far too shallow to score" + (f"  ({label})" if label else ""),
                 fontsize=11)
    # Explicit margins: tight_layout gives up on this panel (the flag labels and
    # the two-line titles together exceed its minimum-width estimate).
    fig.subplots_adjust(left=0.058, right=0.985, top=0.875, bottom=0.075,
                        hspace=0.40, wspace=0.30)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------- fig 5
def fig_scale_ablation(cases, path, renderer, scales=(1.0, 2.0, 4.0),
                       n_windows=5, thr=None, dpi=170):
    """Mask-scale ablation grid, laid out exactly like ``sens_sweep._figure``.

    Every other figure uses the scale the checkpoint was trained on.  This one
    deliberately leaves it: ``spot_raster.raster(area_scale=s)`` widens the input
    Gaussian, and for a diffusion model that is a conditioning signal outside the
    training distribution -- the model has never seen a blob that big, so what it
    does with one is a property of its learned prior, not of the geometry.

    The titles print the honest numbers (``pred_px``, rim-free ``IoU``, and
    ``iou_best``) because the question is precisely whether "more dark pixels"
    also means "dark pixels on the spot".
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    thr = sr_config.SPOT_THR if thr is None else float(thr)
    rows = []
    for c in cases[:n_windows]:
        tok, z = TOKENS.get(c["window"], (None, None))
        if tok is None or c["_gt"] is None:
            continue
        row = dict(window=c["window"], frame=int(c["frame"]), gt=c["_gt"].copy(),
                   gt_px=int(c["gt_px"]), pred={}, metrics={})
        for sc in scales:
            r = renderer.render(tok, z, mask_scale=float(sc))
            pred = r["images_raw"][row["frame"]]
            fr = renderer.frame_spots(c["_gt"], pred, thr)
            row["pred"][float(sc)] = pred.copy()
            row["metrics"][float(sc)] = dict(
                pred_px=fr["pred_px"], iou=fr["iou"], iou_best=fr["iou_best"],
                contrast_matched=fr["contrast_matched"])
        rows.append(row)
    if not rows:
        return ""

    scales = [float(s) for s in scales]
    n = len(rows)
    fig, axes = plt.subplots(n, len(scales) + 1,
                             figsize=(2.35 * (len(scales) + 1), 2.35 * n))
    if n == 1:
        axes = axes[None]
    for i, c in enumerate(rows):
        ax = axes[i, 0]
        ax.imshow(c["gt"], cmap="gray", vmin=-1, vmax=0.2)
        ax.set_ylabel(f"{c['window']}\nf{int(c['frame']):02d}", fontsize=7,
                      rotation=0, ha="right", va="center")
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
            tag = "" if abs(sc - sr_config.RENDER_MASK_SCALE) < 1e-9 else "  (OOD)"
            ax.set_title(f"mask_scale {sc:g}{tag}   pred {m['pred_px']} px\n"
                         f"IoU* {iou:.3f}   IoU*best {ib:.3f}", fontsize=7)
        for a in axes[i]:
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle(
        "Sensitivity knob: a wider mask darkens more pixels but does not move "
        f"them onto the spot (thr {thr:+.2f}, rim-free).  "
        f"mask_scale {sr_config.RENDER_MASK_SCALE:g} is what the DDPM was trained "
        "on; the rest are a conditioning shift", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# --------------------------------------------------------------------- tables
def write_tables(cases, out_dir):
    """Per-window CSV + JSON, so every number in the figures is recoverable."""
    os.makedirs(out_dir, exist_ok=True)
    keys = ("window", "n", "n_written", "frame", "span_days", "amp", "flux_r2",
            "iou", "coverage", "gt_px", "pred_px", "iou_upstream",
            "contrast", "contrast_inner", "contrast_matched",
            "corr", "corr_flat", "corr_null", "iou_best", "thr_best",
            "psnr", "mae", "mask_cells", "min_inner", "ddim_steps")
    tag = f"summary{len(cases)}"
    csv_path = os.path.join(out_dir, tag + ".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(list(keys) + ["cmd_deg", "lat_deg", "area_msh", "flags"])
        for c in cases:
            w.writerow([c[k] for k in keys] + [
                ";".join(f"{s['cmd']:.1f}" for s in c["sources"]
                         if s["cmd"] is not None),
                ";".join(f"{s['lat']:.1f}" for s in c["sources"]
                         if s["lat"] is not None),
                ";".join(f"{s['area']:.0f}" for s in c["sources"]
                         if s["area"] is not None),
                ";".join(c["flags"]),
            ])

    scored = [c for c in cases if c["contrast"] is not None]
    inner = [c for c in cases if c["contrast_inner"] is not None]
    best = [c for c in cases if c["iou_best"] is not None]
    payload = dict(
        n_windows=len(cases),
        n_scorable=int(sum(1 for c in cases if c["gt_px_all"] >= MIN_GT_PX)),
        n_contrast=len(scored),
        first=cases[0]["window"] if cases else None,
        last=cases[-1]["window"] if cases else None,
        threshold=sr_config.SPOT_THR,
        metric_note=(
            "THREE contrast/IoU conventions exist and only the rim-free ones "
            "are spot scores.  (1) iou_upstream = frame_metrics IoU at "
            f"{sr_config.SPOT_THR:+.2f}; its disc is fill_holes(gt > -0.98), "
            "which includes the limb ring -- the only place the DDPM stage "
            "crosses the threshold -- so it is limb-dominated.  (2) iou and "
            "contrast_inner are the same quantities on the disc eroded by "
            "DDPMRenderer.RIM_ERODE px, which is what the figures use.  "
            "(3) contrast (contrast_frame) is frame_metrics' own "
            "pred(quiet) - pred(GT spot); also limb-inclusive.  "
            "contrast_matched draws the quiet reference from the GT spot's own "
            "annulus, so it is free of both the limb ring and the centre-to-"
            "limb gradient; that is the number quoted for localisation.  "
            "corr / corr_flat are Pearson r inside the rim-free disc, the "
            "latter after removing each image's radial profile; both are "
            "confounded by a shared azimuthal pattern, so compare them with "
            "corr_null, the leave-one-out score against OTHER windows' ground "
            "truth -- only the excess is evidence of localisation.  iou_best is "
            "the best rim-free IoU reachable by picking the threshold from the "
            "prediction's own percentiles; the gap between iou and iou_best is "
            "purely an amplitude-calibration gap.  DDPM-specific columns: "
            "pred_px is how many rim-free disc pixels sit below the threshold "
            "and min_inner is the darkest rim-free value the sampler emits, so "
            "the pair separates 'too shallow' from 'plenty dark, wrong place'."),
        iou_mean=(float(np.mean([c["iou"] for c in cases
                                 if c["iou"] is not None]))
                  if any(c["iou"] is not None for c in cases) else None),
        iou_upstream_mean=(float(np.mean(
            [c["iou_upstream"] for c in cases
             if c["iou_upstream"] is not None]))
            if any(c["iou_upstream"] is not None for c in cases) else None),
        contrast_mean=(float(np.mean([c["contrast"] for c in scored]))
                       if scored else None),
        contrast_inner_mean=(float(np.mean([c["contrast_inner"] for c in inner]))
                             if inner else None),
        contrast_matched_mean=(float(np.mean(
            [c["contrast_matched"] for c in cases
             if c["contrast_matched"] is not None]))
            if any(c["contrast_matched"] is not None for c in cases) else None),
        corr_mean=(float(np.mean([c["corr"] for c in cases
                                  if c["corr"] is not None]))
                   if any(c["corr"] is not None for c in cases) else None),
        corr_flat_mean=(float(np.mean([c["corr_flat"] for c in cases
                                       if c["corr_flat"] is not None]))
                        if any(c["corr_flat"] is not None for c in cases)
                        else None),
        corr_null_mean=(float(np.mean([c["corr_null"] for c in cases
                                       if c["corr_null"] is not None]))
                        if any(c["corr_null"] is not None for c in cases)
                        else None),
        iou_best_mean=(float(np.mean([c["iou_best"] for c in best]))
                       if best else None),
        pred_px_median=float(np.median([c["pred_px"] for c in cases])),
        pred_px_mean=float(np.mean([c["pred_px"] for c in cases])),
        n_pred_nonzero=int(sum(1 for c in cases if c["pred_px"] > 0)),
        min_inner_median=float(np.median([c["min_inner"] for c in cases])),
        min_inner_mean=float(np.mean([c["min_inner"] for c in cases])),
        n_reaching_thr=int(sum(1 for c in cases
                               if c["min_inner"] <= sr_config.SPOT_THR)),
        gt_px_median=float(np.median([c["gt_px"] for c in cases])),
        gt_px_max=int(max(c["gt_px"] for c in cases)) if cases else None,
        gt_px_all_median=float(np.median([c["gt_px_all"] for c in cases])),
        amp_median=float(np.median([c["amp"] for c in cases])),
        amp_out_of_domain=int(sum(
            1 for c in cases if c["amp"] > sr_config.AMP_IDENTIFIABLE)),
        flux_r2_mean=(float(np.mean([c["flux_r2"] for c in cases
                                     if c["flux_r2"] is not None]))
                      if any(c["flux_r2"] is not None for c in cases) else None),
        n_written_zero=int(sum(
            1 for c in cases if c["n"] > 0 and c["n_written"] == 0)),
        empty_mask=int(sum(1 for c in cases if c["mask_cells"] == 0)),
        windows=[{k: c[k] for k in keys if k != "window"} |
                 dict(window=c["window"],
                      start=c["start"].strftime("%Y-%m-%d %H:%M"),
                      sources=c["sources"], flags=c["flags"])
                 for c in cases],
    )
    json_path = os.path.join(out_dir, tag + ".json")
    sr_report.write_json(json_path, payload)
    return csv_path, json_path, payload


def _print_table(payload):
    print()
    print("=" * 78)
    print(f"{payload['n_windows']} windows, {payload['n_scorable']} with a "
          f"scorable GT spot, threshold {payload['threshold']:+.2f}")
    if payload["corr_mean"] is not None:
        print(f"  corr       mean {payload['corr_mean']:+.3f}  "
              f"rim-free Pearson r  |  null "
              + ("n/a (needs >=2 windows)"
                 if payload["corr_null_mean"] is None
                 else f"{payload['corr_null_mean']:+.3f}")
              + "  (other windows' GT)  <-- only the excess counts")
    if payload["corr_flat_mean"] is not None:
        print(f"  corr_flat  mean {payload['corr_flat_mean']:+.3f}  "
              f"radial profile removed")
    if payload["contrast_matched_mean"] is not None:
        print(f"  contrast   mean {payload['contrast_matched_mean']:+.3f}  "
              f"annulus-matched, rim-free  <-- the honest localisation score")
    if payload["contrast_inner_mean"] is not None:
        print(f"  contrast   mean {payload['contrast_inner_mean']:+.3f}  "
              f"rim-free, whole-disc reference")
    if payload["contrast_mean"] is not None:
        print(f"  contrast   mean {payload['contrast_mean']:+.3f}  "
              f"upstream frame_metrics (limb-inclusive, do not cite)")
    if payload["iou_best_mean"] is not None:
        print(f"  IoU best-threshold (rim-free, per-frame) "
              f"{payload['iou_best_mean']:.3f}   <-- pure amplitude gap")
    print(f"  IoU upstream frame_metrics  "
          + ("n/a" if payload["iou_upstream_mean"] is None
             else f"{payload['iou_upstream_mean']:.3f}")
          + "   <-- limb-dominated, NOT a spot score")
    print(f"  IoU rim-free at thr          "
          + ("n/a" if payload["iou_mean"] is None
             else f"{payload['iou_mean']:.3f}")
          + "   <-- ~0: the prediction never gets that dark")
    print(f"  GT spot px   median {payload['gt_px_median']:.0f}, "
          f"max {payload['gt_px_max']}  |  pred spot px median "
          f"{payload['pred_px_median']:.0f}, mean {payload['pred_px_mean']:.1f} "
          f"({payload['n_pred_nonzero']}/{payload['n_windows']} windows > 0)")
    print(f"  deepest rim-free value   median {payload['min_inner_median']:+.3f}, "
          f"mean {payload['min_inner_mean']:+.3f}  |  "
          f"{payload['n_reaching_thr']}/{payload['n_windows']} windows cross "
          f"{sr_config.SPOT_THR:+.2f}")
    print("  flux R^2   mean "
          + ("n/a" if payload["flux_r2_mean"] is None
             else f"{payload['flux_r2_mean']:.3f}"))
    print(f"  amplitude  median {payload['amp_median']:.2e}, "
          f"{payload['amp_out_of_domain']} window(s) above the "
          f"{sr_config.AMP_IDENTIFIABLE:.1e} limit")
    print(f"  N found but blocked by the mu/SNR gate: "
          f"{payload['n_written_zero']} window(s)")
    print(f"  empty spot mask: {payload['empty_mask']} window(s)")
    print("=" * 78)


# ------------------------------------------------------------------ reference
def stems_from_reference(folder: str) -> list[str]:
    """Window stems out of a sibling project's ``summary*.json``.

    Used to make this sheet cover *exactly* the windows of
    ``SunspotsReconstruct/out/figures30``: the dates are read from that run's own
    summary instead of being re-derived, because ``_spread`` over a split is only
    stable while nobody reorders the split listing.
    """
    cand = sorted(f for f in os.listdir(folder)
                  if f.startswith("summary") and f.endswith(".json"))
    if not cand:
        raise SystemExit(f"no summary*.json in {folder}")
    with open(os.path.join(folder, cand[0]), "r", encoding="utf-8") as fh:
        data = json.load(fh)
    rows = data["windows"] if isinstance(data, dict) else data
    stems = [r["window"] for r in rows]
    print(f"reference: {os.path.join(folder, cand[0])}  ({len(stems)} windows)")
    return stems


def probe_split(stems: list[str], preset: str) -> str:
    """Which split holds these windows (a reference sheet may mix both)."""
    from . import sr_window

    root = sr_config.resolve_data_root(preset)
    for split in ("validation", "training"):
        if all(sr_window.window_exists(root, split, s, preset) for s in stems):
            return split
    raise SystemExit("windows are not all in one split; pass --split explicitly")


# ------------------------------------------------------------------------ cli
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30, help="how many windows")
    ap.add_argument("--split", default="auto",
                    choices=("auto", "training", "validation"),
                    help="'auto' probes the split of --windows / --windows-from")
    ap.add_argument("--preset", default=sr_config.DEFAULT_PRESET)
    ap.add_argument("--out", default=os.path.join(sr_config.OUT_DIR, "figures30"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mask-scale", type=float,
                    default=sr_config.RENDER_MASK_SCALE,
                    help="spot_raster area_scale; must match what the checkpoint "
                         "was trained with (default %(default)s)")
    ap.add_argument("--ddpm-steps", type=int, default=sr_config.RENDER_STEPS,
                    help="DDIM sampling steps (default %(default)s)")
    ap.add_argument("--seed", type=int, default=sr_config.RENDER_SEED,
                    help="sampler seed (default %(default)s)")
    ap.add_argument("--seed-avg", type=int, default=sr_config.RENDER_SEED_AVG,
                    help="average N deterministic draws per frame; >1 shrinks "
                         "the rendered spot area (default %(default)s)")
    ap.add_argument("--thr", type=float, default=sr_config.SPOT_THR)
    ap.add_argument("--dpi", type=int, default=190)
    ap.add_argument("--row-in", type=float, default=1.78,
                    help="inch per row in fig2")
    ap.add_argument("--no-gt", action="store_true",
                    help="skip the ground-truth comparison (fig2 columns 2-3 empty)")
    ap.add_argument("--targets", default="fig1,fig2,fig3,fig4,fig5",
                    help="comma separated subset of fig1..fig5")
    ap.add_argument("--date-from", default=None, metavar="YYYYMMDD",
                    help="keep windows whose start date is >= this")
    ap.add_argument("--date-to", default=None, metavar="YYYYMMDD",
                    help="keep windows whose start date is <= this")
    ap.add_argument("--label", default="",
                    help="short regime name printed in the figure headers, "
                         "e.g. 'solar-cycle trough (2020)'")
    ap.add_argument("--windows", default="",
                    help="comma separated stems, bypassing the split listing")
    ap.add_argument("--windows-from", default="",
                    help="a folder holding summary*.json (e.g. the reference "
                         "SunspotsReconstruct/out/figures30); its window list is "
                         "used verbatim")
    ap.add_argument("--max-amp", type=float, default=None, metavar="AMP",
                    help="keep only windows whose light-curve amplitude "
                         "(p99-p1 of dF_rel) is <= AMP; 3e-4 sits below the "
                         "report_v2 training median of 3.1e-4")
    ap.add_argument("--min-gt-px", type=int, default=None, metavar="N",
                    help="keep only windows with at least N rim-free ground-truth "
                         "spot pixels on their best frame.  Needed together with "
                         "--max-amp: quiet windows on their own are the 2020 "
                         "trough, which has no spot at all to reconstruct")
    ap.add_argument("--figure-scales", default="1,2,4",
                    help="mask_scale values drawn in fig5 (default %(default)s)")
    ap.add_argument("--figure-windows", type=int, default=5,
                    help="how many windows fig5 draws (default %(default)s)")
    args = ap.parse_args(argv)

    sr_paths.setup()
    want = {s.strip() for s in args.targets.split(",") if s.strip()}
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    explicit = [s.strip() for s in args.windows.split(",") if s.strip()] or None
    if not explicit and args.windows_from:
        if not os.path.isdir(args.windows_from):
            raise SystemExit(f"--windows-from is not a folder: "
                             f"{args.windows_from}")
        explicit = stems_from_reference(args.windows_from)
        args.n = len(explicit)
    split = (args.split if args.split != "auto"
             else (probe_split(explicit, args.preset) if explicit
                   else "validation"))
    if args.split == "auto":
        print(f"split     : {split} (probed)")

    cases = collect(args.n, split, args.preset, out_dir, args.device,
                    args.mask_scale, args.no_gt, date_from=args.date_from,
                    date_to=args.date_to, stems=explicit,
                    max_amp=args.max_amp, min_gt_px=args.min_gt_px,
                    ddim_steps=args.ddpm_steps, seed=args.seed,
                    seed_avg=args.seed_avg)
    csv_path, json_path, payload = write_tables(cases, out_dir)
    _print_table(payload)

    made = []
    if "fig1" in want:
        made.append(fig_light_curves(
            cases, os.path.join(out_dir, "fig1_light_curves.png"),
            dpi=args.dpi, label=args.label))
    if "fig2" in want:
        made.append(fig_lightcurve_to_image(
            cases, os.path.join(out_dir, "fig2_lightcurve_to_image.png"),
            dpi=args.dpi, row_in=args.row_in, thr=args.thr, split=split,
            label=args.label))
    if "fig3" in want:
        made.append(fig_parameters(
            cases, os.path.join(out_dir, "fig3_recovered_parameters.png"),
            dpi=args.dpi, label=args.label))
    if "fig4" in want:
        made.append(fig_diagnostics(
            cases, os.path.join(out_dir, "fig4_diagnostics.png"), dpi=args.dpi,
            label=args.label))
    if "fig5" in want and RENDERER[0] is not None:
        scales = tuple(float(v) for v in args.figure_scales.split(",") if v.strip())
        p = fig_scale_ablation(
            cases, os.path.join(out_dir, "fig5_scale_ablation.png"),
            RENDERER[0], scales=scales, n_windows=args.figure_windows,
            thr=args.thr)
        if p:
            made.append(p)

    print()
    for p in made:
        size = os.path.getsize(p) / 1e6
        print(f"  {p}   ({size:.1f} MB)")
    print(f"  {csv_path}")
    print(f"  {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
