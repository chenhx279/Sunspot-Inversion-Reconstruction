# -*- coding: utf-8 -*-
"""Validity gates and the human-readable report.

The chain light-curve -> PINN -> renderer is plumbing, and the plumbing is exact.
The *numbers* travelling through it are not equally trustworthy, and the two
upstream projects documented why:

* the PINN's Fisher bounds on a single window make ``lon`` (±82°) and ``lat``
  (±143°) unidentifiable -- ``pinn_lc/README.md`` §6;
* the PINN was calibrated on 56-frame windows of a solar-minimum period
  (2017-2021, ``p90(dF_rel) = 5.4e-5``), while the U-Net's dataset is
  2021-2024 near maximum where the deficit is 10-20x larger;
* the parametric family's latitude comes from a 5-point grid, so a value of
  exactly ±30° or ±15° is a grid point, not a measurement.

Every one of those becomes an explicit flag instead of a silent caveat, and the
console summary prints the flags that actually fired.
"""
from __future__ import annotations

import json
import math

import numpy as np

from . import sr_config


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, np.integer)):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


# ---------------------------------------------------------------------- gates
def evaluate_gates(window, pinn: dict, render: dict,
                   comparison: dict | None) -> list[dict]:
    """Return ``[{code, level, message}]``; level is ``info``/``warn``/``error``."""
    flags: list[dict] = []

    def add(code, level, message):
        flags.append(dict(code=code, level=level, message=message))

    deficit = window.deficit
    amp = float(np.percentile(deficit, 99) - np.percentile(deficit, 1))
    dmax = float(np.abs(deficit).max())

    # ---- 1. is the PINN being asked to work inside its calibration domain?
    if amp > sr_config.AMP_IDENTIFIABLE:
        add("amplitude_out_of_domain", "warn",
            f"window activity p99-p1 = {amp:.2e} exceeds the "
            f"{sr_config.AMP_IDENTIFIABLE:.1e} identifiability limit; the "
            f"number of spots and the areas are LOWER BOUNDS, not exact values")
    if dmax > sr_config.PINN_DOMAIN_MAX:
        add("deficit_beyond_calibration", "warn",
            f"max |dF_rel| = {dmax:.2e} vs {sr_config.PINN_DOMAIN_MAX:.2e} "
            f"seen during PINN calibration (p90 {sr_config.PINN_DOMAIN_P90:.1e}) "
            f"-- the inversion is extrapolating")
    if window.span_days < sr_config.PINN_DOMAIN_DAYS:
        add("short_window", "info",
            f"window spans {window.span_days:.1f} d "
            f"({window.T} frames x {window.step_hours:g} h) vs "
            f"{sr_config.PINN_DOMAIN_DAYS:.0f} d during PINN calibration; the "
            f"temporal redundancy the PINN relies on is largely absent")

    # ---- 2. did the inversion actually converge / is N meaningful?
    if pinn["collapsed"]:
        add("sources_collapsed", "warn",
            "two recovered sources are closer than the minimum separation; "
            "treat this as one source")
    if not pinn["n_identifiable"]:
        add("n_not_identifiable", "warn",
            f"N = {pinn['n']} is a lower bound (activity-adaptive criterion)")
    if pinn["n_ambiguous"]:
        add("n_ambiguous", "info",
            f"N is uncertain within {pinn['n_band']}")
    if (pinn["flux_r2"] is not None) and pinn["flux_r2"] < 0.5:
        add("poor_flux_fit", "warn",
            f"light-curve fit R^2 = {pinn['flux_r2']:.3f}; the recovered "
            f"parameters do not explain the input curve")

    # ---- 3. positions
    if pinn["sources"]:
        undet = [s["index"] for s in pinn["sources"] if not s["lat_determined"]]
        if undet:
            add("latitude_not_determined", "warn",
                f"latitude is not determined for source(s) {undet} "
                f"(grid value or 1-sigma > 15 deg)")
        grid = [s["index"] for s in pinn["sources"]
                if s["lat_deg"] is not None
                and any(abs(abs(s["lat_deg"]) - abs(g)) < 1e-6
                        for g in sr_config.COUNT_LAT_GRID)]
        if grid:
            add("latitude_on_grid_point", "warn",
                f"latitude of source(s) {grid} sits exactly on the search grid "
                f"{sr_config.COUNT_LAT_GRID}; it is a boundary, not a fit")
        near_limb = [s["index"] for s in pinn["sources"]
                     if s["mu"] is not None and s["mu"] < 0.2]
        if near_limb:
            add("source_near_limb", "info",
                f"source(s) {near_limb} have mu < 0.2: almost edge-on, so the "
                f"area/position pair is poorly constrained")

    # ---- 4. did anything survive the visibility/detectability gates?
    if pinn["n"] > 0 and pinn["n_written"] == 0:
        add("tokens_empty_despite_sources", "error",
            f"the PINN found {pinn['n']} source(s) but none passed the "
            f"mu > {sr_config.PINN_MU_MIN:g} / SNR > {sr_config.PINN_SNR_MIN:g} "
            f"gates, so the renderer receives an empty mask and returns a "
            f"spotless disk. This is the failure mode sora_bridge/README.md "
            f"\u00a75.1 warns about: the light curve shows a deficit that the "
            f"image will not")
    if render["mask_nonzero_cells"] == 0:
        add("mask_empty", "warn",
            "spot mask is empty: the reconstruction is a quiet-Sun disk "
            "regardless of the light curve amplitude")

    # ---- 5. renderer health
    if abs(render["sky_raw"] + 1.0) > 0.05:
        add("sky_repaired", "info",
            f"off-disc sky was {render['sky_raw']:+.3f} before the correction "
            f"(expected -1.000); it was pinned to {render['sky_fixed']:+.3f}")

    # ---- 6. agreement with ground truth, when it exists
    if comparison and comparison.get("iou_mean") is not None:
        lvl = "info" if comparison["iou_mean"] > 0.2 else "warn"
        add("gt_comparison", lvl,
            f"vs ground truth: IoU {comparison['iou_mean']:.3f}, "
            f"contrast {comparison['contrast_mean']:+.3f}, "
            f"disc PSNR {comparison['psnr_disc']:.2f} dB")
    return flags


# ---------------------------------------------------------------------- print
_LEVEL_MARK = {"info": "  ", "warn": " !", "error": "!!"}


def format_summary(window, pinn: dict, render: dict, flags: list[dict],
                   comparison: dict | None = None) -> str:
    lines = []
    lines.append("=" * 78)
    lines.append(f"window {window.name}   T={window.T}   "
                 f"preset={window.preset}   span={window.span_days:.2f} d")
    d = window.deficit
    lines.append(f"  light curve (dF_rel): med {np.median(d):+.3e}  "
                 f"min {d.min():+.3e}  max {d.max():+.3e}")
    lines.append("")
    lines.append("STAGE 1  light curve -> parameters   (PINN)")
    lines.append(f"  profile={pinn['profile']}  ckpt={pinn['checkpoint'] or '-'}  "
                 f"device={pinn['device']}")
    lines.append(f"  N={pinn['n']}  model={pinn['source_model']}  "
                 f"count_hat={pinn['n_count_hat']}  "
                 f"P={_f(pinn['n_confidence'], '.2f')}  "
                 f"band={pinn['n_band']}")
    lines.append(f"  fit R^2={_f(pinn['flux_r2'], '.3f')}  "
                 f"chi2/dof={_f(pinn['chi2_per_dof'], '.2f')}  "
                 f"sigma={_f(pinn['sigma_obs'], '.2e')}")
    if pinn["sources"]:
        lines.append(f"  {'#':>2} {'CMD':>8} {'lat':>8} {'A_msh':>10} "
                     f"{'mu':>6} {'sig_lon':>8} {'sig_lat':>8}  lat_ok")
        for s in pinn["sources"]:
            lines.append(
                f"  {s['index']:>2} {_f(s['cmd_deg'], '8.1f')} "
                f"{_f(s['lat_deg'], '8.1f')} {_f(s['area_msh'], '10.0f')} "
                f"{_f(s['mu'], '6.2f')} {_f(s['sigma_lon_deg'], '8.1f')} "
                f"{_f(s['sigma_lat_deg'], '8.1f')}  "
                f"{'yes' if s['lat_determined'] else 'no'}")
    else:
        lines.append("  (no sources)")
    lines.append(f"  tokens written: {pinn['n_written']} source(s); "
                 f"occupied slots per frame "
                 f"{_hist(pinn['tokens_written_per_frame'])}")
    lines.append("")
    lines.append("STAGE 2  parameters -> image        (pixel DDPM)")
    lines.append(f"  ckpt={render['checkpoint']}  params={render['n_params']:,}  "
                 f"mask_scale={render['mask_scale']:g}  "
                 f"DDIM {render.get('ddim_steps', '?')} steps  "
                 f"seed={render.get('sampler_seed')}{_seed_avg(render)}")
    lines.append(f"  mask non-zero cells={render['mask_nonzero_cells']}  "
                 f"sky {render['sky_raw']:+.3f} -> {render['sky_fixed']:+.3f}  "
                 f"disc mean={render['disc_mean_pred']:+.4f}")
    if comparison:
        lines.append(f"  vs ground truth: IoU={_f(comparison['iou_mean'], '.3f')}  "
                     f"contrast={_f(comparison['contrast_mean'], '+.3f')}  "
                     f"MAE={comparison['mae_disc']:.4f}  "
                     f"PSNR={comparison['psnr_disc']:.2f} dB  "
                     f"({comparison['frames_with_gt_spot']} frames with a spot)")
    lines.append("")
    if flags:
        lines.append("VALIDITY")
        for f in flags:
            lines.append(f" {_LEVEL_MARK.get(f['level'], '  ')} [{f['code']}] "
                         f"{f['message']}")
    else:
        lines.append("VALIDITY\n   (no flags)")
    lines.append("=" * 78)
    return "\n".join(lines)


def _f(v, spec: str) -> str:
    if v is None:
        return "n/a"
    try:
        return format(float(v), spec)
    except (TypeError, ValueError):
        return "n/a"


def _hist(counts) -> str:
    if not counts:
        return "n/a"
    arr = np.asarray(counts)
    if arr.min() == arr.max():
        return f"{int(arr[0])} (all frames)"
    return f"{int(arr.min())}..{int(arr.max())}"


def _seed_avg(render: dict) -> str:
    """``" (mean of N draws)"`` when the renderer averaged draws, else ``""``."""
    n = int(render.get("sampler_seed_avg") or 1)
    return f" (mean of {n} draws)" if n > 1 else ""


def write_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(obj), fh, indent=2, ensure_ascii=False)
