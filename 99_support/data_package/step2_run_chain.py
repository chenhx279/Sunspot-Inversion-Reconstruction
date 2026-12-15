# -*- coding: utf-8 -*-
"""Step 2: run the SunspotsReconstruct chain on the 10 Kepler-17 windows.

Why this does not call ``viz_30.collect``
----------------------------------------
It was the obvious choice -- the solar figure sets were produced by it, and
re-using it would guarantee identical bookkeeping.  It cannot be used here,
because its **no-ground-truth branch is broken**::

    fr = (... if r.gt is not None else dict(
        gt_px=..., pred_px=0, inter_px=0, iou=None, coverage=None,
        contrast_inner=None, corr=None, iou_best=None, thr_best=None))

``contrast_matched`` and ``corr_flat`` are missing from that literal and the case
dict twenty lines below reads both, so ``collect(..., no_gt=True)`` raises
``KeyError``.  The solar sets never hit it: every one of them had HMI frames.

Rather than edit ``SunspotsReconstruct``, this module carries a local ``collect``
that builds the *same* case dict -- same keys, same representative-frame rule
(most rim-free ground-truth spot pixels, falling back to most predicted spot
pixels when there is no truth) -- and fills the two missing metrics with ``None``
honestly.  ``step3`` then hands the result to the real ``viz_30`` drawing
functions, which is where the layout actually comes from.

``preset="kepler17"``
    Registered by ``k17_common.prepare()`` from ``kepler17_preset.json``.
``no ground truth``
    Kepler-17 is not resolved: there is no 240x240 image of its surface, so every
    ground-truth-dependent quantity (fig2 column 2, all of fig4) has nothing to
    compare against.  Rather than inventing a proxy, those fields stay ``None``
    and fig2 draws its own "no ground truth for this window" placeholder.

``mask_scale=2`` matches ``figures15_rising_s2`` so the two sets differ only in
the star.

Amplitude de-scaling
--------------------
``step1`` writes each window with an ``amp_scale`` k: the preset maps ``z`` onto
``k * deficit`` so the PINN inverts a signal inside its calibration domain.  It
is exactly one number and it is undone here -- ``deficit``, ``amp`` and every
source area are divided by k before anything downstream sees them, so the CSV
and the figures stay in physical units.  ``flux_r2`` needs no correction: it is
a ratio of sums of squares, and both the data and the fit scale by k, so k
cancels.  At k=1 this file behaves exactly as before.

Outputs
-------
``work/cases/``            ``cases.json`` + ``cases.npz`` for step3
``work/step2_report.json`` per-window parameters, flags and the chain timings
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

import k17_common as K
import k17_cases as KC

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CASES_DIR = os.path.join(K.WORK, "cases")

#: The spot-token table's own ceiling on ``norm_area_msh``; anything larger is
#: clipped by ``sora_bridge.format.norm_area_msh`` before it is ever written.
TOKEN_AREA_CAP = 3.0


def _physical_tokens(tokens, inv: float):
    """Rewrite the area column from scaled back to physical spot size.

    ``sora_bridge.format`` encodes ``area_n = clip(sqrt(A_msh / P99), 0, 3)``, so
    the deficit scale ``k`` enters the token as ``sqrt``: the PINN reports
    ``A_scaled = k * A_phys`` and the token the renderer would see is therefore
    ``sqrt(k)`` too small.  Multiplying by ``sqrt(1/k)`` and clipping reproduces,
    exactly, the token the *physical* area would have produced -- including the
    case where both saturate the cap, which is what happens for Kepler-17.

    Without this the U-Net is handed a spot 30x smaller than the star actually
    has and renders a clean disc.
    """
    out = np.asarray(tokens, np.float32).copy()
    if inv == 1.0 or out.ndim != 2:
        return out
    areas = out[:, 3::3]
    np.minimum(areas * np.float32(np.sqrt(inv)), TOKEN_AREA_CAP, out=areas)
    return out


def collect(stems, preset, device, mask_scale, out_dir, n_max=None):
    """One record per window, with the same schema ``viz_30.collect`` produces."""
    from SunspotsReconstruct import sr_config, sr_window
    from SunspotsReconstruct.sr_pipeline import LightCurveReconstructor

    root = sr_config.resolve_data_root(preset)
    thr = sr_config.SPOT_THR
    kw = {} if n_max is None else dict(n_max=int(n_max))
    recon = LightCurveReconstructor(device=device, mask_scale=mask_scale, **kw)
    cases = []
    for i, stem in enumerate(stems):
        path = os.path.join(root, K.SPLIT, "brightness", "L16-S8", stem + ".npz")
        w = sr_window.from_npz(path, preset=preset)
        # ``amp_scale`` is written by step1: the preset maps ``z`` onto
        # k * deficit, so everything the PINN returns is k times too small and
        # must be divided back to physical units here.
        with np.load(path) as zf:
            scale = float(zf["amp_scale"]) if "amp_scale" in zf.files else 1.0
        inv = 1.0 / scale if scale > 0 else 1.0
        r = recon.run(w, out_dir=os.path.join(out_dir, "windows", stem),
                      save=False, with_gt=False)

        # Representative frame.  With no truth image the only available stand-in
        # is the frame where the prediction itself shows the most spot, which is
        # the same fallback ``viz_30.collect`` uses.
        if r.gt is not None:
            raise SystemExit(f"{stem}: a Kepler-17 window cannot have a "
                             f"ground-truth image, but one was loaded")

        # ``r.render`` was produced from the *scaled* tokens, so it under-sizes
        # every spot by sqrt(k).  Rebuild the tokens at physical scale and render
        # once more; from here on ``render`` is what the figures use.
        toks = _physical_tokens(r.pinn["_tokens"], inv)
        render = recon.renderer.render(toks, w.z)

        per_frame = np.array([int(recon.renderer.spots(
            render["images"][k], thr).sum())
            for k in range(render["images"].shape[0])])
        f = int(np.argmax(per_frame))
        pred_px = int(per_frame[f])
        # ``write_tables`` does ``np.median([c["amp"] ...])`` and a comparison
        # against the calibration limit, so this must be a float and never None.
        # Report the *physical* amplitude, not the scaled one the PINN saw.
        deficit = np.asarray(w.deficit, float) * inv
        amp = (float(r.pinn["activity_amp"]) * inv
               if r.pinn.get("activity_amp") is not None
               else float(np.percentile(deficit, 99)
                          - np.percentile(deficit, 1)))

        # How much of the spot-token table is pinned at its 3.0 cap.  The table
        # encodes ``clip(sqrt(area_msh / P99_A_SPOT_MSH), 0, 3)``, i.e. it cannot
        # express anything above 9 * 1191 MSH; Kepler-17's sources are 20-110
        # times that, so this is expected to be near 100 % and is the one part of
        # the chain the amplitude fix cannot repair.
        area_n = toks[:, 3::3].reshape(-1)
        area_n = area_n[area_n > 0]
        token_sat = float(np.mean(area_n >= 3.0 - 1e-6)) if area_n.size else 0.0

        case = dict(
            window=w.name,
            start=_parse_ts(w.timestamps[0]),
            t_hours=(np.arange(w.T) * w.step_hours).tolist(),
            deficit=deficit.tolist(),
            span_days=float(w.span_days),
            n=int(r.pinn["n"]),
            n_written=int(r.pinn["n_written"]),
            amp=amp,
            amp_scale=float(scale),
            token_sat=token_sat,
            flux_r2=r.pinn["flux_r2"],
            sources=[dict(cmd=c["cmd_deg"], lat=c["lat_deg"],
                          area=(None if c["area_msh"] is None
                                else c["area_msh"] * inv),
                          mu=c["mu"],
                          umbra=(None if c["area_umbra_msh"] is None
                                 else c["area_umbra_msh"] * inv),
                          lat_ok=bool(c["lat_determined"]))
                     for c in r.pinn["sources"]],
            flags=[c["code"] for c in r.flags],
            frame=f,
            # Every ground-truth-dependent quantity is None, not zero: zero would
            # read as "the model missed it" when in fact there is nothing there.
            gt_px=0,
            gt_px_all=0,
            pred_px=pred_px,
            inter_px=0,
            mask_cells=int(render["mask_nonzero_cells"]),
            iou=None,
            coverage=None,
            iou_upstream=None,
            contrast_frame=None,
            contrast=None,
            contrast_inner=None,
            contrast_matched=None,
            corr=None,
            corr_flat=None,
            corr_null=None,
            iou_best=None,
            thr_best=None,
            psnr=None,
            mae=None,
            # what the mask-scale figure needs
            _tokens=toks,
            _z=np.array(w.z, np.float32),
            _gt=None,                      # fig2 draws its own placeholder
            _pred=render["images"][f].copy(),
            _raw=render["images_raw"][f].copy(),
            _mask=render["masks"][f].copy(),
        )
        cases.append(case)
        print(f"[{i + 1}/{len(stems)}] {w.name}  f{f:02d}  N={case['n']}  "
              f"amp={amp:.1e}  k={scale:.3g}  pred_px={pred_px}  "
              f"tok_sat={token_sat * 100:.0f}%  "
              f"R2={case['flux_r2']:.3f}", flush=True)
        del r
    return cases


def _parse_ts(ts):
    import datetime as _dt
    return _dt.datetime.strptime(str(ts).strip(), "%Y%m%d_%H%M%S")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mask-scale", type=float, default=2.0,
                    help="build_spot_mask area_scale; 2 matches figures15_rising_s2")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-max", type=int, default=0,
                    help="override PINN_N_MAX (default: the configured value)")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N windows, for a quick probe")
    ap.add_argument("--only", default="", help="comma separated window stems")
    args = ap.parse_args(argv)

    K.ensure_dirs()
    preset = K.prepare()
    print(f"preset {K.PRESET_NAME}: mean {preset['mean']:.6f}  "
          f"std {preset['std']:.6f}  reference {preset['reference']}")
    print(f"data root {preset['data_root']}")

    from SunspotsReconstruct import sr_config, sr_paths, viz_30
    sr_paths.setup()
    stems = _window_list(args)
    if not stems:
        raise SystemExit(f"no windows in {K.BRIGHT_DIR}; run step1 first")
    print(f"{len(stems)} windows: {stems[0]} .. {stems[-1]}")

    t0 = time.time()
    cases = collect(stems, K.PRESET_NAME, args.device, args.mask_scale, CASES_DIR,
                    n_max=(args.n_max or None))
    elapsed = time.time() - t0
    if len(cases) != len(stems):
        raise SystemExit(f"chain returned {len(cases)} cases for {len(stems)} windows")

    jpath, npath = KC.save(cases, CASES_DIR)
    csv_path, json_path, payload = viz_30.write_tables(cases, CASES_DIR)
    viz_30._print_table(payload)

    limits = K.solar_limits()
    scales = [c.get("amp_scale", 1.0) for c in cases]
    report = dict(
        star=K.STAR, preset=K.PRESET_NAME, mask_scale=args.mask_scale,
        n_max=(args.n_max or None), amp_scale=scales,
        token_sat=[c.get("token_sat") for c in cases],
        no_gt=True, out_dir=CASES_DIR, elapsed_s=round(elapsed, 1),
        solar_limits=limits,
        cases=dict(json=jpath, npz=npath, csv=csv_path, summary_json=json_path),
        summary=payload,
        windows=[_row(c) for c in cases],
    )
    path = os.path.join(K.WORK, "step2_report.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=str)

    over = sum(1 for c in cases
               if (c.get("amp") or 0) > limits["amp_identifiable"])
    n_spot = sum(1 for c in cases if c["pred_px"] > 0)
    sat = [c.get("token_sat") or 0.0 for c in cases]
    print(f"\nchain finished in {elapsed:.0f}s")
    print(f"  amp scale k = {scales[0]:.4g}; token table saturated in "
          f"{np.mean(sat) * 100:.0f}% of the written slots "
          f"(100% at k=1 means the U-Net saw one constant mask)")
    print(f"  {over}/{len(cases)} windows above the solar identifiability limit "
          f"({limits['amp_identifiable']:.1e})")
    print(f"  {n_spot}/{len(cases)} windows have at least one predicted spot pixel "
          f"at {limits['spot_thr']:+.2f}")
    print(f"  -> {path}")
    print(f"  -> {CASES_DIR}")
    return 0


def _window_list(args) -> list[str]:
    from SunspotsReconstruct import sr_window
    stems = sr_window.list_windows(K.DS_ROOT, K.SPLIT)
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        stems = [s for s in stems if s in want]
        if not stems:
            raise SystemExit(f"--only matched none of {len(stems)} windows")
    if args.limit:
        stems = stems[:args.limit]
    return stems


def _row(c: dict) -> dict:
    """The scalars a reader needs to argue with the result."""
    keep = ("window", "frame", "n", "n_written", "amp", "amp_scale",
            "token_sat", "flux_r2", "span_days", "mask_cells", "pred_px")
    row = {k: c.get(k) for k in keep}
    row["sources"] = c.get("sources")
    row["flags"] = c.get("flags")
    return row


if __name__ == "__main__":
    raise SystemExit(main())
