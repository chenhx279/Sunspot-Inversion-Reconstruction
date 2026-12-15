# -*- coding: utf-8 -*-
"""Step 2b: run the *same* Kepler-17 windows through the DDPM renderer.

Why this file exists
--------------------
``step2_run_chain.py`` only runs the supervised U-Net renderer
(``SunspotsReconstruct``).  The solar comparison in the final report shows the
two renderers fail in complementary ways -- the U-Net draws too shallow, the
pixel DDPM draws dark but at the wrong place -- so the Kepler-17 extension is
only interpretable if both renderers see the same stellar windows.  This script
supplies the missing half.

What is deliberately identical to ``step2``
-------------------------------------------
* the window list, the preset (``kepler17``), the amplitude de-scaling
  (``amp_scale`` -> ``1/k``) and the physical-token rebuild, so the two runs
  differ *only* in the renderer;
* the case schema, so ``step3``/``viz_30`` drawing code keeps working;
* ``mask_scale=2``, matching ``figures15_rising_s2`` and the U-Net run.

What differs
------------
``SunspotsReconstruct_DDPM.LightCurveReconstructor`` in place of
``SunspotsReconstruct.LightCurveReconstructor``, plus a second geometry patch:
``k17_common.install_geometry()`` patches ``SunspotsReconstruct.sr_window``
only, and the DDPM package carries its own copy of that module.

One further knob has no counterpart in the U-Net run: ``--area-div`` (default
``5``).  Kepler-17 spot areas are tens of times the solar P99 that defines the
token scale, so at ``1.0`` almost every token slot sits on the rasteriser's
hard cap and the renderer only ever sees maximum-size blobs.  Dividing the area
token before rasterising keeps the mask inside the training range; the areas
written into the case table stay physical either way.

Outputs
-------
``work/cases_ddpm/``        ``cases.json`` + ``cases.npz``
``work/step2b_report.json`` per-window rows + aggregate statistics
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time

import numpy as np

import k17_common as K
import k17_cases as KC

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CASES_DIR = os.path.join(K.WORK, "cases_ddpm")
TOKEN_AREA_CAP = 3.0


def register_for_ddpm() -> dict:
    """Install the ``kepler17`` preset and geometry in the DDPM package.

    ``k17_common.prepare()`` already did this for ``SunspotsReconstruct``.  The
    DDPM package is a byte-for-byte copy with its own module namespace, so both
    have to be told about the star.
    """
    from SunspotsReconstruct_DDPM import sr_config as C, sr_paths as P, sr_window as W

    P.setup()
    with open(K.PRESET_JSON, "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    C.PRESETS[K.PRESET_NAME] = dict(
        kind="absolute_intensity",
        reference=1.0,
        mean=float(meta["mean"]),
        std=float(meta["std"]),
        data_root=K.DS_ROOT,
        provenance=K.PRESET_JSON,
        year_span=(2010, 2010),
        note=f"{K.STAR}: ARC2 relative flux, rotation period {K.P_ROT_DAYS} d",
    )

    if not getattr(W.LightCurveWindow, "_k17_patched", False):
        W.LightCurveWindow.geometry = K._k17_geometry
        W.LightCurveWindow._k17_patched = True
    return C.get_preset(K.PRESET_NAME)


def physical_tokens(tokens, inv: float, area_div: float = 1.0):
    """Undo the ``sqrt`` the amplitude scaling put into the area column.

    ``area_div`` then shrinks the area column *before* the renderer sees it.
    Kepler-17 spot areas are tens of times the solar P99 that sets the token
    scale, so a bright-star window arrives with almost every slot pinned at the
    rasteriser's hard cap (``min(area_n, 3.0)``) and the mask is a set of
    maximum-sigma blobs -- the black disc in the old Fig. 5-1.  Dividing the
    token keeps the recovered areas in the case table physical while handing the
    renderer a mask inside the size range it was trained on.
    """
    out = np.asarray(tokens, np.float32).copy()
    if out.ndim != 2:
        return out
    areas = out[:, 3::3]
    gain = np.float32(np.sqrt(inv) / max(float(area_div), 1e-9))
    np.minimum(areas * gain, TOKEN_AREA_CAP, out=areas)
    return out


def collect(stems, device, mask_scale, out_dir, n_max=None, area_div=1.0):
    from SunspotsReconstruct_DDPM import sr_config, sr_window
    from SunspotsReconstruct_DDPM.sr_pipeline import LightCurveReconstructor

    thr = sr_config.SPOT_THR
    kw = {} if n_max is None else dict(n_max=int(n_max))
    recon = LightCurveReconstructor(device=device, mask_scale=mask_scale, **kw)

    cases = []
    for i, stem in enumerate(stems):
        path = os.path.join(K.BRIGHT_DIR, stem + ".npz")
        w = sr_window.from_npz(path, preset=K.PRESET_NAME)
        with np.load(path) as zf:
            scale = float(zf["amp_scale"]) if "amp_scale" in zf.files else 1.0
        inv = 1.0 / scale if scale > 0 else 1.0

        r = recon.run(w, out_dir=os.path.join(out_dir, "windows", stem),
                      save=False, with_gt=False)
        if r.gt is not None:
            raise SystemExit(f"{stem}: Kepler-17 window cannot have a truth image")

        toks = physical_tokens(r.pinn["_tokens"], inv, area_div)
        render = recon.renderer.render(toks, w.z)

        per_frame = np.array([int(recon.renderer.spots(
            render["images"][k], thr).sum())
            for k in range(render["images"].shape[0])])
        f = int(np.argmax(per_frame))
        pred_px = int(per_frame[f])
        depth = recon.renderer.frame_depth(render["images"][f])

        deficit = np.asarray(w.deficit, float) * inv
        amp = (float(r.pinn["activity_amp"]) * inv
               if r.pinn.get("activity_amp") is not None
               else float(np.percentile(deficit, 99) - np.percentile(deficit, 1)))

        area_n = toks[:, 3::3].reshape(-1)
        area_n = area_n[area_n > 0]
        token_sat = float(np.mean(area_n >= TOKEN_AREA_CAP - 1e-6)) if area_n.size else 0.0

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
            area_div=float(area_div),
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
            gt_px=0, gt_px_all=0, pred_px=pred_px, inter_px=0,
            mask_cells=int(render["mask_nonzero_cells"]),
            min_inner=depth["min_inner"],
            iou=None, coverage=None, iou_upstream=None,
            contrast_frame=None, contrast=None, contrast_inner=None,
            contrast_matched=None, corr=None, corr_flat=None, corr_null=None,
            iou_best=None, thr_best=None, psnr=None, mae=None,
            _tokens=toks,
            _z=np.array(w.z, np.float32),
            _gt=None,
            _pred=render["images"][f].copy(),
            _raw=render["images_raw"][f].copy(),
            _mask=render["masks"][f].copy(),
        )
        cases.append(case)
        print(f"[{i + 1}/{len(stems)}] {w.name}  f{f:02d}  N={case['n']}  "
              f"amp={amp:.1e}  pred_px={pred_px}  min={depth['min_inner']:+.2f}  "
              f"tok_sat={token_sat * 100:.0f}%  R2={case['flux_r2']:.3f}",
              flush=True)
        del r
    return cases


def _parse_ts(ts):
    return _dt.datetime.strptime(str(ts).strip(), "%Y%m%d_%H%M%S")


def summarise(cases) -> dict:
    pred = np.array([c["pred_px"] for c in cases], float)
    mins = np.array([c["min_inner"] for c in cases], float)
    sat = np.array([c["token_sat"] for c in cases], float)
    r2 = np.array([c["flux_r2"] for c in cases], float)
    amp = np.array([c["amp"] for c in cases], float)
    area = np.array([sum(s["area"] or 0.0 for s in c["sources"]) for c in cases], float)
    n_spot = sum(1 for c in cases if c["pred_px"] > 0)
    return dict(
        n_windows=len(cases),
        threshold=float(np.min([-0.60])),
        pred_px_median=float(np.median(pred)),
        pred_px_mean=float(np.mean(pred)),
        min_inner_median=float(np.median(mins)),
        min_inner_min=float(np.min(mins)),
        windows_with_spot=int(n_spot),
        token_sat_mean=float(np.mean(sat)),
        token_sat_median=float(np.median(sat)),
        flux_r2_median=float(np.median(r2)),
        flux_r2_min=float(np.min(r2)),
        amp_median=float(np.median(amp)),
        area_msh_median=float(np.median(area)),
        empty_mask=int(sum(1 for c in cases if c["mask_cells"] == 0)),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mask-scale", type=float, default=2.0)
    ap.add_argument("--area-div", type=float, default=5.0,
                    help="divide the area token by this before rasterising; "
                         "Kepler-17 areas are far above the solar token scale, so "
                         "1.0 reproduces the old saturated-blob masks (default 5)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-max", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)

    K.ensure_dirs()
    K.prepare()
    preset = register_for_ddpm()
    print(f"preset {K.PRESET_NAME}: mean {preset['mean']:.6f}  "
          f"std {preset['std']:.6f}  reference {preset['reference']}")

    from SunspotsReconstruct_DDPM import sr_window
    stems = sr_window.list_windows(K.DS_ROOT, K.SPLIT)
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        stems = [s for s in stems if s in want]
    if args.limit:
        stems = stems[:args.limit]
    if not stems:
        raise SystemExit(f"no windows in {K.BRIGHT_DIR}; run step1 first")
    print(f"{len(stems)} windows: {stems[0]} .. {stems[-1]}")

    t0 = time.time()
    cases = collect(stems, args.device, args.mask_scale, CASES_DIR,
                    n_max=(args.n_max or None), area_div=args.area_div)
    elapsed = time.time() - t0

    jpath, npath = KC.save(cases, CASES_DIR)
    stats = summarise(cases)
    report = dict(star=K.STAR, renderer="pixel DDPM (DDIM 50, eta=0)",
                  preset=K.PRESET_NAME, mask_scale=args.mask_scale,
                  area_div=args.area_div,
                  no_gt=True, elapsed_s=round(elapsed, 1),
                  solar_limits=K.solar_limits(), summary=stats,
                  cases=dict(json=jpath, npz=npath),
                  windows=[{k: v for k, v in c.items()
                            if k in ("window", "frame", "n", "amp",
                                     "amp_scale", "area_div", "token_sat",
                                     "flux_r2", "pred_px", "min_inner",
                                     "mask_cells", "flags")} for c in cases])
    path = os.path.join(K.WORK, "step2b_report.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=str)

    print(f"\nDDPM finished in {elapsed:.0f}s "
          f"({elapsed / max(1, len(cases)):.2f}s/window)")
    print(f"  pred_px   median {stats['pred_px_median']:.1f}  "
          f"mean {stats['pred_px_mean']:.1f}")
    print(f"  min_inner median {stats['min_inner_median']:+.3f}")
    print(f"  windows with spots {stats['windows_with_spot']}/{stats['n_windows']}")
    print(f"  token saturated (mean) {stats['token_sat_mean'] * 100:.0f}%")
    print(f"  flux R2   median {stats['flux_r2_median']:.3f}")
    print(f"  -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
