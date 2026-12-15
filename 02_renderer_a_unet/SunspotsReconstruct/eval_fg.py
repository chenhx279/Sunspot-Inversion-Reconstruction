# -*- coding: utf-8 -*-
"""Re-score both renderers with the foreground metrics of :mod:`sr_metric2`.

    python -m SunspotsReconstruct.eval_fg --n 30 --out out/metrics_fg

The window list is read from ``out/figures30_s2/summary30.json`` when it
exists, so the numbers below are computed on **the same 30 windows** the report
already quotes -- otherwise the new table and the old ones would not be
comparable and the comparison would look like an apples-to-oranges claim.

Both renderers see the identical PINN output (one ``PinnInverter`` is shared),
which is what makes the U-Net and DDPM columns a controlled comparison rather
than two independent runs that happen to share a dataset.  The PINN stage is
~10 s of the ~17 s a window costs, so sharing it also halves the runtime.

Outputs, in ``--out``:

``summary.json``   per-renderer aggregates + the per-frame rows they came from
``summary.csv``    one row per renderer, for pasting into anything else
``windows/<stem>.npz``  the two predictions and the truth of the representative
                   frame, so a figure can be redrawn without re-running GPU work
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import sr_config, sr_metric2, sr_paths, sr_window


def _stems_from_summary(path: str) -> list[str] | None:
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        s = json.load(fh)
    return [w["window"] for w in s.get("windows", [])] or None


def _mean_or_none(vals):
    v = [float(x) for x in vals if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def _med_or_none(vals):
    v = [float(x) for x in vals if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def run(n: int, out_dir: str, split: str, preset: str, device: str,
        renderers: tuple[str, ...], mask_scale: float, verbose: bool = True,
        limit: int = 0) -> dict:
    from . import sr_pipeline

    sr_paths.setup()
    root = sr_config.resolve_data_root(preset)
    all_stems = sr_window.list_windows(root, split, preset)
    stems = _stems_from_summary(
        os.path.join(sr_config.OUT_DIR, "figures30_s2", "summary30.json"))
    source = "figures30_s2/summary30.json"
    if not stems:
        from .viz_30 import _spread
        stems = _spread(all_stems, n)
        source = f"even spread over {len(all_stems)} {split} windows"

    if limit:
        stems = stems[:limit]

    if verbose:
        print(f"{len(stems)} windows (from {source}): "
              f"{stems[0]} .. {stems[-1]}", flush=True)

    unet_rec = sr_pipeline.LightCurveReconstructor(device=device,
                                                  mask_scale=mask_scale)
    pinn = unet_rec.pinn
    renderers_dict = {"unet": unet_rec.renderer}
    if "ddpm" in renderers:
        from SunspotsReconstruct_DDPM import sr_render as ddpm_render
        renderers_dict["ddpm"] = ddpm_render.DDPMRenderer(device=device,
                                                         mask_scale=mask_scale)

    os.makedirs(os.path.join(out_dir, "windows"), exist_ok=True)
    per_win: dict[str, list[dict]] = {k: [] for k in renderers_dict}
    frame_rows: dict[str, list[dict]] = {k: [] for k in renderers_dict}
    meta: dict[str, list[dict]] = {}
    t_all = time.time()

    for i, stem in enumerate(stems):
        t0 = time.time()
        w = sr_window.from_dataset(root, split, stem, preset=preset)
        p = pinn.run(w)
        meta[stem] = dict(n=int(p["n"]), flux_r2=p["flux_r2"])

        # The truth is renderer-independent, so load it once and pick the
        # representative frame (most spot pixels) once; every column of a figure
        # must then show the *same* frame or the comparison is invalid.
        gt = unet_rec.renderer.load_gt(w)
        if gt is None:
            if verbose:
                print(f"[{i + 1}/{len(stems)}] {stem}  no ground truth, skipped",
                      flush=True)
            continue
        gt_px = np.array([int(unet_rec.renderer.spots(gt[j],
                                                      sr_config.SPOT_THR).sum())
                          for j in range(gt.shape[0])])
        k = int(np.argmax(gt_px))

        payload = dict(gt=gt[k], deficit=np.asarray(w.deficit, dtype=np.float32))
        for tag, rend in renderers_dict.items():
            t1 = time.time()
            r = rend.render(p["_tokens"], w.z)
            agg = sr_metric2.window_scores(gt, r["images"], rend.inner_eroded,
                                           rend.inner)
            per_win[tag].append(agg)
            for row in agg["rows"]:
                frame_rows[tag].append(dict(window=stem, **{
                    kk: (None if isinstance(v, float) and not np.isfinite(v) else v)
                    for kk, v in row.items()}))
            meta[stem][f"{tag}_s"] = time.time() - t1
            payload[f"{tag}_pred"] = r["images"][k]
            payload[f"{tag}_mask"] = r["masks"][k]

        np.savez_compressed(os.path.join(out_dir, "windows", f"{stem}.npz"),
                            **payload)
        if verbose:
            bits = "  ".join(
                f"{tag}: psnr_spot {per_win[tag][-1]['psnr_spot']:.2f} "
                f"skill {per_win[tag][-1]['skill_spot']:+.3f} "
                f"crr {per_win[tag][-1]['crr']:+.2f}"
                for tag in per_win if per_win[tag])
            print(f"[{i + 1}/{len(stems)}] {stem}  N={p['n']}  "
                  f"{time.time() - t0:.1f}s  {bits}", flush=True)

    summary = dict(
        n_windows=len(stems),
        window_source=source,
        threshold=sr_config.SPOT_THR,
        band_grow=sr_metric2.BAND_GROW,
        hit_frac=sr_metric2.HIT_FRAC,
        elapsed_s=time.time() - t_all,
        renderers={},
    )
    for tag, wins in per_win.items():
        if not wins:
            continue
        keys = ("psnr_disc", "psnr_null_disc", "psnr_null", "psnr_spot",
                "psnr_gap", "skill_spot", "crr", "leak", "mae_spot",
                "rmse_flat", "centroid_frac", "hit_rate", "gt_px", "pred_px")
        summary["renderers"][tag] = {
            "median": {k: _med_or_none([x.get(k) for x in wins]) for k in keys},
            "mean": {k: _mean_or_none([x.get(k) for x in wins])
                     for k in ("psnr_disc", "psnr_null_disc", "psnr_null",
                               "psnr_spot", "psnr_gap", "skill_spot", "crr",
                               "leak", "mae_spot", "rmse_flat", "hit_rate")},
            "per_window": [dict(window=s, **{
                k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                for k, v in x.items() if k != "rows"})
                for s, x in zip(stems, wins)],
        }
    # The null is a property of the truth, not of a renderer, so report it once.
    nulls = [x["psnr_null"] for v in per_win.values() for x in v]
    summary["psnr_null_median"] = _med_or_none(nulls)
    summary["psnr_null_disc_median"] = _med_or_none(
        [x["psnr_null_disc"] for v in per_win.values() for x in v])
    return dict(summary=summary, frames=frame_rows, meta=meta)


def write(out_dir: str, payload: dict) -> None:
    s = payload["summary"]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(summary=s, frames=payload["frames"], meta=payload["meta"]),
                  fh, indent=2, ensure_ascii=False)

    cols = ["psnr_disc", "psnr_null_disc", "psnr_null", "psnr_spot", "psnr_gap",
            "skill_spot", "crr", "leak", "mae_spot", "rmse_flat",
            "centroid_frac", "hit_rate", "gt_px", "pred_px"]
    lines = ["renderer," + ",".join(cols)]
    for tag, r in s["renderers"].items():
        lines.append(tag + "," + ",".join(
            "" if r["median"][c] is None else f"{r['median'][c]:.4f}"
            for c in cols))
    with open(os.path.join(out_dir, "summary.csv"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--preset", default=sr_config.DEFAULT_PRESET)
    ap.add_argument("--out", default=os.path.join(sr_config.OUT_DIR, "metrics_fg"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mask-scale", type=float, default=2.0,
                    help="the value the report's 30-window tables use")
    ap.add_argument("--renderers", default="unet,ddpm")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N selected windows (smoke test)")
    args = ap.parse_args(argv)

    tags = tuple(t.strip() for t in args.renderers.split(",") if t.strip())
    payload = run(args.n, args.out, args.split, args.preset, args.device, tags,
                  args.mask_scale, limit=args.limit)
    write(args.out, payload)
    s = payload["summary"]
    print()
    print("=" * 78)
    print(f"{s['n_windows']} windows, thr {s['threshold']}, "
          f"band +{s['band_grow']} px, {s['elapsed_s']:.0f} s")
    head = (f"{'renderer':<9}{'psnr_disc':>10}{'p_null_d':>10}{'psnr_spot':>10}"
            f"{'gap':>7}{'skill':>8}{'crr':>7}{'leak':>7}{'mae_s':>8}"
            f"{'rmse_fl':>8}{'hit':>6}")
    print(head)
    for tag, r in s["renderers"].items():
        m = r["median"]

        def fmt(v, spec, width):
            return f"{v:{spec}}".rjust(width) if v is not None else "n/a".rjust(width)

        print(f"{tag:<9}{fmt(m['psnr_disc'], '.2f', 10)}"
              f"{fmt(m['psnr_null_disc'], '.2f', 10)}"
              f"{fmt(m['psnr_spot'], '.2f', 10)}"
              f"{fmt(m['psnr_gap'], '.2f', 7)}"
              f"{fmt(m['skill_spot'], '+.3f', 8)}"
              f"{fmt(m['crr'], '+.2f', 7)}"
              f"{fmt(m['leak'], '.2f', 7)}"
              f"{fmt(m['mae_spot'], '.3f', 8)}"
              f"{fmt(m['rmse_flat'], '.3f', 8)}"
              f"{fmt(m['hit_rate'], '.2f', 6)}")
    print(f"{'(null)':<9}{fmt(s['psnr_null_disc_median'], '.2f', 10)}")
    print("=" * 78)
    print(f"-> {os.path.join(args.out, 'summary.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
