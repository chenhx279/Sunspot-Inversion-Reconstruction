# -*- coding: utf-8 -*-
"""The chain: one light-curve window -> sunspot parameters -> one image.

    window (T samples + timestamps)
        │
        ├─ deficit = reference − (z·std + mean)          sr_window / sr_config
        │
        ├─ PINN  → tokens (T,46) + per-source parameters  sr_pinn
        │            │
        │            └─ spot_raster → 5-plane condition → DDIM sample → fix_offdisc
        │                                              sr_render (pixel DDPM)
        ▼
    reconstruction (T,240,240) + parameters + validity flags

This is ``SunspotsReconstruct/sr_pipeline.py`` with the renderer stage swapped:
``sr_unet.SpotRenderer`` (a supervised U-Net) becomes
``sr_render.DDPMRenderer`` (a conditional pixel-space DDPM).  Everything else --
window handling, the PINN call, ground-truth comparison, gates, serialisation --
is unchanged, so the two chains differ only in the model that draws the disk.

The two models are used unmodified.  Everything in this module is orchestration,
serialisation and bookkeeping.

The ground truth is optional: it is loaded only so a validation window can be
scored, and its absence never changes the prediction.
"""
from __future__ import annotations

import os
import time

import numpy as np

from . import sr_config, sr_paths, sr_pinn, sr_render, sr_report, sr_window


class Reconstruction:
    """Everything the chain produced for one window."""

    def __init__(self, window, pinn: dict, render: dict,
                 comparison: dict | None, flags: list[dict], gt,
                 out_dir: str, timing: dict):
        self.window = window
        self.pinn = pinn
        self.render = render
        self.comparison = comparison
        self.flags = flags
        self.gt = gt
        self.out_dir = out_dir
        self.timing = timing
        self.artifacts: dict[str, str] = {}

    # ------------------------------------------------------------- accessors
    @property
    def images(self) -> np.ndarray:
        return self.render["images"]

    @property
    def tokens(self) -> np.ndarray:
        return self.pinn["_tokens"]

    @property
    def sources(self) -> list[dict]:
        return self.pinn["sources"]

    def to_dict(self) -> dict:
        return dict(
            window=self.window.to_dict(),
            pinn=self.pinn,
            render=self.render,
            comparison=self.comparison,
            flags=self.flags,
            timing=self.timing,
            artifacts=self.artifacts,
            versions=dict(
                pinn_profile=self.pinn["profile"],
                pinn_checkpoint=self.pinn["checkpoint"],
                renderer_checkpoint=os.path.basename(self.render["checkpoint"]),
                renderer_stage=self.render.get("stage", ""),
                ddim_steps=self.render.get("ddim_steps"),
                ddim_seed_avg=self.render.get("sampler_seed_avg"),
                spot_thr=sr_config.SPOT_THR,
            ),
        )

    def summary(self) -> str:
        return sr_report.format_summary(self.window, self.pinn, self.render,
                                        self.flags, self.comparison)


class LightCurveReconstructor:
    """Construct once, call ``run`` per window (both stages are cached)."""

    def __init__(self, pinn_profile: str = sr_config.PINN_PROFILE,
                 n_max: int = sr_config.PINN_N_MAX,
                 refine_epochs: int = sr_config.PINN_REFINE_EPOCHS,
                 device: str | None = None,
                 render_ckpt: str | None = None,
                 pinn_ckpt: str | None = None,
                 mu_min: float = sr_config.PINN_MU_MIN,
                 snr_min: float = sr_config.PINN_SNR_MIN,
                 mask_scale: float = sr_config.RENDER_MASK_SCALE,
                 ddim_steps: int = sr_config.RENDER_STEPS,
                 seed: int | None = sr_config.RENDER_SEED,
                 seed_avg: int = sr_config.RENDER_SEED_AVG):
        sr_paths.setup()
        t0 = time.time()
        self.pinn = sr_pinn.PinnInverter(
            profile=pinn_profile, n_max=n_max, refine_epochs=refine_epochs,
            device=device, ckpt=pinn_ckpt, mu_min=mu_min, snr_min=snr_min)
        t1 = time.time()
        self.renderer = sr_render.DDPMRenderer(
            ckpt=render_ckpt, device=device, mask_scale=mask_scale,
            steps=ddim_steps, seed=seed, seed_avg=seed_avg)
        t2 = time.time()
        self.load_time = dict(pinn=t1 - t0, renderer=t2 - t1)

    # ------------------------------------------------------------------ run
    def run(self, window: sr_window.LightCurveWindow, out_dir: str | None = None,
            save: bool = True, with_gt: bool = True, n_frames: int = 4,
            save_frames: bool = False) -> Reconstruction:
        timing = dict(init=dict(self.load_time))

        t = time.time()
        pinn = self.pinn.run(window)
        timing["pinn_s"] = time.time() - t

        t = time.time()
        render = self.renderer.render(pinn["_tokens"], window.z)
        timing["render_s"] = time.time() - t

        gt = None
        comparison = None
        if with_gt:
            t = time.time()
            gt = self.renderer.load_gt(window)
            if gt is not None:
                comparison = self.renderer.compare(
                    gt, render["images_raw"], render["images"])
            timing["gt_s"] = time.time() - t

        flags = sr_report.evaluate_gates(window, pinn, render, comparison)

        out_dir = os.path.abspath(out_dir or os.path.join(sr_config.OUT_DIR,
                                                          window.name))
        result = Reconstruction(window, pinn, render, comparison, flags, gt,
                                out_dir, timing)
        if save:
            self.save(result, n_frames=n_frames, save_frames=save_frames)
        return result

    # ----------------------------------------------------------------- save
    def save(self, result: Reconstruction, n_frames: int = 4,
             save_frames: bool = False) -> dict:
        from . import sr_plot

        folder = result.out_dir
        os.makedirs(folder, exist_ok=True)

        npz = os.path.join(folder, "reconstruction.npz")
        payload = dict(
            images=result.render["images"],
            images_raw=result.render["images_raw"],
            masks=result.render["masks"],
            disc=result.render["disc"],
            z=result.window.z,
            deficit=result.window.deficit,
            tokens=result.pinn["_tokens"],
            timestamps=np.asarray(result.window.timestamps, dtype="U20"),
        )
        if result.gt is not None:
            payload["gt"] = result.gt
        np.savez_compressed(npz, **payload)
        result.artifacts["npz"] = npz

        panel = os.path.join(folder, "panel.png")
        sr_plot.save_panel(panel, result.window, result.pinn, result.render,
                           comparison=result.comparison, gt=result.gt,
                           n_frames=n_frames, thr=sr_config.SPOT_THR)
        result.artifacts["panel"] = panel

        if save_frames:
            frames = sr_plot.save_frame_pngs(
                os.path.join(folder, "frames"), result.render["images"],
                result.window.timestamps)
            result.artifacts["frames"] = os.path.dirname(frames[0]) if frames else ""

        # JSON last: it records the artifact paths.
        js = os.path.join(folder, "result.json")
        sr_report.write_json(js, result.to_dict())
        result.artifacts["json"] = js
        return result.artifacts

    # ---------------------------------------------------------------- batch
    def run_batch(self, windows, out_root: str | None = None,
                  with_gt: bool = True, save: bool = True) -> list[Reconstruction]:
        out_root = os.path.abspath(out_root or sr_config.OUT_DIR)
        results = []
        for i, w in enumerate(windows):
            print(f"[{i + 1}/{len(windows)}] {w.name} ...", flush=True)
            results.append(self.run(w, out_dir=os.path.join(out_root, w.name),
                                    with_gt=with_gt, save=save))
        return results


# ------------------------------------------------------------------ batch stats
def summarise_batch(results: list[Reconstruction]) -> dict:
    """Aggregate the per-window numbers a batch run exists to produce."""
    def _vals(key, sub=None):
        out = []
        for r in results:
            c = r.comparison
            if not c:
                continue
            v = c.get(key) if sub is None else (c.get(sub) or {}).get(key)
            if v is not None and np.isfinite(v):
                out.append(float(v))
        return out

    ious = _vals("iou_mean")
    psnr = _vals("psnr_disc")
    contrast = _vals("contrast_mean")
    r2 = [r.pinn["flux_r2"] for r in results
          if r.pinn["flux_r2"] is not None]
    empty = sum(1 for r in results if r.render["mask_nonzero_cells"] == 0)
    flagged = {}
    for r in results:
        for f in r.flags:
            flagged[f["code"]] = flagged.get(f["code"], 0) + 1

    # Per-window rows: without these the aggregate is unreproducible once the
    # per-window folders are gone, and one collapsed window is invisible in a mean.
    rows = []
    for r in results:
        c = r.comparison or {}
        rows.append(dict(
            window=r.window.name,
            n=r.pinn["n"],
            flux_r2=r.pinn["flux_r2"],
            iou=c.get("iou_mean"),
            psnr=c.get("psnr_disc"),
            contrast=c.get("contrast_mean"),
            mask_nonzero_cells=r.render["mask_nonzero_cells"],
            sources=[dict(cmd_deg=s["cmd_deg"], lat_deg=s["lat_deg"],
                          area_msh=s["area_msh"])
                     for s in r.pinn["sources"]],
            flags=[f["code"] for f in r.flags],
        ))

    return dict(
        n_windows=len(results),
        n_with_gt=len(ious),
        iou_mean=float(np.mean(ious)) if ious else None,
        iou_median=float(np.median(ious)) if ious else None,
        contrast_mean=float(np.mean(contrast)) if contrast else None,
        psnr_mean=float(np.mean(psnr)) if psnr else None,
        flux_r2_mean=float(np.mean(r2)) if r2 else None,
        empty_mask_windows=empty,
        n_counts={str(k): sum(1 for r in results if r.pinn["n"] == k)
                  for k in sorted({r.pinn["n"] for r in results})},
        flags=dict(sorted(flagged.items(), key=lambda kv: -kv[1])),
        windows=rows,
    )
