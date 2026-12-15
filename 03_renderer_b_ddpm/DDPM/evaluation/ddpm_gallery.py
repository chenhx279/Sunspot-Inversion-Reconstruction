# -*- coding: utf-8 -*-
"""The ``SunspotsReconstruct`` figure sets, rendered by the DDPM-project model.

What this is for
----------------
``SunspotsReconstruct/out/figures30_s2`` and ``.../figures15_rising_s2`` are five
figures each (``fig1`` light curves, ``fig2`` light curve -> image, ``fig3``
recovered parameters, ``fig4`` diagnostics, ``fig5`` mask-scale ablation).  Both
were drawn for the *delivered* U-Net.  This module redraws the identical sheets
for the copy of the project in ``DDPM/`` so the two renderers can be compared on
the same windows, with the same layout, the same metric conventions and the same
``mask_scale=2``.

Nothing about the drawing is reimplemented
------------------------------------------
The figure functions, the tables and the PINN stage live in
``SunspotsReconstruct`` (``viz_30.py`` / ``sens_sweep.py``) and are imported
as-is.  Only two things change:

``Renderer``
    ``sr_unet.SpotRenderer`` with a different ``self.model``.  Everything else -
    ``build_spot_mask``, the rim erosion, ``frame_spots``, ``corr_flat``, the
    ground-truth loader and ``compare`` - is inherited, so the *measurements* are
    produced by exactly the code that produced the reference sheets.
``per-frame light curve``
    ``train_spot_unet.make_input`` broadcasts ``flux.mean()`` into channel 4, the
    defect step 2 of the fix plan removed.  Every DDPM checkpoint was trained on
    the frame's own value, so feeding the mean here would be a train/test
    mismatch of the pipeline's own making.  ``_FluxShim`` replaces that single
    call and leaves the rest of ``T`` untouched.

The windows are not re-selected either: they are read out of the reference
``summary*.json``, so the sheets cover *exactly* the same dates.

Usage::

    python ddpm_gallery.py --set figures30_s2
    python ddpm_gallery.py --set figures15_rising_s2
    python ddpm_gallery.py --set figures30_s2 --ckpt out/v2_plain.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # .../DDPM
SANDBOX = os.path.dirname(ROOT)                    # .../project_2026
SR_DIR = os.path.join(SANDBOX, "SunspotsReconstruct")

for _p in (SANDBOX, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ddpm_paths as P                              # noqa: E402
import spot_unet_v2                                 # noqa: E402

#: Which checkpoint the sheets are drawn with.  ``v2_aug`` is the ladder's best
#: localiser (21/84 validation windows reach ``iou_best >= 0.10``), so it is the
#: honest "the project's model" choice; ``--ckpt`` overrides.
DEFAULT_CKPT = os.path.join(P.OUT_DIR, "v2_aug.pt")

#: Filled by ``Reconstructor.run``; ``fig5`` needs the same tokens again and the
#: PINN refine - not the renderer - is the expensive half of the chain.
TOKENS: dict[str, tuple[np.ndarray, np.ndarray]] = {}

#: Set by the first reconstructor; ``fig5`` renders through it at other scales.
RENDERER: list = [None]


# --------------------------------------------------------------------- flux shim
class _FluxShim:
    """``train_spot_unet`` with the light-curve channel built per frame.

    ``make_input`` is the only member that has to change: it writes
    ``flux.mean()`` into channel 4, which erases the frame index.  The DDPM
    caches store ``flux[w, f]`` per frame (``data_v2.Split.batch``), so the
    lookup here reproduces training exactly.  Every other attribute - ``RES``,
    ``disc_mask`` - is delegated, because a copy would silently drift.
    """

    def __init__(self, mod):
        self._mod = mod

    def __getattr__(self, name):
        return getattr(self._mod, name)

    def make_input(self, maps, flux, f, dmask):
        t = maps.shape[0]
        fr = [maps[min(max(f + d, 0), t - 1)] for d in (-2, 0, 2)]
        v = float(np.asarray(flux, np.float32).reshape(-1)[f])
        fl = np.full((self._mod.RES, self._mod.RES), v, dtype=np.float32)
        return np.stack([*fr, dmask, fl], axis=0)


# -------------------------------------------------------------------- factories
def make_renderer():
    """Subclass of ``sr_unet.SpotRenderer`` that loads a DDPM checkpoint.

    Built lazily so ``sr_paths.setup()`` has already put ``opensora`` and
    ``unet_delivery/evaluation`` on ``sys.path``.  Only ``__init__`` differs from
    the parent; ``render``, ``build_mask``, ``spots``, ``frame_spots``,
    ``corr_flat``, ``load_gt`` and ``compare`` are inherited verbatim - that is
    the point of the exercise.
    """
    from SunspotsReconstruct import sr_unet

    class Renderer(sr_unet.SpotRenderer):
        def __init__(self, ckpt: str | None = None, device: str | None = None,
                     mask_scale: float = 1.0):
            T, _load_any, fix_offdisc, build_spot_mask, frame_metrics = \
                sr_unet._import_unet()
            self.T = _FluxShim(T)
            self._fix_offdisc = fix_offdisc
            self._build_spot_mask = build_spot_mask
            self._frame_metrics = frame_metrics
            self.ckpt = os.path.abspath(ckpt or DEFAULT_CKPT)
            self.mask_scale = float(mask_scale)
            import torch
            if device in (None, "auto"):
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self.device = device
            self.model = spot_unet_v2.load(self.ckpt, device=self.device)
            self.disc = T.disc_mask(T.RES)
            self.inner = self.disc > 0
            self.outer = self.disc == 0
            from scipy import ndimage
            self.inner_eroded = ndimage.binary_erosion(
                self.inner, iterations=self.RIM_ERODE)
            self._video_tf = None

        def render(self, tokens, flux_z):
            out = super().render(tokens, flux_z)
            out["stage"] = "ddpm-unet"
            return out

    return Renderer


def make_reconstructor(renderer_cls):
    """``LightCurveReconstructor`` with the DDPM renderer and a token cache.

    ``viz_30.collect`` builds its own reconstructor, so the substitution has to
    happen through this class; it is installed on ``sr_pipeline`` for the
    duration of the run (see :func:`_patch`).
    """
    from SunspotsReconstruct import sr_config, sr_paths, sr_pinn, sr_pipeline

    class Reconstructor(sr_pipeline.LightCurveReconstructor):
        def __init__(self, pinn_profile: str = sr_config.PINN_PROFILE,
                     n_max: int = sr_config.PINN_N_MAX,
                     refine_epochs: int = sr_config.PINN_REFINE_EPOCHS,
                     device: str | None = None,
                     unet_ckpt: str | None = None,
                     pinn_ckpt: str | None = None,
                     mu_min: float = sr_config.PINN_MU_MIN,
                     snr_min: float = sr_config.PINN_SNR_MIN,
                     mask_scale: float = 1.0):
            sr_paths.setup()
            t0 = time.time()
            self.pinn = sr_pinn.PinnInverter(
                profile=pinn_profile, n_max=n_max, refine_epochs=refine_epochs,
                device=device, ckpt=pinn_ckpt, mu_min=mu_min, snr_min=snr_min)
            t1 = time.time()
            self.renderer = renderer_cls(ckpt=unet_ckpt or DEFAULT_CKPT,
                                         device=device, mask_scale=mask_scale)
            t2 = time.time()
            self.load_time = dict(pinn=t1 - t0, unet=t2 - t1)
            RENDERER[0] = self.renderer

        def run(self, window, **kw):
            r = super().run(window, **kw)
            TOKENS[window.name] = (np.array(r.pinn["_tokens"], np.float32),
                                   np.array(window.z, np.float32))
            return r

    return Reconstructor


def _patch(renderer_cls):
    """Point ``sr_pipeline.LightCurveReconstructor`` at the DDPM one.

    ``viz_30.collect`` does ``from . import sr_pipeline`` *inside* the function,
    so replacing the module attribute is enough and nothing in
    ``SunspotsReconstruct`` has to be edited.
    """
    from SunspotsReconstruct import sr_pipeline
    cls = make_reconstructor(renderer_cls)
    sr_pipeline.LightCurveReconstructor = cls
    return cls


# ------------------------------------------------------------------- window list
def windows_from_reference(set_name: str) -> tuple[list[str], str]:
    """Window stems + the reference ``summary*.json``, so dates match exactly."""
    ref = os.path.join(SR_DIR, "out", set_name)
    if not os.path.isdir(ref):
        raise SystemExit(f"reference set not found: {ref}")
    cand = sorted(f for f in os.listdir(ref)
                  if f.startswith("summary") and f.endswith(".json"))
    if not cand:
        raise SystemExit(f"no summary*.json in {ref}")
    path = os.path.join(ref, cand[0])
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    rows = data["windows"] if isinstance(data, dict) else data
    return [r["window"] for r in rows], path


def _probe_split(stems: list[str], preset: str) -> str:
    """Which split holds these windows.  The reference sets live in both."""
    from SunspotsReconstruct import sr_config
    root = sr_config.resolve_data_root(preset)
    for split in ("training", "validation"):
        d = os.path.join(root, split, "brightness", "L16-S8")
        if all(os.path.exists(os.path.join(d, s + ".npz")) for s in stems):
            return split
    raise SystemExit("windows are not all in one split; pass --split explicitly")


# ------------------------------------------------------------------------ fig 5
def _fig5(cases, out_path, thr, scales, n_windows, renderer, split, preset):
    """The mask_scale ablation grid, reusing ``sens_sweep``'s render and layout.

    ``sens_sweep._score`` picks the representative frame itself, so it needs the
    whole ``(T, H, W)`` window, not the single frame ``viz_30.collect`` kept.
    Reloading 16 PNGs for five windows is cheaper than holding 30 full windows in
    RAM, which is exactly why ``collect`` drops them.
    """
    from SunspotsReconstruct import sens_sweep, sr_config, sr_window

    root = sr_config.resolve_data_root(preset)
    rows = []
    for c in cases[:n_windows]:
        if c["window"] not in TOKENS:
            continue
        path = os.path.join(root, split, "brightness", "L16-S8",
                            c["window"] + ".npz")
        if not os.path.exists(path):
            continue
        gt = renderer.load_gt(sr_window.from_npz(path, preset=preset))
        if gt is None:
            continue
        tok, z = TOKENS[c["window"]]
        f = int(np.argmax([int(renderer.spots(gt[i], thr).sum())
                           for i in range(gt.shape[0])]))
        row = dict(window=c["window"], frame=f, gt=gt[f].copy(),
                   gt_px=int(renderer.spots(gt[f], thr).sum()),
                   pred={}, metrics={})
        for sc in scales:
            raw, _cells = sens_sweep._render(renderer, tok, z, sc, "window")
            fr = sens_sweep._score(renderer, gt, raw, thr)
            row["pred"][sc] = raw[f].copy()
            row["metrics"][sc] = dict(pred_px=fr["pred_px"], iou=fr["iou"],
                                      iou_best=fr["iou_best"])
        rows.append(row)
    renderer.mask_scale = scales[0]
    if not rows:
        return ""
    return sens_sweep._figure(rows, out_path, thr, scales)


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="figures30_s2",
                    help="reference folder under SunspotsReconstruct/out whose "
                         "summary*.json defines the windows and the regime")
    ap.add_argument("--out", default="",
                    help="output folder (default: evaluation/figures/<set>__"
                         "ddpm_<checkpoint stem>)")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT,
                    help="DDPM-project checkpoint to render with")
    ap.add_argument("--mask-scale", type=float, default=2.0,
                    help="build_spot_mask area_scale; 2 matches the _s2 reference")
    ap.add_argument("--split", default="auto",
                    choices=("auto", "training", "validation"))
    ap.add_argument("--preset", default="report_v2")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--label", default="",
                    help="regime name printed in the figure headers")
    ap.add_argument("--targets", default="fig1,fig2,fig3,fig4,fig5")
    ap.add_argument("--figure-scales", default="1,2,4")
    ap.add_argument("--figure-windows", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dpi", type=int, default=190)
    ap.add_argument("--row-in", type=float, default=1.78)
    args = ap.parse_args(argv)

    from SunspotsReconstruct import sr_config, sr_paths, viz_30
    sr_paths.setup()
    thr = sr_config.SPOT_THR if args.thr is None else float(args.thr)

    stems, ref_json = windows_from_reference(args.set)
    if args.limit:
        stems = stems[:args.limit]
    split = args.split if args.split != "auto" else _probe_split(stems,
                                                                 args.preset)

    stem_name = os.path.splitext(os.path.basename(args.ckpt))[0]
    out_dir = os.path.abspath(args.out or os.path.join(
        P.FIG_DIR, f"{args.set}__ddpm_{stem_name}"))
    os.makedirs(out_dir, exist_ok=True)

    label = args.label or (f"{args.set} | DDPM {stem_name} | "
                           f"mask_scale={args.mask_scale:g}")
    print(f"reference : {ref_json}")
    print(f"windows   : {len(stems)} ({stems[0]} .. {stems[-1]})  split {split}")
    print(f"renderer  : {os.path.basename(args.ckpt)}  "
          f"mask_scale {args.mask_scale:g}  thr {thr:+.2f}")
    print(f"output    : {out_dir}")
    print(flush=True)

    renderer_cls = make_renderer()
    _patch(renderer_cls)

    t0 = time.time()
    cases = viz_30.collect(len(stems), split, args.preset, out_dir, args.device,
                           args.mask_scale, no_gt=False, stems=stems)
    print(f"\nchain done in {time.time() - t0:.0f}s\n", flush=True)

    renderer = RENDERER[0]
    csv_path, json_path, payload = viz_30.write_tables(cases, out_dir)
    viz_30._print_table(payload)

    want = {s.strip() for s in args.targets.split(",") if s.strip()}
    made = []
    if "fig1" in want:
        made.append(viz_30.fig_light_curves(
            cases, os.path.join(out_dir, "fig1_light_curves.png"),
            dpi=args.dpi, label=label))
    if "fig2" in want:
        made.append(viz_30.fig_lightcurve_to_image(
            cases, os.path.join(out_dir, "fig2_lightcurve_to_image.png"),
            dpi=args.dpi, row_in=args.row_in, thr=thr, split=split, label=label))
    if "fig3" in want:
        made.append(viz_30.fig_parameters(
            cases, os.path.join(out_dir, "fig3_recovered_parameters.png"),
            dpi=args.dpi, label=label))
    if "fig4" in want:
        made.append(viz_30.fig_diagnostics(
            cases, os.path.join(out_dir, "fig4_diagnostics.png"), dpi=args.dpi,
            label=label))
    if "fig5" in want:
        scales = [float(v) for v in args.figure_scales.split(",") if v.strip()]
        p = _fig5(cases, os.path.join(out_dir, "fig5_scale_ablation.png"),
                  thr, scales, args.figure_windows, renderer, split, args.preset)
        if p:
            made.append(p)

    print()
    for p in made:
        print(f"  {p}   ({os.path.getsize(p) / 1e6:.2f} MB)")
    print(f"  {csv_path}")
    print(f"  {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
