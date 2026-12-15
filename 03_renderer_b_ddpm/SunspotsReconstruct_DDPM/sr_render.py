# -*- coding: utf-8 -*-
"""Stage 2: sunspot tokens -> reconstructed solar disk, with a **pixel DDPM**.

This module replaces ``SunspotsReconstruct/sr_unet.py``.  The public surface is
the same on purpose -- ``build_mask``, ``render``, ``spots``, ``frame_spots``,
``corr_flat``, ``load_gt``, ``compare`` and the ``RIM_ERODE`` geometry -- so the
pipeline, the gates and every figure can stay byte-identical while a different
model draws the disk.

What actually changes
---------------------
``DDPM/evaluation/ddpm_spot.DDPMUNet`` is a **denoiser**, not a regressor: it
predicts ``v = sqrt(ab)*eps - sqrt(1-ab)*x0`` for a noisy frame.  Producing an
image therefore means running the DDIM sampler from pure noise for
``RENDER_STEPS`` steps, conditioned on exactly the planes the U-Net variants
received:

    tokens (T,46)
        --spot_raster.raster--> (T,240,240) --/window max--> normalised map
        --make_input----------> (T,5,240,240)   (t-2, t, t+2, disc, per-frame flux)
        --ddim_sample---------> (T,240,240)    raw samples
        --fix_offdisc---------> sky pinned to -1.0

Three details are load-bearing and each one is a way to silently break the
comparison:

**``mask_scale`` must be 1.0.**  ``data_v2.Split.window_masks`` rasterises the
training masks with ``area_scale=1.0``.  Anything else hands the denoiser a blob
size it has never seen; the ablation figure shows the cost.

**The flux channel is per frame, and the FiLM route gets the whole window.**
``data_v2.Split.batch`` writes ``flux[w, f]`` into channel 4 and passes
``flux[w]`` (all 16 points) as the conditioning vector.  Feeding the window mean
-- what ``train_spot_unet.make_input`` does -- is the defect the DDPM project
fixed in step 2, and it would be a self-inflicted train/test mismatch.

**The sampler is deterministic.**  ``seed`` is fixed and ``eta=0``, so a window
always renders the same way; ``eval_variants.ddpm_predictor`` used ``seed=0``.
``seed_avg`` averages several such deterministic draws (seeds ``seed + k``).  It
defaults to 2, i.e. an estimate of ``E[x0 | c]`` rather than one sample from
``p(x0 | c)``; that is what keeps the rendered spot area at roughly a quarter of
the single-sample figure.  ``verify_parity`` pins it to 1 so its byte-exact
comparison still targets the upstream single-sample sampler.

The off-disc sky is not constrained by the model, but the sampler already lands
it at the data's own -1.0 (six windows measured: -0.9997 mean, -0.9961…-1.0018),
unlike the U-Net which drifted to about -0.75.  Pinning it is kept anyway: it is
legitimate post-processing (the region is known at inference time from the disc
radius), it touches no disc pixel, and it makes the panels directly comparable
with ``SunspotsReconstruct``'s.  Metrics use ``images_raw``, i.e. before the
repair, so the pinning cannot flatter a single number.
"""
from __future__ import annotations

import os

import numpy as np

from . import sr_config


def _fix_offdisc(pred: np.ndarray, outer: np.ndarray,
                 value: float = -1.0) -> np.ndarray:
    """Pin the off-disc sky to its known constant (``load_spot_unet.fix_offdisc``)."""
    out = np.array(pred, dtype=np.float32, copy=True)
    out[..., outer] = value
    return out


class DDPMRenderer:
    """Tokens -> image, through the pixel-space DDPM.  One instance per run."""

    #: Pixels of the disc rim to drop before calling anything a "spot".  Kept
    #: exactly equal to ``sr_unet.SpotRenderer.RIM_ERODE`` so the two projects'
    #: metrics are computed on the same pixel set.
    RIM_ERODE = 8

    def __init__(self, ckpt: str | None = None, device: str | None = None,
                 mask_scale: float = sr_config.RENDER_MASK_SCALE,
                 steps: int = sr_config.RENDER_STEPS,
                 seed: int | None = sr_config.RENDER_SEED,
                 seed_avg: int = sr_config.RENDER_SEED_AVG):
        from . import sr_paths
        sr_paths.setup()

        import ddpm_metrics as DM
        import ddpm_paths as DP
        import ddpm_spot as D
        import spot_raster as R
        from spot_metrics import frame_metrics

        self._D = D
        self._R = R
        self._frame_metrics = frame_metrics

        import torch
        if device in (None, "", "auto"):
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.ckpt = os.path.abspath(ckpt or sr_config.RENDER_CKPT)
        self.mask_scale = float(mask_scale)
        self.steps = int(steps)
        self.seed = None if seed is None else int(seed)
        self.seed_avg = max(1, int(seed_avg))

        self.model = D.load(self.ckpt, device=self.device)
        self.ab = D.cosine_schedule()
        self.flux_dim = int(D.FLUX_DIM) if hasattr(D, "FLUX_DIM") else 16

        self.RES = int(DP.RES)
        self.disc = DM.disc_mask(self.RES, DP.DISC_FRAC).astype(np.float32)
        self.inner = self.disc > 0
        self.outer = self.disc == 0
        from scipy import ndimage
        self.inner_eroded = ndimage.binary_erosion(self.inner,
                                                  iterations=self.RIM_ERODE)
        self._video_tf = None

    # ------------------------------------------------------------- metadata
    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    @property
    def kind(self) -> str:
        return "ddpm"

    # ------------------------------------------------------- rim-free spots
    def spots(self, img: np.ndarray, thr: float = sr_config.SPOT_THR) -> np.ndarray:
        """Boolean spot mask on the rim-free disc (limb ring excluded)."""
        return (np.asarray(img) <= thr) & self.inner_eroded

    def contrast_inner(self, gt: np.ndarray, pred: np.ndarray,
                       thr: float = sr_config.SPOT_THR) -> float | None:
        """Rim-free contrast: ``pred(quiet) - pred(GT spot)``, whole-disc reference."""
        from scipy import ndimage

        g = self.spots(gt, thr)
        if not g.sum():
            return None
        quiet = self.inner_eroded & ~ndimage.binary_dilation(g, iterations=3)
        if quiet.sum() < 50:
            return None
        return float(np.asarray(pred)[quiet].mean() - np.asarray(pred)[g].mean())

    def corr_inner(self, gt: np.ndarray, pred: np.ndarray) -> float | None:
        """Pearson r inside the rim-free disc (still carries the shared CLV)."""
        m = self.inner_eroded
        a = np.asarray(pred)[m]
        b = np.asarray(gt)[m]
        if a.std() < 1e-9 or b.std() < 1e-9:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    # ------------------------------------------------- radial-profile tools
    def _radial_index(self, binw: float = 4.0) -> np.ndarray:
        """Integer annulus id per pixel, ``floor(r / binw)``."""
        key = float(binw)
        cache = getattr(self, "_rad_cache", None)
        if cache is None or cache[0] != key:
            from scipy import ndimage

            h, w = self.inner.shape
            yy, xx = np.mgrid[0:h, 0:w]
            cy, cx = ndimage.center_of_mass(self.inner)
            r = np.hypot(yy - cy, xx - cx)
            cache = (key, (r / key).astype(np.int32))
            self._rad_cache = cache
        return cache[1]

    def _bin_mean(self, img: np.ndarray, mask: np.ndarray,
                  binw: float = 4.0) -> np.ndarray:
        idx = self._radial_index(binw)
        vals = np.asarray(img, float)[mask]
        k = idx[mask]
        s = np.bincount(k, weights=vals)
        n = np.bincount(k)
        mean = np.full(int(idx.max()) + 1, np.nan)
        ok = n > 0
        mean[:ok.size][ok] = s[ok] / n[ok]
        return mean[idx]

    def corr_flat(self, gt: np.ndarray, pred: np.ndarray,
                  binw: float = 4.0) -> float | None:
        """Pearson r after removing each image's own centre-to-limb profile."""
        m = self.inner_eroded
        a = np.asarray(pred, float) - self._bin_mean(pred, m, binw)
        b = np.asarray(gt, float) - self._bin_mean(gt, m, binw)
        a, b = a[m], b[m]
        good = np.isfinite(a) & np.isfinite(b)
        a, b = a[good], b[good]
        if a.size < 50 or a.std() < 1e-9 or b.std() < 1e-9:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    def contrast_matched(self, gt: np.ndarray, pred: np.ndarray,
                         thr: float = sr_config.SPOT_THR,
                         binw: float = 4.0) -> float | None:
        """Contrast with the quiet reference drawn from the GT spot's own annulus."""
        from scipy import ndimage

        m = self.inner_eroded
        g = self.spots(gt, thr)
        if not g.sum():
            return None
        quiet = m & ~ndimage.binary_dilation(g, iterations=3)
        if quiet.sum() < 50:
            return None
        idx = self._radial_index(binw)
        vals = np.asarray(pred, float)[quiet]
        k = idx[quiet]
        s = np.bincount(k, weights=vals)
        n = np.bincount(k)
        ref = np.full(int(idx.max()) + 1, np.nan)
        ok = n > 0
        ref[:ok.size][ok] = s[ok] / n[ok]
        at_spot = np.asarray(pred, float)[g]
        base = ref[idx[g]]
        good = np.isfinite(base)
        if good.sum() < 10:
            return None
        return float(np.mean(base[good] - at_spot[good]))

    def _best_iou(self, g: np.ndarray, pred: np.ndarray):
        """Best rim-free IoU over a fixed set of candidate thresholds."""
        if not g.sum():
            return None, None
        m = self.inner_eroded
        vals = np.asarray(pred)[m]
        best = (None, None)
        for q in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
            t = float(np.percentile(vals, q))
            cand = m & (np.asarray(pred) <= t)
            union = int((cand | g).sum())
            if not union:
                continue
            iou = int((cand & g).sum()) / union
            if best[0] is None or iou > best[0]:
                best = (iou, t)
        return best

    def frame_spots(self, gt: np.ndarray, pred: np.ndarray,
                    thr: float = sr_config.SPOT_THR) -> dict:
        """Rim-free spot agreement for one frame."""
        g = self.spots(gt, thr)
        p = self.spots(pred, thr)
        inter = int((g & p).sum())
        union = int((g | p).sum())
        iou_best, thr_best = self._best_iou(g, pred)
        return dict(
            gt_px=int(g.sum()),
            pred_px=int(p.sum()),
            inter_px=inter,
            iou=(inter / union) if (g.sum() and union) else None,
            coverage=(inter / int(g.sum())) if g.sum() else None,
            contrast_inner=self.contrast_inner(gt, pred, thr),
            contrast_matched=self.contrast_matched(gt, pred, thr),
            corr=self.corr_inner(gt, pred),
            corr_flat=self.corr_flat(gt, pred),
            iou_best=iou_best,
            thr_best=thr_best,
        )

    def frame_depth(self, pred: np.ndarray) -> dict:
        """How dark the prediction gets inside the rim-free disc.

        The DDPM's whole reason for existing: a regression stops at the
        conditional median, a diffusion sample can saturate.  This is the number
        that says whether it did.
        """
        v = np.asarray(pred, float)[self.inner_eroded]
        return dict(min_inner=float(v.min()), max_inner=float(v.max()),
                    p001=float(np.percentile(v, 0.1)),
                    n_below_thr=int((v <= sr_config.SPOT_THR).sum()))

    # --------------------------------------------------------------- build
    def build_mask(self, tokens: np.ndarray,
                   mask_scale: float | None = None) -> np.ndarray:
        """``(T,46)`` tokens -> normalised ``(T,240,240)`` spot map."""
        tokens = np.asarray(tokens, np.float32)
        if tokens.ndim == 1:                      # flat T*46 vector
            tokens = tokens.reshape(-1, self._R.SPOT_TOKEN_DIM)
        scale = self.mask_scale if mask_scale is None else float(mask_scale)
        raw = self._R.raster(tokens, self.RES, area_scale=scale)
        return raw / (raw.max() + 1e-6)

    def make_input(self, maps: np.ndarray, flux: np.ndarray, f: int) -> np.ndarray:
        """The ``(5,240,240)`` conditioning planes ``data_v2.Split.batch`` builds."""
        t = maps.shape[0]
        frames = [maps[min(max(f + d, 0), t - 1)] for d in (-2, 0, 2)]
        v = float(np.asarray(flux, np.float32).reshape(-1)[f])
        fl = np.full((self.RES, self.RES), v, dtype=np.float32)
        return np.stack([*frames, self.disc, fl], axis=0)

    # -------------------------------------------------------------- sample
    def sample(self, cond: np.ndarray, window_flux: np.ndarray) -> np.ndarray:
        """Conditioning batch -> raw samples, through the DDIM sampler.

        With ``seed_avg > 1`` several independent draws are averaged in pixel
        space.  Each draw is the deterministic DDIM result for ``seed + k``, so
        the average is an estimate of the conditional mean ``E[x0 | c]`` rather
        than one sample from ``p(x0 | c)``.
        """
        import torch

        x = torch.from_numpy(np.ascontiguousarray(cond, np.float32)).to(self.device)
        f = torch.from_numpy(np.ascontiguousarray(window_flux, np.float32)).to(
            self.device)
        acc = None
        for k in range(self.seed_avg):
            s = None if self.seed is None else self.seed + k
            out = self._D.ddim_sample(self.model, x, f, self.ab,
                                      steps=self.steps, seed=s)
            acc = out if acc is None else acc + out
        acc = acc / float(self.seed_avg)
        return acc.cpu().numpy()[:, 0].astype(np.float32)

    # -------------------------------------------------------------- render
    def render(self, tokens: np.ndarray, flux_z: np.ndarray,
               mask_scale: float | None = None) -> dict:
        """Render every frame of one window.

        ``mask_scale`` overrides ``self.mask_scale`` for this call only, so the
        ablation figure can re-render at another scale without leaving the
        renderer in a state the next window would inherit.
        """
        flux_z = np.asarray(flux_z, np.float32).reshape(-1)
        if flux_z.size != self.flux_dim:
            raise SystemExit(
                f"this DDPM checkpoint consumes {self.flux_dim}-point windows, "
                f"got {flux_z.size}.  Its flux MLP has "
                f"{self.flux_dim} inputs baked into the weights, so a shorter or "
                f"longer curve cannot be fed to it.  The L16-S8 dataset is "
                f"exactly {self.flux_dim} frames x 12 h.")

        maps = self.build_mask(tokens, mask_scale=mask_scale)
        cond = np.stack([self.make_input(maps, flux_z, f)
                         for f in range(maps.shape[0])])
        wflux = np.repeat(flux_z[None, :], maps.shape[0], axis=0)

        raw = self.sample(cond, wflux)
        fixed = np.stack([_fix_offdisc(p, self.outer, -1.0) for p in raw])
        return dict(
            stage="ddpm",
            images=fixed.astype(np.float32),
            images_raw=raw.astype(np.float32),
            masks=maps.astype(np.float32),
            disc=self.disc.astype(np.float32),
            flux_z=flux_z,
            mask_nonzero_cells=int((maps > 0).any(0).sum()),
            sky_raw=float(raw[:, self.outer].mean()),
            sky_fixed=float(fixed[:, self.outer].mean()),
            disc_mean_pred=float(raw[:, self.inner].mean()),
            n_params=self.n_params,
            checkpoint=self.ckpt,
            device=self.device,
            mask_scale=float(self.mask_scale if mask_scale is None
                             else float(mask_scale)),
            ddim_steps=int(self.steps),
            sampler_seed=None if self.seed is None else int(self.seed),
            sampler_seed_avg=int(self.seed_avg),
        )

    # ------------------------------------------------- recover ground truth
    def load_gt(self, window) -> np.ndarray | None:
        """Load the PNG frames matching this window, if they exist on disk.

        The upstream pipeline resizes 480x480 PNGs to 240x240 through
        ``get_transforms_video("center", (240, 240))`` and normalises to
        ``[-1, 1]`` with mean=std=0.5.  Replaying that exact transform is the
        only way the comparison stays comparable to the checkpoint's training
        targets, so the transform is imported rather than re-implemented.

        Two frame sources, tried in this order: the per-window
        ``figure/.../<stem>/`` folder the ``report_v2`` dataset ships, then the
        flat one-file-per-timestamp folder ``sora_export``'s 2020 frames come
        from.
        """
        import torch
        from PIL import Image

        from opensora.datasets.utils import get_transforms_video

        from .sr_window import _find_figure_dir, find_frames

        files = None
        folder = _find_figure_dir(window.origin, window.name) \
            if window.origin and os.path.exists(window.origin) else None
        if folder:
            files = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                           if f.lower().endswith((".png", ".jpg", ".jpeg")))
            if len(files) < window.T:
                files = None
        if files is None:
            files = find_frames(window.timestamps)
        if not files:
            # The raw ``figure/`` tree was not migrated; the DDPM cache holds the
            # same frames already put through the transform below, so reuse them.
            from . import sr_cache
            cached = sr_cache.gt_for_window(window)
            if cached is not None and cached.shape[-2:] == (self.RES, self.RES):
                return cached
            return None
        frames = np.stack([
            np.asarray(Image.open(path).convert("RGB")) for path in files[:window.T]
        ])                                              # [T, H, W, C] uint8
        if self._video_tf is None:
            self._video_tf = get_transforms_video("center", (self.RES, self.RES))
        video = torch.from_numpy(frames).permute(0, 3, 1, 2)   # TCHW
        video = self._video_tf(video)                          # TCHW float
        return video.permute(1, 0, 2, 3).mean(0).numpy().astype(np.float32)

    def compare(self, gt: np.ndarray, pred_raw: np.ndarray,
                pred_fixed: np.ndarray, thr: float = sr_config.SPOT_THR) -> dict:
        """Image- and spot-level agreement with the truth frames."""
        inner = self.inner
        mae = float(np.abs(pred_fixed - gt)[:, inner].mean())
        mse = float(((pred_fixed - gt)[:, inner] ** 2).mean())
        rows, ious, cons = [], [], []
        for f in range(gt.shape[0]):
            m = self._frame_metrics(gt[f], pred_raw[f], thr=thr)
            if not m:
                rows.append(dict(frame=f, has_spot=False))
                continue
            rows.append(dict(frame=f, has_spot=True, iou=m["iou"],
                             contrast=m["contrast"], gt_area=m["gt_area"],
                             centroid_px=m.get("centroid")))
            ious.append(m["iou"])
            if np.isfinite(m["contrast"]):
                cons.append(m["contrast"])
        return dict(
            thr=thr,
            frames_with_gt_spot=len(ious),
            iou_mean=float(np.mean(ious)) if ious else None,
            contrast_mean=float(np.mean(cons)) if cons else None,
            mae_disc=mae,
            psnr_disc=float(10 * np.log10(4.0 / max(mse, 1e-12))),
            per_frame=rows,
        )


#: Kept for symmetry with ``sr_unet``: the checkpoint this package renders with.
def default_checkpoint() -> str:
    return sr_config.RENDER_CKPT
