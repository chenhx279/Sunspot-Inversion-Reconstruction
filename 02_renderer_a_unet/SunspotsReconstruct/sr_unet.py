# -*- coding: utf-8 -*-
"""Stage 2: sunspot tokens -> reconstructed solar disk (spot U-Net).

Thin wrapper around ``unet_delivery/evaluation``.  The four upstream pieces are
used verbatim, in the same order the trainer used them:

    tokens --build_spot_mask--> (T,240,240) map --/max--> normalised map
            --make_input------> (T,5,240,240)      (t-2, t, t+2, disc, flux)
            --SpotUNet--------> (T,240,240) raw prediction
            --fix_offdisc-----> sky pinned to -1.0

The two documented traps are handled here rather than left to the caller:
the checkpoint has a **3-channel head** and must be loaded with ``load_any``, and
the off-disc sky must be repaired afterwards (``README.md`` 4.1 / 6.4).

The ground-truth loader exists only for verification; the pipeline never needs
it.
"""
from __future__ import annotations

import os

import numpy as np

from . import sr_config


def _import_unet():
    """Import the U-Net modules, which wire up ``opensora`` on import."""
    from . import sr_paths
    sr_paths.setup()
    import train_spot_unet as T          # noqa: N812  (sets up origin_opensora)
    from load_spot_unet import fix_offdisc, load_any
    from opensora.datasets.spot_mask import build_spot_mask
    from spot_metrics import frame_metrics
    return T, load_any, fix_offdisc, build_spot_mask, frame_metrics


class SpotRenderer:
    """Mask -> image.  One instance covers every frame of every window."""

    #: Pixels of the disc rim to drop before calling anything a "spot".
    #: ``disc_mask`` ends where the sky begins, so the 480->240 area resample
    #: leaves a 1-2 px ring whose value crosses ``SPOT_THR`` all the way round.
    #: That ring is ~700 px of an 1150 px "spot" count on a blank sun -- it is
    #: what makes an empty 2020 frame look like it has several hundred spot
    #: pixels.  8 px of a 114 px radius removes it and nothing else.
    RIM_ERODE = 8

    def __init__(self, ckpt: str | None = None, device: str | None = None,
                 mask_scale: float = 1.0):
        self.T, load_any, fix_offdisc, build_spot_mask, frame_metrics = _import_unet()
        self._fix_offdisc = fix_offdisc
        self._build_spot_mask = build_spot_mask
        self._frame_metrics = frame_metrics
        ckpt = ckpt or sr_paths_default()
        self.ckpt = os.path.abspath(ckpt)
        self.mask_scale = float(mask_scale)
        if device in (None, "auto"):
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.model = load_any(self.ckpt, device=self.device)
        self.disc = self.T.disc_mask(self.T.RES)
        self.inner = self.disc > 0
        self.outer = self.disc == 0
        from scipy import ndimage
        self.inner_eroded = ndimage.binary_erosion(self.inner,
                                                   iterations=self.RIM_ERODE)
        self._video_tf = None

    # ------------------------------------------------------- rim-free spots
    def spots(self, img: np.ndarray, thr: float = sr_config.SPOT_THR) -> np.ndarray:
        """Boolean spot mask on the rim-free disc.

        This is deliberately **not** what ``frame_metrics`` computes.  Upstream
        uses ``disk = fill_holes(gt > -0.98)``, which keeps the limb ring, so its
        ``gt_area`` is ~700 px on a blank sun and its IoU is diluted by a ring
        that no smooth prediction can reproduce.  Any figure that claims "this
        is how well the spots were reconstructed" has to exclude the ring, so
        the figures use this instead and say so.
        """
        return (np.asarray(img) <= thr) & self.inner_eroded

    def contrast_inner(self, gt: np.ndarray, pred: np.ndarray,
                       thr: float = sr_config.SPOT_THR) -> float | None:
        """Rim-free contrast: ``pred(quiet) - pred(GT spot)``.

        **This is not** ``frame_metrics.contrast``, and the difference is not
        cosmetic.  Upstream builds its masks from ``fill_holes(gt > -0.98)``,
        which spans the limb ring; the ring is by far the darkest thing the
        U-Net produces (it is the only place it goes below ``SPOT_THR``), so
        the upstream number mostly measures how well the ring was reproduced.
        Measured on ``20211215_000000``: upstream ``+0.654``, rim-free
        ``+0.005``.  Report this one when the claim is about sunspots.
        """
        from scipy import ndimage

        g = self.spots(gt, thr)
        if not g.sum():
            return None
        quiet = self.inner_eroded & ~ndimage.binary_dilation(g, iterations=3)
        if quiet.sum() < 50:
            return None
        return float(np.asarray(pred)[quiet].mean() - np.asarray(pred)[g].mean())

    def corr_inner(self, gt: np.ndarray, pred: np.ndarray) -> float | None:
        """Pearson r between GT and prediction inside the rim-free disc.

        Graded and threshold-free, so it answers "is the darkening in the right
        *place*" even when the amplitude never reaches ``SPOT_THR``.

        Caveat: the solar disc darkens towards the limb in **both** images, and
        that shared centre-to-limb gradient alone gives r ~ 0.4-0.5.  Use
        ``corr_flat`` when the question is about sunspots.
        """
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
        """Per-annulus mean of ``img`` over ``mask``, broadcast back to pixels."""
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
        """Pearson r after removing each image's own centre-to-limb profile.

        This is the threshold-free "is the spot in the right place" number;
        ``corr_inner`` is inflated by the CLV both images share.
        """
        from scipy import ndimage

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
        """Contrast with the quiet reference drawn from the *same annulus*.

        ``contrast_inner`` compares the spot against the whole quiet disc, so
        the centre-to-limb gradient leaks in whenever the spot sits off centre.
        Here every GT-spot pixel is compared with the quiet pixels of its own
        annulus, which removes that bias.  This is the number the figures plot.
        """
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
            # IoU is undefined without a ground-truth spot to find; returning 0
            # there would read as "the model failed" instead of "nothing to find".
            iou=(inter / union) if (g.sum() and union) else None,
            coverage=(inter / int(g.sum())) if g.sum() else None,
            contrast_inner=self.contrast_inner(gt, pred, thr),
            contrast_matched=self.contrast_matched(gt, pred, thr),
            corr=self.corr_inner(gt, pred),
            corr_flat=self.corr_flat(gt, pred),
            # What the same prediction could score if __SPOT_THR__ were picked
            # per frame from its own value distribution.  Separates "the spots
            # are in the wrong place" from "they are in the right place but too
            # shallow to cross a fixed threshold".
            iou_best=iou_best,
            thr_best=thr_best,
        )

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

    # ------------------------------------------------------------- inspect
    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    # --------------------------------------------------------------- build
    def build_mask(self, tokens: np.ndarray) -> np.ndarray:
        """``(T,46)`` tokens -> normalised ``(T,240,240)`` spot map."""
        tokens = np.asarray(tokens, np.float32)
        if tokens.ndim == 1:                      # flat T*46 vector
            tokens = tokens.reshape(-1, 46)
        maps = self._build_spot_mask(
            tokens, int(tokens.shape[0]), grid=self.T.RES, gain=1.0,
            area_scale=self.mask_scale)
        return maps / (maps.max() + 1e-6)

    # -------------------------------------------------------------- render
    def render(self, tokens: np.ndarray, flux_z: np.ndarray) -> dict:
        """Render every frame of one window."""
        import torch

        maps = self.build_mask(tokens)
        flux_z = np.asarray(flux_z, np.float32).reshape(-1)
        batch = np.stack([self.T.make_input(maps, flux_z, f, self.disc)
                          for f in range(maps.shape[0])])
        with torch.no_grad():
            raw = self.model(torch.from_numpy(batch).to(self.device))
        raw = raw.cpu().numpy()[:, 0]
        fixed = np.stack([self._fix_offdisc(p, self.outer, -1.0) for p in raw])
        return dict(
            stage="unet",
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
            mask_scale=self.mask_scale,
        )

    # ------------------------------------------------- recover ground truth
    def load_gt(self, window) -> np.ndarray | None:
        """Load the PNG frames matching this window, if they exist on disk.

        The upstream pipeline resizes 480x480 PNGs to 240x240 through
        ``get_transforms_video("center", (240, 240))`` (``UCFCenterCropVideo``:
        scale the short edge to 240, then a no-op centre crop) and normalises to
        ``[-1, 1]`` with mean=std=0.5.  Replaying that exact transform is the only
        way the comparison stays comparable to the checkpoint's training targets,
        so the transform is imported rather than re-implemented.

        Two frame sources, tried in this order: the per-window
        ``figure/.../<stem>/`` folder the ``report_v2`` dataset ships, then the
        flat one-file-per-timestamp folder ``sora_export``'s 2020 frames come
        from.  The flat files were checked byte-identical to the per-window ones
        on the dates where both exist, so mixing them cannot skew the score.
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
            # same frames already put through this transform, so reuse them.
            from . import sr_cache
            cached = sr_cache.gt_for_window(window)
            if cached is not None and cached.shape[-2:] == (self.T.RES, self.T.RES):
                return cached
            return None
        frames = np.stack([
            np.asarray(Image.open(path).convert("RGB")) for path in files[:window.T]
        ])                                              # [T, H, W, C] uint8
        if self._video_tf is None:
            self._video_tf = get_transforms_video(
                "center", (self.T.RES, self.T.RES))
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


def sr_paths_default() -> str:
    from . import sr_paths
    return sr_paths.UNET_CKPT
