# -*- coding: utf-8 -*-
"""Cached data pipeline that supports augmentation and per-frame flux.

Why not reuse ``train_spot_unet.build_split``
---------------------------------------------
That function rasterises the masks, holds everything as float32 in RAM, and
broadcasts ``flux.mean()`` into the light-curve channel.  Three things have to
change for the fix plan, and doing them through flags on the original would make
the baseline unreproducible:

1. **Step 1 (augmentation)** needs the tokens *before* rasterisation, redrawn
   every epoch.  Baking augmented masks into a cache would just memorise the
   augmented set instead.
2. **Step 2 (per-frame flux)** needs the frame's own brightness value rather than
   the window mean.  Measured on ``20211101_000000``: the 16 values span
   0.34-0.59, so the mean throws away real signal.
3. **Memory.** 186x16 samples at 5x240x240 float32 is 3.4 GB in RAM, and this
   machine has ~1 GB available.  Ground truth and masks therefore live in
   ``.npy`` memmaps on disk.

Layout written by :func:`build_cache` under ``out/cache/<split>/``::

    gt.npy       (n_win, 16, 240, 240)  float16   mean-over-RGB target frames
    tokens.npy   (n_win, 16, 46)        float32   spot tokens, unmodified
    flux.npy     (n_win, 16)            float32   per-frame brightness value
    meta.json    window names + shapes
"""
from __future__ import annotations

import json
import os

import numpy as np

from ddpm_paths import CACHE_DIR, NUM_FRAMES, RES
import spot_raster as SR

#: Frames fed to the network around the target frame: (offset, ...).
NEIGHBOURS = (-2, 0, 2)


# --------------------------------------------------------------------- build
def build_cache(split: str, force: bool = False, verbose: bool = True) -> str:
    """Materialise ``out/cache/<split>/`` from the dataset; return its path."""
    import ddpm_paths as P

    dst = os.path.join(CACHE_DIR, split)
    marker = os.path.join(dst, "meta.json")
    if os.path.exists(marker) and not force:
        if verbose:
            print(f"cache {split}: reusing {dst}")
        return dst

    os.makedirs(dst, exist_ok=True)
    P.add_opensora()
    from opensora.datasets.datasets import SunObservationDataset

    ds = SunObservationDataset(
        time_series_dir=P.figure_dir(split),
        brightness_dir=P.brightness_dir(split),
        spot_csv=P.SPOT_CSV, num_frames=NUM_FRAMES)

    n = len(ds)
    names = list(ds.sequence_dirs)
    gt = np.lib.format.open_memmap(os.path.join(dst, "gt.npy"), mode="w+",
                                   dtype=np.float16, shape=(n, NUM_FRAMES, RES, RES))
    tok = np.zeros((n, NUM_FRAMES, SR.SPOT_TOKEN_DIM), np.float32)
    flux = np.zeros((n, NUM_FRAMES), np.float32)
    for i in range(n):
        s = ds[i]
        cond = np.asarray(s["text"], np.float32).reshape(-1)
        vid = s["video"].mean(0).numpy().astype(np.float16)   # [T, H, W]
        t = min(NUM_FRAMES, vid.shape[0])
        gt[i, :t] = vid[:t]
        flux[i, :t] = cond[:NUM_FRAMES][:t]
        tok[i, :t] = cond[NUM_FRAMES:NUM_FRAMES + NUM_FRAMES * SR.SPOT_TOKEN_DIM] \
            .reshape(NUM_FRAMES, SR.SPOT_TOKEN_DIM)[:t]
        if verbose and (i + 1) % 40 == 0:
            print(f"  cache {split}: {i + 1}/{n}", flush=True)
    gt.flush()
    del gt
    np.save(os.path.join(dst, "tokens.npy"), tok)
    np.save(os.path.join(dst, "flux.npy"), flux)
    with open(marker, "w", encoding="utf-8") as fh:
        json.dump(dict(split=split, n_win=n, t=NUM_FRAMES, res=RES, names=names,
                       disc_frac=P.DISC_FRAC), fh, indent=2)
    if verbose:
        sz = sum(os.path.getsize(os.path.join(dst, f)) for f in os.listdir(dst))
        print(f"cache {split}: wrote {n} windows, {sz / 1e6:.0f} MB -> {dst}")
    return dst


# ------------------------------------------------------------------- access
class Split:
    """Read-only view over a cache, with optional per-epoch augmentation."""

    def __init__(self, split: str, augment: dict | None = None, seed: int = 0):
        import ddpm_paths as P

        d = build_cache(split, verbose=False)
        with open(os.path.join(d, "meta.json"), "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        self.split = split
        self.names = meta["names"]
        self.n_win = meta["n_win"]
        self.t = meta["t"]
        self.res = meta["res"]
        self.disc_frac = meta["disc_frac"]
        self._gt = np.load(os.path.join(d, "gt.npy"), mmap_mode="r")
        self.tokens = np.load(os.path.join(d, "tokens.npy"))
        self.flux = np.load(os.path.join(d, "flux.npy"))
        self.augment = augment or {}
        self.rng = np.random.default_rng(seed)
        self._aug: dict[int, np.ndarray] | None = None
        self._cache: dict[int, np.ndarray] = {}
        self.cache_size = 4
        self.epoch = -1

        from ddpm_metrics import disc_mask
        self.disc = disc_mask(self.res, self.disc_frac).astype(np.float32)

    # -------------------------------------------------------------- samples
    @property
    def n_samples(self) -> int:
        return self.n_win * self.t

    def win_of(self, idx: np.ndarray) -> np.ndarray:
        return np.asarray(idx) // self.t

    def frame_of(self, idx: np.ndarray) -> np.ndarray:
        return np.asarray(idx) % self.t

    def start_epoch(self, epoch: int) -> None:
        """Redraw the augmentation for a new epoch (no-op without ``augment``)."""
        self.epoch = epoch
        self._cache.clear()
        if not self.augment.get("on"):
            self._aug = None
            return
        import spot_augment

        self._aug = {}
        for w in range(self.n_win):
            self._aug[w] = spot_augment.augment_tokens(
                self.tokens[w], self.rng,
                shift=float(self.augment.get("shift", 0.0)),
                scale=float(self.augment.get("scale", 2.0)),
                drop=float(self.augment.get("drop", 0.0)))

    def window_masks(self, w: int) -> np.ndarray:
        """Normalised ``(t, res, res)`` mask for one window at the current epoch.

        Rasterising all 16 frames costs ~30 ms, so the result is kept in a tiny
        LRU.  Combined with window-major batching (see ``order``) each window is
        rasterised exactly once per epoch.
        """
        hit = self._cache.get(w)
        if hit is not None:
            return hit
        tok = self._aug[w] if self._aug is not None else self.tokens[w]
        raw = SR.raster(tok, self.res, area_scale=1.0)
        out = raw / (raw.max() + 1e-6)
        if len(self._cache) >= self.cache_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[w] = out
        return out

    def order(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample order that visits each window's 16 frames consecutively."""
        rng = rng or self.rng
        perm = rng.permutation(self.n_win)
        return (perm[:, None] * self.t + np.arange(self.t)[None, :]).ravel()

    # ---------------------------------------------------------------- batch
    def batch(self, idx: np.ndarray) -> dict:
        """Build ``(B, 5, H, W)`` inputs plus targets for a list of sample ids."""
        idx = np.asarray(idx, dtype=np.int64)
        wins = self.win_of(idx)
        frames = self.frame_of(idx)
        b = idx.size
        t = self.t

        x = np.empty((b, 5, self.res, self.res), np.float32)
        spot = np.empty((b, 1, self.res, self.res), np.float32)
        cache: dict[int, np.ndarray] = {}
        for k in range(b):
            w = int(wins[k])
            f = int(frames[k])
            if w not in cache:
                cache[w] = self.window_masks(w)
            m = cache[w]
            for c, off in enumerate(NEIGHBOURS):
                x[k, c] = m[min(max(f + off, 0), t - 1)]
            x[k, 3] = self.disc
            x[k, 4] = float(self.flux[w, f])          # per-frame, not the mean
            spot[k, 0] = m[f]

        gt = np.asarray(self._gt[wins, frames]).astype(np.float32)[:, None]
        return dict(x=x, y=gt, spot=spot, flux=self.flux[wins, frames],
                    wflux=self.flux[wins],        # (B, 16) whole light curve
                    win=wins, frame=frames)


def describe(split_obj: Split, n: int = 3) -> str:
    """One-line sanity summary, used by the CLI."""
    b = split_obj.batch(np.arange(n))
    return (f"{split_obj.split}: {split_obj.n_win} windows x {split_obj.t} frames "
            f"= {split_obj.n_samples} samples | x {b['x'].shape} "
            f"flux {float(b['x'][:, 4].mean()):+.3f} "
            f"spot{int((b['spot'] > 0).sum())}")
