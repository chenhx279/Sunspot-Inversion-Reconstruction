# -*- coding: utf-8 -*-
"""Read-only fallback onto the DDPM project's own cache (both splits).

The renderer's raw dataset (``dataset_report_v2`` / ``sora_export``) is several
GB and is *not* part of the code copy.  When it has not been migrated, the DDPM
project's cache under ``DDPM/evaluation/out/cache/<split>/`` still holds the
exact tensors that project evaluates on:

``gt.npy``      ``(n_win, T, 240, 240)`` float16  ground-truth frames
``flux.npy``    ``(n_win, T)``           float32  per-frame z-scored brightness
``tokens.npy``  ``(n_win, T, 46)``       float32  spot tokens
``meta.json``   window names

``flux`` is the same ``npz['data']`` array :func:`sr_window.from_npz` reads, and
``gt`` comes out of the same ``get_transforms_video("center", 240)`` transform
:meth:`sr_render.DDPMRenderer.load_gt` applies, so reading them here is
bit-identical to reading the raw tree.  This module never writes: it is a
fallback, and the real dataset always wins when it is present.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import sr_paths


#: The cache is the DDPM/report_v2 dataset.  ``sora_export`` is a different
#: dataset with different z-score units, so it must never be served from here.
PRESET = "report_v2"


def supports(preset: str | None) -> bool:
    return preset == PRESET


#: The shipped copy has ``validation`` only; the original ``DDPM`` project next
#: to it has ``validation`` *and* ``training``.  Look in both, preferring the
#: copy this package ships with.
_CACHE_ROOTS = (
    os.path.join(sr_paths.DDPM_EVAL, "out", "cache"),
    os.path.join(sr_paths.PROJECT_ROOT, "DDPM", "evaluation", "out", "cache"),
)


def _candidates(split: str) -> list[str]:
    return [os.path.join(root, split) for root in _CACHE_ROOTS]


def cache_dir(split: str) -> str:
    """Directory of the first cache that actually holds ``split``."""
    for d in _candidates(split):
        if os.path.isfile(os.path.join(d, "meta.json")):
            return d
    return _candidates(split)[0]


def has(split: str) -> bool:
    return os.path.isfile(os.path.join(cache_dir(split), "meta.json"))


def meta(split: str) -> dict:
    with open(os.path.join(cache_dir(split), "meta.json"), "r",
              encoding="utf-8") as fh:
        return json.load(fh)


def names(split: str) -> list[str]:
    return list(meta(split)["names"]) if has(split) else []


def find_split(stem: str) -> str | None:
    """Which cached split holds ``stem`` (validation first, then training)."""
    for split in ("validation", "training"):
        if has(split) and stem in meta(split)["names"]:
            return split
    return None


def _index(split: str, stem: str) -> int:
    return meta(split)["names"].index(stem)


def z(split: str, stem: str) -> np.ndarray:
    """The window's z-scored brightness series, exactly as the npz stores it."""
    flux = np.load(os.path.join(cache_dir(split), "flux.npy"))
    return np.asarray(flux[_index(split, stem)], dtype=np.float32).copy()


def gt(split: str, stem: str) -> np.ndarray:
    """Ground-truth frames for one window, ``(T, 240, 240)`` float32."""
    arr = np.load(os.path.join(cache_dir(split), "gt.npy"), mmap_mode="r")
    return np.asarray(arr[_index(split, stem)], dtype=np.float32)


def gt_for_window(window) -> np.ndarray | None:
    split = (getattr(window, "meta", None) or {}).get("cache_split") \
        or find_split(window.name)
    if split is None:
        return None
    return gt(split, window.name)
