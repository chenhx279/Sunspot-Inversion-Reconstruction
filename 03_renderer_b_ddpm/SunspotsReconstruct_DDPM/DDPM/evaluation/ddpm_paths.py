# -*- coding: utf-8 -*-
"""Path resolution for the DDPM project.

This is a *copy* of ``unet_delivery`` with one difference: the dataset is not
expected to sit next to the code.  It lives in the Sora reproduction tree, and
``spot_params/spot_params_tokens.csv`` ships inside this folder.  Everything is
resolved from this file, so the folder can be moved as long as the dataset stays
put or ``SUNSPOT_DATA_ROOT`` is exported.

Precedence for every path: explicit environment variable, then the built-in
default, then a loud failure.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # .../DDPM

#: Where the rendered report images + brightness windows live.  This is shared
#: with ``unet_delivery`` and ``SunspotsReconstruct``; nothing here ever writes
#: into it.
#:
#: The project used to be hard-wired to ``F:\\project_2026``.  It is now
#: discovered instead: ``SUNSPOT_DATA_ROOT`` wins, then an upward search for the
#: canonical layout, then the expected location under the project root.  A
#: missing tree is reported by :func:`data_root`, it is never silently guessed.
def _find_project_root() -> str:
    h = ROOT
    for _ in range(6):
        if os.path.isdir(os.path.join(h, "solar_dataset")) or \
                os.path.isdir(os.path.join(h, "SunspotsReconstruct_DDPM")):
            return h
        nxt = os.path.dirname(h)
        if nxt == h:
            break
        h = nxt
    return os.path.dirname(ROOT)


def _discover_data_root() -> str:
    env = os.environ.get("SUNSPOT_DATA_ROOT")
    if env:
        return env
    h = ROOT
    for _ in range(6):
        for rel in (("sunspot_Sora", "sunspot-with-sora-reproduce",
                     "dataset_report_v2"),
                    ("dataset_report_v2",)):
            cand = os.path.join(h, *rel)
            if os.path.isdir(os.path.join(cand, "training")):
                return cand
        nxt = os.path.dirname(h)
        if nxt == h:
            break
        h = nxt
    return os.path.join(_find_project_root(), "sunspot_Sora",
                        "sunspot-with-sora-reproduce", "dataset_report_v2")


DEFAULT_DATA_ROOT = _discover_data_root()

SPOT_CSV = os.environ.get(
    "SUNSPOT_SPOT_CSV", os.path.join(ROOT, "spot_params", "spot_params_tokens.csv"))

OUT_DIR = os.path.join(HERE, "out")
CACHE_DIR = os.path.join(OUT_DIR, "cache")
FIG_DIR = os.path.join(HERE, "figures")
DATA_DIR = os.path.join(HERE, "results")

#: Image side length the whole project is built around.
RES = 240
#: Frames per window in every ``L16-S8`` folder.
NUM_FRAMES = 16
#: Limb radius as a fraction of the side.  Measured on the report PNGs.
DISC_FRAC = 0.476


def data_root() -> str:
    """Resolve the dataset root, failing with an actionable message."""
    root = os.environ.get("SUNSPOT_DATA_ROOT") or DEFAULT_DATA_ROOT
    if not os.path.isdir(os.path.join(root, "training")):
        raise SystemExit(
            f"dataset root {root!r} does not contain a 'training' split.\n"
            f"set SUNSPOT_DATA_ROOT to the folder holding training/ and validation/")
    return root


def split_dir(split: str) -> str:
    return os.path.join(data_root(), split)


def brightness_dir(split: str) -> str:
    return os.path.join(split_dir(split), "brightness", "L16-S8")


def figure_dir(split: str) -> str:
    return os.path.join(split_dir(split), "figure", "360p", "L16-S8")


def setup_env() -> None:
    """Export the variables the upstream scripts read, for this process."""
    os.environ.setdefault("SUNSPOT_DATA_ROOT", data_root())
    os.environ.setdefault("SUNSPOT_SPOT_CSV", SPOT_CSV)
    os.environ.setdefault("SUNSPOT_UNET_CKPT",
                          os.path.join(OUT_DIR, "spot_unet.pt"))


def add_opensora() -> str:
    """Put ``origin_opensora`` on ``sys.path`` so ``import opensora`` works."""
    cand = os.path.join(ROOT, "origin_opensora")
    if not os.path.isdir(os.path.join(cand, "opensora")):
        raise SystemExit(f"cannot find origin_opensora/opensora under {ROOT}")
    if cand not in sys.path:
        sys.path.insert(0, cand)
    return cand


def ensure_dirs() -> None:
    for d in (OUT_DIR, CACHE_DIR, FIG_DIR, DATA_DIR):
        os.makedirs(d, exist_ok=True)
