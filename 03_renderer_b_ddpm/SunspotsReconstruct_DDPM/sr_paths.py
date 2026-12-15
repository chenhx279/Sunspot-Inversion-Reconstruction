# -*- coding: utf-8 -*-
"""Path bootstrap for ``SunspotsReconstruct_DDPM``.

The two upstream projects live **inside this folder** as byte-for-byte copies,
laid out exactly as they were next to each other in the original project root.
That matters, not just for tidiness: ``pinn_lc/pipeline.py`` resolves its sibling
``spot_count`` as ``dirname(dirname(__file__))/spot_count``, so keeping the same
depth makes the copied PINN find the *copied* ``spot_count`` without editing a
single line of it.

Layout::

    SunspotsReconstruct_DDPM/            <- ``HERE``, the package
    ├── solar_dataset/pinn_lc/           copy of solar_dataset/pinn_lc
    ├── spot_count/                      copy of spot_count
    ├── sora_bridge/                     copy of sora_bridge
    ├── DDPM/                            copy of DDPM
    │   ├── evaluation/                  ddpm_spot.py, spot_raster.py, ...
    │   ├── evaluation/out/ddpm.pt       the pixel-space DDPM checkpoint
    │   └── origin_opensora/             opensora (spot_mask, utils, ...)
    ├── sr_*.py                          this package
    └── out/                             figures, summaries, per-window dumps

Only the **data** is shared with the originals, read-only:
``dataset_report_v2`` / ``sora_export`` / the 360p PNG tree / ``phi_calib.json``.
Those are several GB (``solar_dataset`` alone is 125 GB), so they are resolved
from :data:`PROJECT_ROOT` = the parent of this package, with an environment
override each (``SUNSPOT_DATA_ROOT`` / ``SUNSPOT_SORA_EXPORT`` /
``SUNSPOT_FLAT_FIGURE``).  When the raw ``report_v2`` tree is missing,
:mod:`sr_cache` serves both splits read-only from the DDPM project's cache.

Nothing here writes to an upstream tree.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
#: ``F:\\project_2026`` -- where the datasets live.
PROJECT_ROOT = os.path.dirname(HERE)

# ------------------------------------------------------- copied upstream code
PINN_DIR = os.path.join(HERE, "solar_dataset", "pinn_lc")
SPOT_COUNT_DIR = os.path.join(HERE, "spot_count")
SORA_BRIDGE_DIR = os.path.join(HERE, "sora_bridge")

DDPM_DIR = os.path.join(HERE, "DDPM")
DDPM_EVAL = os.path.join(DDPM_DIR, "evaluation")
DDPM_OPENSORA = os.path.join(DDPM_DIR, "origin_opensora")
#: The pixel-space DDPM this package renders with.
DDPM_CKPT = os.path.join(DDPM_EVAL, "out", "ddpm.pt")
#: Spot-token table that ships with the DDPM copy (used by ``v2``/``ddpm`` training).
SPOT_CSV = os.path.join(DDPM_DIR, "spot_params", "spot_params_tokens.csv")

# -------------------------------------------------------------- shared data
#: The datasets live next to the code in the original layout, but they are big
#: and may be restored elsewhere after a move.  Each location can be pinned with
#: an environment variable; otherwise the canonical path is used (whether or not
#: it exists -- the callers fail loudly, and ``sr_cache`` can stand in for the
#: validation split).
_SORA_REPRO = os.path.join(PROJECT_ROOT, "sunspot_Sora",
                           "sunspot-with-sora-reproduce")
REPORT_V2 = (os.environ.get("SUNSPOT_DATA_ROOT")
             or os.path.join(_SORA_REPRO, "dataset_report_v2"))
SORA_EXPORT = (os.environ.get("SUNSPOT_SORA_EXPORT")
               or os.path.join(PROJECT_ROOT, "sora_export"))
LIGHTCURVE_CSV = os.path.join(PROJECT_ROOT, "solar_dataset", "processed",
                              "08_lightcurve", "lightcurve.csv")
#: Flat folder of every rendered HMI frame; the 2020 ``sora_export`` windows have
#: no per-window ``figure/`` folder, so their ground truth comes from here.
FLAT_FIGURE_DIR = (os.environ.get("SUNSPOT_FLAT_FIGURE")
                   or os.path.join(_SORA_REPRO, "data_report_v2", "figure-360p"))

OUT_DIR = os.path.join(HERE, "out")


def _prepend(path: str) -> None:
    path = os.path.abspath(path)
    if os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)


def _check() -> None:
    missing = [p for p in (PINN_DIR, SPOT_COUNT_DIR, DDPM_EVAL, DDPM_OPENSORA,
                           DDPM_CKPT) if not os.path.exists(p)]
    if missing:
        raise SystemExit(
            "SunspotsReconstruct_DDPM is missing copied project files:\n  "
            + "\n  ".join(missing)
            + "\nre-run the copy step (see README.md, section 'what is copied')")


def setup() -> None:
    """Make the copied ``pipeline`` / ``spot_count`` / ``opensora`` importable.

    ``spot_count/config.py`` is imported by ``spot_count/api.py`` as a bare
    ``import config``, so ``spot_count/`` must be on the path *before* anything
    else that might ship a module of that name.  Prepending in reverse priority
    order leaves ``PINN_DIR`` first, which is what the upstream
    ``SunspotsReconstruct`` does as well.
    """
    _check()
    _prepend(SPOT_COUNT_DIR)
    _prepend(DDPM_EVAL)
    _prepend(DDPM_OPENSORA)
    _prepend(PINN_DIR)
    for p in (HERE, PROJECT_ROOT):        # ``sora_bridge`` / this package
        if p not in sys.path:
            sys.path.append(p)


def checkpoint(name: str = "ddpm") -> str:
    """Absolute path of a checkpoint by stem (``ddpm``, ``v2_aug``, ...)."""
    if os.path.isabs(name) and os.path.exists(name):
        return name
    p = os.path.join(DDPM_EVAL, "out", name if name.endswith(".pt")
                     else name + ".pt")
    if not os.path.exists(p):
        raise SystemExit(f"no such checkpoint: {p}")
    return p


def data_root(preset: str) -> str:
    """Dataset root for a format preset, failing with an actionable message."""
    from . import sr_config
    root = sr_config.resolve_data_root(preset)
    if not os.path.isdir(os.path.join(root, "training")):
        raise SystemExit(
            f"dataset root {root!r} does not contain a 'training' split.\n"
            f"set SUNSPOT_DATA_ROOT, or run from F:\\project_2026")
    return root
