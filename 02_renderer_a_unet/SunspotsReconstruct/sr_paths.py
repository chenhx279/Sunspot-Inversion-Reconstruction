# -*- coding: utf-8 -*-
"""Path bootstrap for the two upstream projects.

The PINN (``solar_dataset/pinn_lc``) and the spot U-Net (``unet_delivery``) are
consumed **unmodified**; this module only makes them importable.  ``pipeline``
already inserts its own directory and ``spot_count``; ``train_spot_unet`` inserts
``origin_opensora``.  We replicate the same setup so that importing our package
first gives the same module graph as running the upstream scripts directly.

Order matters: ``spot_count/config.py`` is imported by ``spot_count/api.py`` as a
bare ``config``, so ``spot_count`` must be on ``sys.path``.  No module in
``pinn_lc`` or ``unet_delivery/evaluation`` is named ``config``, so there is no
shadowing risk -- but our own package must never be added as a bare search path,
which is why every local module carries the ``sr_`` prefix.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)

PINN_DIR = os.path.join(PROJECT_ROOT, "solar_dataset", "pinn_lc")
SPOT_COUNT_DIR = os.path.join(PROJECT_ROOT, "spot_count")
UNET_DIR = os.path.join(PROJECT_ROOT, "unet_delivery")
UNET_EVAL = os.path.join(UNET_DIR, "evaluation")
UNET_OPENSORA = os.path.join(UNET_DIR, "origin_opensora")
UNET_CKPT = os.path.join(UNET_EVAL, "out", "spot_unet.pt")

#: ``sora_bridge`` is a *code* dependency, not data.  The migration moved it
#: inside ``SunspotsReconstruct_DDPM`` (the DDPM package ships its own copy), so
#: look in both places rather than duplicating the package.
def _find_sora_bridge() -> str:
    env = os.environ.get("SUNSPOT_SORA_BRIDGE")
    cands = [env] if env else []
    cands += [os.path.join(PROJECT_ROOT, "sora_bridge"),
              os.path.join(PROJECT_ROOT, "SunspotsReconstruct_DDPM", "sora_bridge")]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "__init__.py")):
            return c
    return cands[-1]


SORA_BRIDGE_DIR = _find_sora_bridge()

#: The datasets are several GB and may be restored elsewhere after the move.
#: Each location can be pinned with an environment variable; otherwise the
#: canonical path is used and the callers fail loudly (``sr_cache`` can stand in
#: for the ``report_v2`` splits -- see that module).
REPORT_V2 = (os.environ.get("SUNSPOT_DATA_ROOT")
             or os.path.join(PROJECT_ROOT, "sunspot_Sora",
                             "sunspot-with-sora-reproduce", "dataset_report_v2"))
SORA_EXPORT = (os.environ.get("SUNSPOT_SORA_EXPORT")
               or os.path.join(PROJECT_ROOT, "sora_export"))
LIGHTCURVE_CSV = os.path.join(PROJECT_ROOT, "solar_dataset", "processed",
                              "08_lightcurve", "lightcurve.csv")

#: Flat folder of every HMI frame the U-Net pipeline ever rendered, one file per
#: timestamp, 2020-01-01 .. 2025-01-01.  The per-window
#: ``<split>/figure/360p/L16-S8/<stem>/`` folders only exist for the
#: ``report_v2`` windows (2021-11 onwards); the 2020 frames that ``sora_export``
#: pairs with live here instead.  Verified byte-identical to the per-window
#: copies for the dates both exist (2021-11-01 and 2021-11-08), so this is the
#: same pixel data the U-Net was trained on, not a re-render.
FLAT_FIGURE_DIR = (os.environ.get("SUNSPOT_FLAT_FIGURE")
                   or os.path.join(PROJECT_ROOT, "sunspot_Sora",
                                   "sunspot-with-sora-reproduce",
                                   "data_report_v2", "figure-360p"))

OUT_DIR = os.path.join(HERE, "out")

#: The DDPM project's cache holds the ``report_v2`` training/validation windows
#: as tensors.  ``sr_cache`` uses it read-only when the raw npz tree is absent.
#: Both DDPM copies are searched because the split is spread between them.
DDPM_CACHE_ROOTS = (
    os.path.join(PROJECT_ROOT, "DDPM", "evaluation", "out", "cache"),
    os.path.join(PROJECT_ROOT, "SunspotsReconstruct_DDPM", "DDPM",
                 "evaluation", "out", "cache"),
)


def _prepend(path: str) -> None:
    path = os.path.abspath(path)
    if os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)


def setup() -> None:
    """Make ``pipeline`` / ``spot_count`` / ``train_spot_unet`` importable."""
    # spot_count before pinn_lc so that a bare ``import config`` inside
    # spot_count still resolves to spot_count/config.py: neither pinn_lc nor
    # unet_delivery/evaluation ships a module called ``config``, so the only
    # requirement is that our own directory is never used as a bare search path.
    _prepend(SPOT_COUNT_DIR)
    _prepend(UNET_EVAL)
    _prepend(UNET_OPENSORA)
    _prepend(PINN_DIR)
    if PROJECT_ROOT not in sys.path:          # for the project-root sora_bridge
        sys.path.append(PROJECT_ROOT)
    # ``sora_bridge`` was moved into ``SunspotsReconstruct_DDPM`` by the
    # migration.  Append (never prepend) its parent: that folder also contains
    # its own ``spot_count`` / ``solar_dataset`` copies, and putting it first
    # would shadow this project's own packages.
    _sora_parent = os.path.dirname(SORA_BRIDGE_DIR)
    if (_sora_parent != PROJECT_ROOT and os.path.isdir(_sora_parent)
            and _sora_parent not in sys.path):
        sys.path.append(_sora_parent)
