# -*- coding: utf-8 -*-
"""One light curve in, one image and the sunspot parameters out -- with a DDPM.

    Light curve window ──► PINN ──► (lon, lat, area) per source ──► DDPM ──► disk

The two upstream projects live inside this package as unmodified copies
(``solar_dataset/pinn_lc``, ``spot_count``, ``sora_bridge`` and ``DDPM``); this
package only adds input handling, the data transfer between the two models,
validity reporting, figures and packaging.

It is the sibling of ``SunspotsReconstruct``, which does the same thing with a
supervised spot U-Net (``unet_delivery``) as the second stage.  Every module that
does not name a renderer is a byte-for-byte copy of that project, so the two
chains can be compared line by line.

Quick start (from ``F:\\project_2026``)::

    python -m SunspotsReconstruct_DDPM --dataset report_v2 --split validation ^
        --window 20240711_120000

    python -m SunspotsReconstruct_DDPM --npz path/to/20240103_000000.npz

    python -m SunspotsReconstruct_DDPM.viz30 --n 30 --split validation

See ``SunspotsReconstruct_DDPM/README.md`` for the format of every input and
output, and for the honest-metric conventions the figures use.
"""
from . import sr_config, sr_paths

__all__ = [
    "LightCurveWindow", "LightCurveReconstructor", "PinnInverter",
    "DDPMRenderer", "Reconstruction", "load_window", "sr_config", "sr_paths",
]

__version__ = "1.0"


def __getattr__(name):
    """Lazy re-export so that ``import SunspotsReconstruct_DDPM`` stays cheap."""
    if name == "LightCurveWindow":
        from .sr_window import LightCurveWindow
        return LightCurveWindow
    if name == "load_window":
        from .sr_window import load as load_window
        return load_window
    if name == "PinnInverter":
        from .sr_pinn import PinnInverter
        return PinnInverter
    if name == "DDPMRenderer":
        from .sr_render import DDPMRenderer
        return DDPMRenderer
    if name in ("LightCurveReconstructor", "Reconstruction"):
        from . import sr_pipeline
        return getattr(sr_pipeline, name)
    raise AttributeError(name)
