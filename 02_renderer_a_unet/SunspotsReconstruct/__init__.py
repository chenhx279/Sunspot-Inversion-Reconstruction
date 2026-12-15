# -*- coding: utf-8 -*-
"""One light curve in, one image and the sunspot parameters out.

    Light curve window ──► PINN ──► (lon, lat, area) per source ──► U-Net ──► disk

The two upstream projects (``solar_dataset/pinn_lc`` and ``unet_delivery``) are
imported unmodified; this package only adds input handling, the data transfer
between the two models, validity reporting and packaging.

Quick start (from ``F:\\project_2026``)::

    python -m SunspotsReconstruct --dataset report_v2 --split validation \\
        --window 20240711_120000

    python -m SunspotsReconstruct --npz path/to/20240103_000000.npz

    python -m SunspotsReconstruct --values "0.4,0.36,0.28,-0.1" \\
        --unit z --start 20240711_120000

See ``SunspotsReconstruct/README.md`` for the format of every input and output.
"""
from . import sr_config, sr_paths

__all__ = [
    "LightCurveWindow", "LightCurveReconstructor", "PinnInverter",
    "SpotRenderer", "Reconstruction", "load_window", "sr_config", "sr_paths",
]

__version__ = "1.0"


def __getattr__(name):
    """Lazy re-export so that ``import SunspotsReconstruct`` stays cheap."""
    if name == "LightCurveWindow":
        from .sr_window import LightCurveWindow
        return LightCurveWindow
    if name == "load_window":
        from .sr_window import load as load_window
        return load_window
    if name == "PinnInverter":
        from .sr_pinn import PinnInverter
        return PinnInverter
    if name == "SpotRenderer":
        from .sr_unet import SpotRenderer
        return SpotRenderer
    if name in ("LightCurveReconstructor", "Reconstruction"):
        from . import sr_pipeline
        return getattr(sr_pipeline, name)
    raise AttributeError(name)
