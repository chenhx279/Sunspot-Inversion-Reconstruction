# -*- coding: utf-8 -*-
"""Format presets and validity gates.

Identical to ``SunspotsReconstruct/sr_config.py`` except for two things, both
introduced by the renderer swap (spot U-Net -> pixel-space DDPM):

``SPOT_CSV`` / ``UNET_SPOT_CSV``
    point at ``DDPM/spot_params/spot_params_tokens.csv``, the table the DDPM
    checkpoints were trained against.
``RENDER_*``
    the sampling knobs of the diffusion renderer.  ``RENDER_STEPS = 50`` and
    ``RENDER_SEED = 0`` are what ``DDPM/evaluation/eval_variants.py`` used, so the
    numbers here are comparable with that project's own table.

Everything about the light curve is untouched, because the PINN does not care
which renderer sits downstream:

Two upstream projects define the light curve in **different units**, and getting
this wrong shifts every recovered area by an order of magnitude:

``sora_export``  (PINN's own dataset, 2017-2020)
    ``data`` is the *z-scored brightness anomaly* ``brightness = -dF_rel``, i.e.
    the stored ``mean``/``std`` describe a quantity that is already zero-based.
        dF_rel = -(z*std + mean)

``report_v2``  (the renderer's dataset, 2021-2024)
    ``data`` is the z-score of the **absolute** disk-mean surface brightness
    (``brightness_v3_meta.json``: ``method = disk_mean_DATAMEAN``, ``mean ~ 0.99971``).
    The quiet-sun level is 1.0 by construction, so the anomaly has to be recovered
    before the z-score is undone:
        dF_rel = 1 - (z*std + mean)

Both collapse to ``deficit = reference - (z*std + mean)``, with
``reference = 0`` and ``reference = 1`` respectively.  ``dF_rel`` is positive
when the disk is *darker* than the baseline, which is the sign convention the
PINN was calibrated on (``config_lc`` ``deficit_sign = +1``).

Nothing here is fitted or guessed: every constant is read from the file the
upstream project wrote next to its own data.
"""
from __future__ import annotations

import json
import os

from . import sr_paths

PRESETS = {
    "sora_export": dict(
        kind="deficit_anomaly",
        reference=0.0,
        mean=-1.986308740444924e-05,
        std=9.616061171349522e-05,
        data_root=sr_paths.SORA_EXPORT,
        provenance=os.path.join(sr_paths.SORA_EXPORT, "stats.json"),
        year_span=(2017, 2020),
        note="PINN calibration domain (solar minimum). z describes a zero-based "
             "brightness anomaly.",
    ),
    "report_v2": dict(
        kind="absolute_intensity",
        reference=1.0,
        mean=0.9997140482228458,
        std=0.0003512685203201443,
        data_root=sr_paths.REPORT_V2,
        provenance=os.path.join(sr_paths.REPORT_V2, "brightness_v3_meta.json"),
        year_span=(2021, 2024),
        note="DDPM / U-Net training domain (solar maximum). z describes an "
             "absolute disk-mean intensity whose quiet level is 1.0.",
    ),
}

DEFAULT_PRESET = "report_v2"

# --------------------------------------------------------------- PINN
#: ``d1`` is the profile ``sora_bridge.export_spot_params`` uses for the
#: light-curve -> token path, so it is the default here too.
PINN_PROFILE = "d1"
PINN_N_MAX = 3
PINN_REFINE_EPOCHS = 200
PINN_REFINE_LR = 2e-3
PINN_PRIOR_WEIGHT = 0.3
#: Visibility / detectability gates applied when writing tokens.  Both are
#: upstream defaults and both are load-bearing: ``mu_min`` drops sources the
#: disk cannot show, ``snr_min`` drops the optimiser's degenerate rest-stop.
PINN_MU_MIN = 0.10
PINN_SNR_MIN = 3.0

# --------------------------------------------------------------- renderer
#: The pixel-space DDPM checkpoint used by ``sr_render.DDPMRenderer``.
RENDER_CKPT = sr_paths.DDPM_CKPT
#: DDIM steps and noise seed.  ``eval_variants.py`` used exactly these, and the
#: sampler is deterministic at ``eta=0``, so a window always renders the same way.
RENDER_STEPS = 50
RENDER_SEED = 0
#: How many independent DDIM draws to average into one image.  The sampler is
#: deterministic per seed, so the draws are ``RENDER_SEED + k`` for
#: ``k = 0 .. RENDER_SEED_AVG - 1`` -- extra noise inside one trajectory is not
#: what this does.  ``1`` is one sample from ``p(x0 | c)``; ``2`` (the default)
#: is an estimate of ``E[x0 | c]`` and paints about a quarter of the spot area
#: for the same tokens, which is the only knob that actually moves that number
#: (``mask_scale`` barely moves it -- see README 6.1).  ``verify_parity`` pins
#: this to 1 on purpose: it compares against the upstream **single-sample**
#: sampler, so anything else would stop being a parity test.
RENDER_SEED_AVG = 2
#: ``spot_raster.raster(area_scale=...)``.  **Must stay 1.0 for real results**:
#: ``data_v2.Split.window_masks`` rasterises training masks at 1.0, so anything
#: else hands the denoiser a mask size it has never seen.  Exposed only so the
#: ablation figure can show what that shift costs.
RENDER_MASK_SCALE = 1.0

#: Spot-token table for the renderer's own dataset (kept for parity with the
#: upstream config; nothing in the light-curve -> image path reads it).
SPOT_CSV = sr_paths.SPOT_CSV

# --------------------------------------------------------------- image space
#: Side length the whole project is built around.
UNET_RES = 240
#: Spot threshold.  Must be the same value for ground truth and prediction;
#: -0.98 matches only the deepest umbra pixels and makes a working model look
#: dead (``unet_delivery/README.md`` 6.1).
SPOT_THR = -0.60

# --------------------------------------------------------------- gates
#: ``spot_count/config.AMP_IDENTIFIABLE``: windows whose activity proxy
#: ``p99 - p1`` of the deficit exceeds this are outside the regime where a
#: window-local inversion yields an *exact* answer -- N and the areas become
#: lower bounds.  Reused here as the "am I still in the calibrated regime" gate.
AMP_IDENTIFIABLE = 2.5e-4
#: p90 of ``dF_rel`` over the PINN's own 1179 calibration frames.
PINN_DOMAIN_P90 = 5.39e-5
#: Largest ``dF_rel`` present in the PINN's calibration data.
PINN_DOMAIN_MAX = 1.15e-3
#: The PINN was calibrated on 56-frame (~55 day, two rotations) windows; an
#: L16 window spans 15 x 12 h = 7.5 days, i.e. 0.28 rotations.
PINN_DOMAIN_DAYS = 55.0
#: ``spot_count`` grid the parametric family can return a latitude from.
COUNT_LAT_GRID = (-30.0, -15.0, 0.0, 15.0, 30.0)

#: Default artefact folder (``SunspotsReconstruct_DDPM/out``).
OUT_DIR = sr_paths.OUT_DIR


def get_preset(name: str) -> dict:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    p = dict(PRESETS[name])
    if os.path.exists(p["provenance"]):
        with open(p["provenance"], "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        # Trust the file over the hard-coded copy, but keep the constants
        # readable for anyone who only looks at this module.
        for key in ("mean", "std"):
            if key in meta:
                p[key] = float(meta[key])
        p["loaded_from"] = p["provenance"]
    return p


def preset_for_path(path: str) -> str:
    """Infer the preset from where a window file lives."""
    path = os.path.abspath(path).lower().replace("\\", "/")
    for name in ("sora_export", "dataset_report_v2"):
        if f"/{name}/" in path or path.startswith(name):
            return "sora_export" if name == "sora_export" else "report_v2"
    return DEFAULT_PRESET


def resolve_data_root(preset: str) -> str:
    return get_preset(preset)["data_root"]
