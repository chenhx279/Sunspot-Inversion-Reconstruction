# -*- coding: utf-8 -*-
"""Kepler-17 (KIC 10619192) setup for the light-curve -> spot -> image chain.

Why this file exists
--------------------
``SunspotsReconstruct`` is hard-wired to the **Sun**: ``sr_config.PRESETS`` holds
two solar brightness<->``dF_rel`` maps, and ``LightCurveWindow.geometry()`` asks
sunpy for the heliographic ``B0``/``L0`` of the observation dates.  Both are
wrong for another star, and both are needed before the PINN can be called.  So
this module supplies the two star-specific things and nothing else.

``preset "kepler17"``
    ``z = (relative_flux - mean) / std`` and ``deficit = 1 - relative_flux``.
    Kepler's ARC2 flux is *already* normalised so the unspotted level is 1.0,
    which is exactly the ``absolute_intensity`` kind the ``report_v2`` solar
    preset uses -- only the two statistics differ.  They are measured from the
    data and written to ``kepler17_preset.json`` (the same provenance-file
    mechanism ``sr_config.get_preset`` already implements for the solar presets),
    so the numbers are auditable instead of being pasted into code.

``geometry()`` for Kepler-17
    Replaced, not patched, for the ``kepler17`` preset only::

        B0(t) = 0
        L0(t) = 360 * (BJD_tdb - 2454964.512) / 12.01   (mod 360)

    ``B0 = 0`` because the 12.01 d photometric period is recovered from a spot
    modulation that persists for years, which requires the rotation axis to lie
    close to the plane of the sky (equator-on); there is no solar-like
    observable latitude drift to model.  ``L0`` uses Lanza et al. (2019)'s own
    convention: zero point at BJD TDB 2454964.512, positive in the direction of
    rotation, reference period 12.01 d.  Using the solar ephemeris instead would
    inject a +-7.25 deg ``B0`` wobble and a 365-day ``L0`` that have no physical
    meaning here.

    The exact grid BJD values are read back from ``bjd_index.json`` (written by
    ``step1``) rather than re-derived from the ``YYYYMMDD_HHMMSS`` strings, so no
    Julian-date round-trip error enters the longitude.

What is *not* adjusted
----------------------
``PINN_DOMAIN_P90``, ``AMP_IDENTIFIABLE``, the U-Net and every metric stay at
their solar values on purpose: the point of the exercise is to see what the
solar-calibrated chain does with a stellar light curve, and silently rescaling
it would hide the answer.  ``--amp-scale`` exists for the reader who wants the
in-domain variant, and ``step1`` reports each window's amplitude against the
solar calibration limit.

Layout
------
Scripts live in the benchmark working directory (``data_package/``), outputs go
next to the reviewed data (``data_package/data_package/``), which is what
``data_package/data_package/README.md`` describes as the intended arrangement.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))          # .../data_package
SANDBOX = os.path.dirname(HERE)                            # .../project_2026
DELIVERY = os.path.join(HERE, "data_package")

# -------------------------------------------------------------------- the star
#: KIC 10619192 / KOI-203 / Kepler-17, an early-K dwarf.
STAR = "Kepler-17"
KIC = "KIC 10619192"
#: Photometric (spot-modulation) rotation period, days.  Lanza et al. (2019).
P_ROT_DAYS = 12.01
#: Longitude zero point: the central meridian facing Earth at this BJD TDB.
L0_ZERO_BJD = 2454964.512

#: Kepler-17b, for transit masking.  P and T0 from Desert et al. (2011).
PLANET_P_DAYS = 1.4853533
PLANET_T0_BJD = 2455185.8385
#: Half-duration of the masked transit window, days.  The transit is ~2.2 h
#: flat-bottomed; 1.5x that on each side removes ingress/egress plus the first
#: point outside it, where the planet's finite angular size still biases the
#: flux at the ~1e-4 level -- the same order as the solar signal being fitted.
TRANSIT_HALF_DAYS = 0.09

# --------------------------------------------------------------- the windows
#: The chain's native grid: 16 samples 12 h apart = 7.5 d.  Kept at the Sun's
#: cadence rather than stretched to one rotation (which would be 18 h) because
#: the renderer's temporal neighbourhood is -2/+2 *frames*, i.e. +-1 day, and
#: changing the cadence would change what that neighbourhood means for the
#: image.  7.5 d is 0.62 P_rot here versus 0.30 P_rot on the Sun, so a window
#: covers *more* rotational phase than the training data, not less.
N_FRAMES = 16
STEP_HOURS = 12.0
SPAN_DAYS = (N_FRAMES - 1) * STEP_HOURS / 24.0            # 7.5

# ------------------------------------------------------------------- the paths
SRC_CSV = os.path.join(DELIVERY, "input_data", "photometry",
                       "lanza2019_ARC2_Q4-Q6.csv")
FIG_DIR = os.path.join(DELIVERY, "figures20_kepler17")
WIN_DIR = os.path.join(DELIVERY, "kepler17_windows")

WORK = os.path.join(HERE, "work")
#: Dataset root shaped like ``dataset_report_v2`` so ``sr_window.list_windows``
#: and ``sr_config.resolve_data_root`` work unchanged.
DS_ROOT = os.path.join(WORK, "dataset_kepler17")
SPLIT = "training"
BRIGHT_DIR = os.path.join(DS_ROOT, SPLIT, "brightness", "L16-S8")
PRESET_JSON = os.path.join(DS_ROOT, "kepler17_preset.json")
BJD_INDEX = os.path.join(DS_ROOT, "bjd_index.json")
CURVE_JSON = os.path.join(DS_ROOT, "cleaned_curve.json")

PRESET_NAME = "kepler17"

# 2026-12 grouped layout: this project lives in 99_support, while the two
# renderer packages live under sibling 02_/03_ folders.  Add those roots so the
# original ``from SunspotsReconstruct import ...`` imports keep working without
# changing the two renderer packages.  In the old flat layout the extra paths do
# not exist and are ignored.
_GROUP_ROOT = os.path.dirname(SANDBOX)                 # .../02_projects
_PROJECT_DIRS = (
    os.path.join(_GROUP_ROOT, "02_renderer_a_unet"),
    os.path.join(_GROUP_ROOT, "03_renderer_b_ddpm"),
)
for _p in (SANDBOX, *_PROJECT_DIRS):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def ensure_dirs() -> None:
    for d in (WORK, BRIGHT_DIR, FIG_DIR, WIN_DIR):
        os.makedirs(d, exist_ok=True)


# ------------------------------------------------------------- BJD <-> display
def bjd_to_stamp(bjd: float) -> str:
    """``BJD_TDB`` -> ``YYYYMMDD_HHMMSS``, the only format ``sr_window`` parses.

    ``time_bjd_tdb`` in the CDS tables is a **full Julian Date** (2455185.377 =
    2009-12-31.97), not a JD offset -- the offset columns are the neighbours
    ``time_bkjd`` and ``time_bjd_minus_2454900``.  Adding 2400000.5 here would
    produce year 858.

    The JD -> calendar conversion is Meeus, *Astronomical Algorithms* ch. 7.
    Used only for display, ordering and ``span_days``; the physics reads the BJD
    back from ``bjd_index.json``, so this 1-second granularity never reaches a
    longitude.
    """
    jd = float(bjd)
    z_f = jd + 0.5
    z = int(np.floor(z_f))
    f = z_f - z
    if z < 2299161:
        a = z
    else:
        alpha = int(np.floor((z - 1867216.25) / 36524.25))
        a = z + 1 + alpha - int(np.floor(alpha / 4))
    b = a + 1524
    c = int(np.floor((b - 122.1) / 365.25))
    d = int(np.floor(365.25 * c))
    e = int(np.floor((b - d) / 30.6001))
    day_frac = b - d - int(np.floor(30.6001 * e)) + f
    day = int(np.floor(day_frac))
    month = e - 1 if e < 14 else e - 13
    year = c - 4716 if month > 2 else c - 4715
    secs = (day_frac - day) * 86400.0
    hh = int(secs // 3600)
    mm = int((secs - hh * 3600) // 60)
    ss = int(round(secs - hh * 3600 - mm * 60))
    if ss >= 60:                       # rounding, not a bug: carry upward
        ss -= 60
        mm += 1
    if mm >= 60:
        mm -= 60
        hh += 1
    carry = 0
    if hh >= 24:
        hh -= 24
        carry = 1
    dt = _dt.date(year, month, day) + _dt.timedelta(days=carry)
    return f"{dt:%Y%m%d}_{hh:02d}{mm:02d}{ss:02d}"


def stamp_to_bjd(stamp: str) -> float:
    """Inverse of :func:`bjd_to_stamp`; fallback only."""
    dt = _dt.datetime.strptime(str(stamp).strip(), "%Y%m%d_%H%M%S")
    return 2440587.5 + (dt - _dt.datetime(1970, 1, 1)).total_seconds() / 86400.0


def phase(bjd, period: float = P_ROT_DAYS, zero: float = L0_ZERO_BJD):
    """Rotational phase in [0, 1), Lanza's convention."""
    return ((np.asarray(bjd, float) - zero) / period) % 1.0


# --------------------------------------------------------------- preset wiring
def register_preset(mean: float, std: float) -> dict:
    """Install (or refresh) the ``kepler17`` preset in ``sr_config.PRESETS``.

    ``get_preset`` re-reads ``mean``/``std`` from the provenance file when it
    exists, so writing that file is what makes the numbers reproducible; the
    arguments here are only the fallback for a tree where the file is absent.
    """
    from SunspotsReconstruct import sr_config

    os.makedirs(os.path.dirname(PRESET_JSON), exist_ok=True)
    with open(PRESET_JSON, "w", encoding="utf-8") as fh:
        json.dump(dict(star=STAR, kic=KIC, kind="absolute_intensity",
                       reference=1.0, mean=float(mean), std=float(std),
                       period_rot_days=P_ROT_DAYS, l0_zero_bjd=L0_ZERO_BJD,
                       source=os.path.relpath(SRC_CSV, SANDBOX)), fh, indent=2)

    sr_config.PRESETS[PRESET_NAME] = dict(
        kind="absolute_intensity",
        reference=1.0,
        mean=float(mean),
        std=float(std),
        data_root=DS_ROOT,
        provenance=PRESET_JSON,
        year_span=(2010, 2010),
        note=f"{STAR}: ARC2 relative flux normalised to an unspotted level of "
             f"1.0; rotation period {P_ROT_DAYS} d",
    )
    return sr_config.get_preset(PRESET_NAME)


def load_bjd_index() -> dict:
    if not os.path.exists(BJD_INDEX):
        return {}
    with open(BJD_INDEX, "r", encoding="utf-8") as fh:
        return json.load(fh)["windows"]


def save_bjd_index(entries: dict, meta: dict) -> None:
    os.makedirs(os.path.dirname(BJD_INDEX), exist_ok=True)
    with open(BJD_INDEX, "w", encoding="utf-8") as fh:
        json.dump(dict(meta=meta, windows=entries), fh, indent=2)


# --------------------------------------------------------------- geometry hook
_BJD_CACHE: dict = {}
_ORIG_GEOMETRY = None


def _k17_geometry(self):
    """``(B0, L0)`` in degrees for Kepler-17 -- see the module docstring."""
    if self.preset != PRESET_NAME:
        return _ORIG_GEOMETRY(self)

    idx = _BJD_CACHE.get("idx")
    if idx is None:
        idx = load_bjd_index()
        _BJD_CACHE["idx"] = idx
    bjd = idx.get(self.name)
    if bjd is None or len(bjd) != self.T:
        bjd = [stamp_to_bjd(t) for t in self.timestamps]
    t = np.asarray(bjd, dtype=float)
    return np.zeros_like(t), (360.0 * (t - L0_ZERO_BJD) / P_ROT_DAYS) % 360.0


def install_geometry() -> None:
    """Replace ``LightCurveWindow.geometry`` for the ``kepler17`` preset only.

    A monkeypatch rather than a subclass because every caller in
    ``SunspotsReconstruct`` goes through ``sr_window.from_npz`` / ``from_json``,
    and ``sr_pinn.PinnInverter.run`` takes the window as an opaque object.  The
    original is kept and delegated to for every other preset, so the solar paths
    stay bit-identical.
    """
    global _ORIG_GEOMETRY
    from SunspotsReconstruct import sr_window

    if _ORIG_GEOMETRY is None:
        _ORIG_GEOMETRY = sr_window.LightCurveWindow.geometry
    sr_window.LightCurveWindow.geometry = _k17_geometry


def prepare() -> dict:
    """Register the preset from its provenance file and patch the geometry."""
    from SunspotsReconstruct import sr_paths
    sr_paths.setup()

    if not os.path.exists(PRESET_JSON):
        raise SystemExit(f"{PRESET_JSON} not found; run step1_build_windows.py first")
    with open(PRESET_JSON, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    preset = register_preset(meta["mean"], meta["std"])
    install_geometry()
    return preset


# ------------------------------------------------------------------- diagnostics
def solar_limits() -> dict:
    from SunspotsReconstruct import sr_config
    return dict(amp_identifiable=sr_config.AMP_IDENTIFIABLE,
                pinn_p90=sr_config.PINN_DOMAIN_P90,
                pinn_max=sr_config.PINN_DOMAIN_MAX,
                spot_thr=sr_config.SPOT_THR)


def occupancy_reference() -> dict | None:
    """Lanza Fig. 16 occupancy over Q4-Q6, for a sanity check on areas."""
    import csv
    path = os.path.join(DELIVERY, "output_results", "lanza2019",
                        "lanza2019_fig16_spot_occupancy_Q4-Q6.csv")
    if not os.path.exists(path):
        return None
    vals = []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                vals.append(float(row["spot_occupancy_fraction_fig16"]))
            except (KeyError, TypeError, ValueError):
                continue
    if not vals:
        return None
    return dict(n=len(vals), median=float(np.median(vals)),
                lo=float(np.min(vals)), hi=float(np.max(vals)), path=path)
