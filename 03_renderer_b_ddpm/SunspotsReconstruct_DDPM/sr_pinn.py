# -*- coding: utf-8 -*-
"""Stage 1: light curve -> sunspot parameters (PINN).

Thin wrapper around ``solar_dataset/pinn_lc/pipeline.SolarSpotInverter``.  The
upstream class is used as-is; what this adapter adds is

* a stable, JSON-serialisable result object;
* the token block (``T × 46``) the renderer needs, produced by the upstream
  ``to_sora_condition`` so the normalisation constants stay in one place;
* the numbers required to read the output honestly (Fisher 1σ, the ``μ`` of
  each source, whether the latitude was actually determined).

Nothing is post-processed: if the PINN cannot see a source, the corresponding
token slot stays zero and the report says so.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from . import sr_config

_inverter_cache: dict = {}


def _import_pipeline():
    from . import sr_paths
    sr_paths.setup()
    import pipeline  # solar_dataset/pinn_lc/pipeline.py
    return pipeline


class PinnInverter:
    """Reusable wrapper; construct once per (profile, epochs) and call ``run``."""

    def __init__(self, profile: str = sr_config.PINN_PROFILE,
                 n_max: int = sr_config.PINN_N_MAX,
                 refine_epochs: int = sr_config.PINN_REFINE_EPOCHS,
                 refine_lr: float = sr_config.PINN_REFINE_LR,
                 prior_weight: float = sr_config.PINN_PRIOR_WEIGHT,
                 device: str | None = None, ckpt: str | None = None,
                 mu_min: float = sr_config.PINN_MU_MIN,
                 snr_min: float = sr_config.PINN_SNR_MIN,
                 use_amortized: bool = True):
        self.profile = profile
        self.n_max = n_max
        self.refine_epochs = refine_epochs
        self.mu_min = mu_min
        self.snr_min = snr_min
        # Upstream `SolarSpotInverter` expects a torch device string or None
        # (None means "pick from config_lc.DEVICE").  Its default branch does the
        # availability check itself, so "auto" must be normalised to None.
        device = None if device in (None, "", "auto") else device

        key = (profile, n_max, refine_epochs, refine_lr, prior_weight,
               device, ckpt, use_amortized)
        inv = _inverter_cache.get(key)
        if inv is None:
            pipeline = _import_pipeline()
            inv = pipeline.SolarSpotInverter(
                profile=profile, n_max=n_max, use_amortized=use_amortized,
                refine_epochs=refine_epochs, refine_lr=refine_lr,
                prior_weight=prior_weight, device=device, ckpt=ckpt)
            _inverter_cache[key] = inv
        self._inv = inv

    # ------------------------------------------------------------- inspect
    @property
    def device(self) -> str:
        return str(self._inv.device)

    @property
    def checkpoint(self) -> str:
        a = getattr(self._inv, "amort", None)
        return os.path.basename(a.ckpt) if a is not None else ""

    # ----------------------------------------------------------------- run
    def run(self, window) -> dict:
        """Invert one window.  Returns a plain dict (JSON-safe)."""
        deficit = window.deficit
        B0, L0 = window.geometry()

        out = self._inv.predict(deficit, B0, L0, return_all=True, verbose=False)
        cond = self._inv.to_sora_condition(
            deficit, B0, L0, out=out, n_max=15,
            mu_min=self.mu_min, snr_min=self.snr_min)

        tokens = np.asarray(cond["tokens"], dtype=np.float32)
        sources = []
        for k, s in enumerate(out.get("sources", [])):
            sources.append(dict(
                index=k + 1,
                cmd_deg=_num(s.get("cmd", s.get("lon"))),
                lon_deg=_num(s.get("lon")),
                lat_deg=_num(s.get("lat")),
                area_frac=_num(s.get("area")),
                area_msh=_num(s.get("area_msh")),
                area_umbra_msh=_num(s.get("area_umbra")),
                area_penumbra_msh=_num(s.get("area_penumbra")),
                mu=_num(s.get("mu")),
                mu_best=_num(s.get("mu_best")),
                peak_snr=_num(s.get("peak_snr")),
                sigma_lon_deg=_num(s.get("sigma_lon")),
                sigma_lat_deg=_num(s.get("sigma_lat")),
                sigma_log_area=_num(s.get("sigma_logA")),
                lat_determined=bool(s.get("lat_determined", False)),
                visible=bool((s.get("mu") or 0.0) > self.mu_min),
            ))

        fit = out.get("dF_hat")
        return dict(
            stage="pinn",
            profile=self.profile,
            checkpoint=self.checkpoint,
            device=self.device,
            # ---- number of sources -------------------------------------
            n=int(out.get("n", 0)),
            n_count_hat=int(out.get("n_count_hat", 0)),
            n_confidence=_num(out.get("n_conf")),
            n_band=[int(v) for v in out.get("n_band", [])],
            n_ambiguous=bool(out.get("n_ambiguous", False)),
            n_identifiable=bool(out.get("n_identifiable", False)),
            n_candidates=[int(v) for v in out.get("n_candidates", [])],
            source_model=str(out.get("source_model", "")),
            activity_amp=_num(out.get("activity_amp")),
            # ---- fit quality -------------------------------------------
            flux_r2=_num(out.get("flux_r2")),
            chi2_per_dof=_num(out.get("chi2_per_dof")),
            sigma_obs=_num(out.get("sigma")),
            collapsed=bool(out.get("collapsed", False)),
            ident_cond=_num(out.get("ident_cond")),
            # ---- sources ------------------------------------------------
            sources=sources,
            # ---- tokens written for the renderer -----------------------
            n_written=int(cond.get("n_written", 0)),
            tokens_written_per_frame=(tokens[:, 3::3] > 0).sum(1).tolist(),
            # ---- arrays (not JSON; dropped by to_json) ------------------
            _tokens=tokens,
            _fit_deficit=(np.asarray(fit, float) if fit is not None else None),
            _predict_out=out,
        )


# ------------------------------------------------------------------ helpers
def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def tokens_to_groups(token_row: np.ndarray, p99: float | None = None) -> list[dict]:
    """Undo the token normalisation: one frame's 46 numbers -> physical groups."""
    from sora_bridge import format as F

    p99 = float(F.P99_A_SPOT_MSH) if p99 is None else float(p99)
    row = np.asarray(token_row, float).reshape(-1)
    groups = []
    for k in range(F.SPOT_N_MAX):
        o = 1 + 3 * k
        area_n = float(row[o + 2])
        if area_n <= 0:
            continue
        groups.append(dict(
            cmd_deg=float(row[o + 0]) * 90.0,
            lat_deg=float(row[o + 1]) * 90.0,
            area_msh=(min(area_n, 3.0) ** 2) * p99,
        ))
    groups.sort(key=lambda g: -g["area_msh"])
    return groups
