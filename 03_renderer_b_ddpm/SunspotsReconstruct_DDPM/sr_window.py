# -*- coding: utf-8 -*-
"""The light-curve window: the single input of the whole chain.

A window is ``T`` samples of the light curve plus the timestamps they belong to.
Two things are deliberately kept apart:

``z``
    The z-scored brightness exactly as the U-Net saw it during training.  This
    is what the renderer feeds into its flux channel, so it must not be
    re-derived from anything.

``deficit`` (computed on demand)
    ``dF_rel``, positive when the disk is darker.  This is what the PINN was
    calibrated on.  The conversion is a pure invertible affine map between the
    two, defined by the preset (see ``sr_config``).

Timestamps are needed because the PINN's forward model is a function of the
heliographic geometry ``B0``/``L0``, which depend on the observation time only.
They are resolved in this order:

1. a ``timestamps`` array stored in the npz;
2. the sibling ``figure/.../<stem>/`` directory, by parsing the PNG filenames;
3. synthesised from the window stem at ``--step-hours`` spacing.

Careful: the cadence is **per dataset**.  The ``report_v2`` windows are
``L16-S8`` = 16 frames 12 h apart (7.5 days), but ``sora_export``'s own npz
carry 24 h spacing (15 days).  Never assume one for the other -- read rule 1
first, which is why the stored array wins over everything else.
"""
from __future__ import annotations

import datetime as _dt
import glob
import json
import os

import numpy as np

from . import sr_config, sr_paths

TS_FMT = "%Y%m%d_%H%M%S"
#: The L16-S8 dataset samples every 12 h.  Verified against the PNG filenames:
#: ``20240711_120000 -> 20240712_000000 -> 20240712_120000 -> ...``.
DEFAULT_STEP_HOURS = 12.0


def _parse_ts(text: str) -> str:
    """Normalise anything timestamp-ish to ``YYYYMMDD_HHMMSS``."""
    s = str(text).strip()
    if len(s) == 15 and s[8] == "_":
        return s
    if len(s) == 8 and s.isdigit():
        return s + "_000000"
    import re
    m = re.search(r"(\d{4})[.\-]?(\d{2})[.\-]?(\d{2})[T_ ]?(\d{2}):?(\d{2}):?(\d{2})", s)
    if m:
        return "".join(m.groups())
    raise ValueError(f"cannot parse timestamp {text!r}")


def _synth_timestamps(start: str, n: int, step_hours: float) -> list[str]:
    t0 = _dt.datetime.strptime(_parse_ts(start), TS_FMT)
    step = _dt.timedelta(hours=float(step_hours))
    return [(t0 + i * step).strftime(TS_FMT) for i in range(n)]


def _find_figure_dir(npz_path: str, stem: str) -> str | None:
    """Locate ``<split>/figure/**/<stem>/`` next to ``<split>/brightness/**``."""
    folder = os.path.dirname(os.path.abspath(npz_path))
    # .../<split>/brightness/<tag>/<stem>.npz -> .../<split>
    parts = folder.replace("\\", "/").split("/")
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "brightness":
            split_dir = "/".join(parts[:i])
            hits = glob.glob(os.path.join(split_dir, "figure", "*", "*", stem))
            hits += glob.glob(os.path.join(split_dir, "figure", "*", stem))
            for h in hits:
                if os.path.isdir(h):
                    return h
            break
    return None


def _timestamps_from_dir(folder: str, n: int) -> list[str] | None:
    from opensora.datasets.spot_condition import parse_timestamp  # type: ignore

    files = sorted(f for f in os.listdir(folder)
                   if f.lower().endswith((".png", ".jpg", ".jpeg")))
    stamps = [parse_timestamp(f) for f in files]
    stamps = [s for s in stamps if s]
    if len(stamps) < n:
        return None
    return stamps[:n]


# ------------------------------------------------------- flat figure fallback
_FLAT_INDEX: dict[str, str] | None = None


def flat_frame_index(folder: str | None = None) -> dict[str, str]:
    """``{YYYYMMDD_HHMMSS: path}`` over :data:`sr_paths.FLAT_FIGURE_DIR`.

    The 2020 frames that ``sora_export`` pairs with are not organised into
    per-window folders -- they are one flat directory of 3636 files.  Building
    the index once and keeping it is what makes ``load_gt`` usable for those
    windows at all.
    """
    global _FLAT_INDEX
    folder = folder or sr_paths.FLAT_FIGURE_DIR
    if _FLAT_INDEX is not None and _FLAT_INDEX.get("__dir__") == folder:
        return {k: v for k, v in _FLAT_INDEX.items() if k != "__dir__"}
    if not os.path.isdir(folder):
        return {}
    import re
    pat = re.compile(r"(\d{8})[_\-.T ]?(\d{6})")
    idx: dict[str, str] = {}
    for name in os.listdir(folder):
        if not name.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        m = pat.search(name)
        if not m:
            continue
        key = f"{m.group(1)}_{m.group(2)}"
        # Two files for one timestamp would make the ground truth ambiguous.
        if key in idx:
            raise RuntimeError(f"two frames for {key} in {folder}: "
                               f"{idx[key]!r} and {name!r}")
        idx[key] = os.path.join(folder, name)
    idx["__dir__"] = folder
    _FLAT_INDEX = idx
    return {k: v for k, v in idx.items() if k != "__dir__"}


def find_frames(timestamps, folder: str | None = None) -> list[str] | None:
    """Resolve one PNG per timestamp from the flat folder; ``None`` if any is absent."""
    idx = flat_frame_index(folder)
    if not idx:
        return None
    out, missing = [], []
    for t in timestamps:
        key = _parse_ts(t)
        if key in idx:
            out.append(idx[key])
        else:
            missing.append(key)
    if missing:
        return None
    return out


class LightCurveWindow:
    """``T`` light-curve samples + their timestamps."""

    def __init__(self, z, timestamps, preset: str, name: str = "",
                 origin: str = "", meta: dict | None = None):
        self.z = np.asarray(z, dtype=np.float32).reshape(-1)
        self.timestamps = [_parse_ts(t) for t in timestamps]
        if len(self.timestamps) != self.z.size:
            raise ValueError(f"{len(self.timestamps)} timestamps for "
                             f"{self.z.size} samples")
        self.preset = preset
        self.name = name or self.timestamps[0]
        self.origin = origin
        self.meta = dict(meta or {})
        self._preset = sr_config.get_preset(preset)
        self._geom = None

    # ------------------------------------------------------------- derived
    @property
    def T(self) -> int:
        return int(self.z.size)

    @property
    def deficit(self) -> np.ndarray:
        """``dF_rel``, positive = darker.  See ``sr_config`` for the formula."""
        p = self._preset
        brightness = self.z.astype(float) * p["std"] + p["mean"]
        return p["reference"] - brightness

    @property
    def span_days(self) -> float:
        a = _dt.datetime.strptime(self.timestamps[0], TS_FMT)
        b = _dt.datetime.strptime(self.timestamps[-1], TS_FMT)
        return (b - a).total_seconds() / 86400.0

    @property
    def step_hours(self) -> float:
        if self.T < 2:
            return float("nan")
        a = _dt.datetime.strptime(self.timestamps[0], TS_FMT)
        b = _dt.datetime.strptime(self.timestamps[1], TS_FMT)
        return (b - a).total_seconds() / 3600.0

    def geometry(self) -> tuple[np.ndarray, np.ndarray]:
        """``(B0, L0)`` in degrees, computed with sunpy via ``spot_count.data``."""
        if self._geom is None:
            from sora_bridge import format as F
            import data as _spot_data            # spot_count/data.py

            trec = [F.ts_to_trec(t) for t in self.timestamps]
            self._geom = _spot_data.geom_from_trec(trec)
        return self._geom

    # ------------------------------------------------------------- export
    def to_dict(self) -> dict:
        d = dict(
            name=self.name,
            preset=self.preset,
            preset_kind=self._preset["kind"],
            origin=self.origin,
            n_frames=self.T,
            step_hours=self.step_hours,
            span_days=self.span_days,
            timestamps=list(self.timestamps),
            z=[float(v) for v in self.z],
            deficit=[float(v) for v in self.deficit],
            stats=dict(mean=self._preset["mean"], std=self._preset["std"],
                       reference=self._preset["reference"],
                       kind=self._preset["kind"]),
        )
        d.update(self.meta)
        return d

    def __repr__(self) -> str:
        return (f"LightCurveWindow({self.name}, T={self.T}, "
                f"preset={self.preset}, span={self.span_days:.2f}d)")


# ------------------------------------------------------------------ loaders
def from_npz(path: str, preset: str | None = None, step_hours: float = DEFAULT_STEP_HOURS,
             figure_dir: str | None = None) -> LightCurveWindow:
    z = np.load(path, allow_pickle=True)
    data = np.asarray(z["data"], dtype=np.float32).reshape(-1)
    stem = os.path.splitext(os.path.basename(path))[0]
    preset = preset or sr_config.preset_for_path(path)

    stamps = None
    if "timestamps" in z.files:
        stamps = [str(t) for t in np.asarray(z["timestamps"]).reshape(-1)]
    if stamps is None:
        folder = figure_dir or _find_figure_dir(path, stem)
        if folder:
            stamps = _timestamps_from_dir(folder, data.size)
    source = "figure filenames" if stamps is not None else None
    if stamps is None:
        stamps = _synth_timestamps(stem, data.size, step_hours)
        source = f"synthesised at {step_hours:g} h"

    meta = dict(timestamps_source=source)
    for key in ("window_idx", "window_size", "stride"):
        if key in z.files:
            meta[key] = int(np.asarray(z[key]).reshape(-1)[0])
    return LightCurveWindow(data, stamps, preset, name=stem,
                            origin=os.path.abspath(path), meta=meta)


def from_json(path: str, preset: str | None = None,
              step_hours: float = DEFAULT_STEP_HOURS) -> LightCurveWindow:
    with open(path, "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    preset = preset or spec.get("preset") or sr_config.preset_for_path(path)
    values = spec.get("z", spec.get("brightness", spec.get("values")))
    if values is None:
        raise SystemExit(f"{path}: expected a 'z'/'brightness'/'values' array")
    if "timestamps" in spec:
        stamps = [_parse_ts(t) for t in spec["timestamps"]]
    else:
        start = spec.get("start") or spec.get("name") or ""
        if not start:
            raise SystemExit(f"{path}: needs 'timestamps' or 'start'")
        stamps = _synth_timestamps(start, len(values), step_hours)
    meta = {k: v for k, v in spec.items()
            if k not in ("z", "brightness", "values", "timestamps")}
    return LightCurveWindow(values, stamps, preset,
                            name=spec.get("name") or stamps[0],
                            origin=os.path.abspath(path), meta=meta)


def from_csv(path: str, preset: str | None = None,
             step_hours: float = DEFAULT_STEP_HOURS) -> LightCurveWindow:
    """Either ``timestamp,value`` rows or a single column of values."""
    import csv

    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        rows = [r for r in csv.reader(fh) if r and any(c.strip() for c in r)]
    if not rows:
        raise SystemExit(f"{path}: empty")

    def _is_ts(v: str) -> bool:
        try:
            _parse_ts(v)
            return True
        except ValueError:
            return False

    header = rows[0]
    body = rows[1:] if not _looks_numeric(header[-1]) else rows
    stamps, vals = [], []
    for r in body:
        if len(r) >= 2 and _is_ts(r[0]):
            stamps.append(_parse_ts(r[0]))
            vals.append(float(r[1]))
        else:
            vals.append(float(r[0]))
    preset = preset or sr_config.preset_for_path(path)
    if not stamps:
        stem = os.path.splitext(os.path.basename(path))[0]
        stamps = _synth_timestamps(stem if stem[:8].isdigit() else "20000101_000000",
                                   len(vals), step_hours)
    return LightCurveWindow(vals, stamps, preset,
                            name=os.path.splitext(os.path.basename(path))[0],
                            origin=os.path.abspath(path))


def from_values(values, unit: str = "z", start: str = "20240711_120000",
                preset: str = sr_config.DEFAULT_PRESET,
                step_hours: float = DEFAULT_STEP_HOURS,
                name: str = "") -> LightCurveWindow:
    """Ad-hoc numbers.  ``unit`` is ``z``, ``brightness`` or ``deficit``."""
    v = np.asarray([float(x) for x in values], dtype=np.float64)
    p = sr_config.get_preset(preset)
    if unit == "z":
        z = v
    elif unit == "brightness":
        z = (v - p["mean"]) / p["std"]
    elif unit == "deficit":
        z = (p["reference"] - v - p["mean"]) / p["std"]
    else:
        raise ValueError(f"unknown unit {unit!r}")
    stamps = _synth_timestamps(start, z.size, step_hours)
    return LightCurveWindow(z, stamps, preset, name=name or stamps[0],
                            origin="command line")


def _looks_numeric(token: str) -> bool:
    try:
        float(token)
        return True
    except (TypeError, ValueError):
        return False


def load(path: str, preset: str | None = None) -> LightCurveWindow:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        return from_npz(path, preset)
    if ext == ".json":
        return from_json(path, preset)
    if ext in (".csv", ".txt"):
        return from_csv(path, preset)
    raise SystemExit(f"unsupported window file: {path}")


def list_windows(data_root: str, split: str, preset: str | None = None) -> list[str]:
    """Window stems in a split; the DDPM cache stands in when the tree is absent."""
    folder = os.path.join(data_root, split, "brightness", "L16-S8")
    if os.path.isdir(folder):
        return [os.path.splitext(f)[0] for f in sorted(os.listdir(folder))
                if f.endswith(".npz")]
    from . import sr_cache
    return sr_cache.names(split) if sr_cache.supports(preset) else []


def window_exists(data_root: str, split: str, stem: str,
                  preset: str | None = None) -> bool:
    folder = os.path.join(data_root, split, "brightness", "L16-S8")
    if os.path.isfile(os.path.join(folder, stem + ".npz")):
        return True
    from . import sr_cache
    return (sr_cache.supports(preset) and sr_cache.has(split)
            and stem in sr_cache.names(split))


def resolve_stem(data_root: str, split: str, window: str,
                 preset: str | None = None) -> str:
    """Resolve ``--window`` (index or stem) inside a split to a bare stem."""
    names = list_windows(data_root, split, preset)
    if not names:
        raise SystemExit(
            f"no windows in {data_root}/{split}: the raw dataset is absent and "
            f"the DDPM cache has no {split!r} split")
    w = str(window)
    if w.endswith(".npz"):
        w = w[:-4]
    if w.lstrip("-").isdigit():
        k = int(w)
        if not -len(names) <= k < len(names):
            raise SystemExit(f"--window {k} out of range 0..{len(names) - 1}")
        return names[k]
    if w in names:
        return w
    near = [n for n in names if w[:8] in n][:4]
    raise SystemExit(f"no window {window!r}; similar: {near or names[:3]}")


def find_window(data_root: str, split: str, window: str) -> str:
    """Path of a window npz (kept for callers that need the file itself)."""
    stem = resolve_stem(data_root, split, window)
    path = os.path.join(data_root, split, "brightness", "L16-S8", stem + ".npz")
    if not os.path.isfile(path):
        raise SystemExit(f"{stem} lives only in the DDPM cache, but the caller "
                         f"asked for its npz path: {path}")
    return path


def from_dataset(data_root: str, split: str, stem: str, preset: str | None = None,
                 step_hours: float = DEFAULT_STEP_HOURS) -> LightCurveWindow:
    """Load one window from the raw tree, or from the cache when it is gone."""
    if stem.endswith(".npz"):
        stem = stem[:-4]
    path = os.path.join(data_root, split, "brightness", "L16-S8", stem + ".npz")
    if os.path.isfile(path):
        return from_npz(path, preset=preset, step_hours=step_hours)

    effective = preset or sr_config.DEFAULT_PRESET
    from . import sr_cache
    if (sr_cache.supports(effective) and sr_cache.has(split)
            and stem in sr_cache.names(split)):
        z = sr_cache.z(split, stem)
        stamps = _synth_timestamps(stem, z.size, step_hours)
        return LightCurveWindow(
            z, stamps, effective, name=stem,
            origin=f"cache:{split}",
            meta=dict(timestamps_source=f"synth from cache stem at {step_hours:g} h",
                      cache_split=split))
    raise SystemExit(
        f"window {stem!r} not found in {path} or in the DDPM cache ({split})")
