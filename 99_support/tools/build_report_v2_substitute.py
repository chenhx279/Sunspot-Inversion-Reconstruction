# -*- coding: utf-8 -*-
"""Build a ``dataset_report_v2``-shaped dataset from ``solar_dataset``.

Why this exists
---------------
``dataset_report_v2`` (2021-11 .. 2024-12) was produced by the
``sunspot-with-sora`` reproduction pipeline and was **not** migrated together
with the code.  Every renderer reads it in the same two-table layout::

    <root>/<split>/figure/360p/L16-S8/<stem>/*.png     frames in [-1, 1]
    <root>/<split>/brightness/L16-S8/<stem>.npz       npz['data'] = z-scores
                                                      (16 values per window)

``solar_dataset`` (which *was* migrated) holds the **same physical quantity**:
``Ic_noLimbDark`` absolute continuum with quiet Sun = 1.0.  On 2021-11-01 its
disc median is 0.999814 against report_v2's ``mean`` of 0.999714 -- a 1e-4
(0.3 sigma) gap, i.e. the same units, **not** the same pixels.

Measured fidelity after export (same window ``20211101_000000``, compared with
the real report_v2 cache after the 240 px transform):

    disc mean   ours +0.146   cache -0.200      (0.35 apart in [-1, 1])
    correlation 0.16

The gap comes from a different crop box, a different resample path
(3872->512 here vs 4096->480 upstream) and a slightly different off-disc
fraction.  **So this tree lets the pipelines run; it cannot reproduce the
published numbers.**  Use the DDPM cache for evaluation.

Faithful
--------
* per-pixel normalisation: the upstream ``norm_figure.py`` recipe
  ``clip((data - (m - 3*sigma)) / (6*sigma) * 255, 0, 255)`` with
  ``sigma = std / mean`` of the brightness series and ``m = 1``.
* ``npz['data']``: z-score of the disc-integrated brightness.
* 16-frame windows, ``<stem>.npz`` + one PNG per frame named with
  ``YYYYMMDD_HHMMSS`` (what ``SpotTokenTable.timestamps_from_filenames`` needs).

Not faithful -- read before quoting a number
--------------------------------------------
* **cadence**: the source is one frame per day; report_v2 is 12 h.  A 16-frame
  window therefore spans 15 days, not 7.5.  Metrics measured on this tree are
  *not* comparable with the published tables.
* **geometry**: 3872 px RSUN-square crop -> 512, vs 4096 -> 480 upstream; the
  disc/off-disc fractions differ by ~2.5 points, which is what moves the disc
  mean by 0.35.
* **spot tokens**: ``spot_params_tokens.csv`` covers only 2021-11 .. 2024-12,
  and ``SunObservationDataset`` drops sequences whose timestamps are missing
  from it.  The spot check is therefore on by default: only windows the DDPM
  cache builder can actually use are written.

``--norm``
----------
``self`` (default) recomputes ``mean``/``std`` from the brightness series being
built, which is what the upstream script did for its own dataset.  It keeps the
images from saturating, but the flux channel then sits on a different absolute
offset than the checkpoints saw.  ``report_v2`` reuses the checkpoint constants
(``mean=0.999714``, ``std=3.51e-4``) so the channel matches, at the cost of
clipping the images hard when the build covers a period whose quiet-sun level
drifts away from 1.0.

Usage
-----
    # 2021-11 .. 2022-12 comes straight from 04_lowres_images (512x512 .npy)
    python tools/build_report_v2_substitute.py --out <out> `
        --split training --date-from 20211101 --date-to 20221231

    # the 2023-2024 .npy are missing but the 4096 FITS are present
    python tools/build_report_v2_substitute.py --out <out> `
        --split validation --date-from 20240101 --date-to 20241231

Then point the pipelines at it::

    $env:SUNSPOT_DATA_ROOT = "<out>"
    python -m SunspotsReconstruct_DDPM --dataset report_v2 --split validation --window 0

The shipped DDPM cache is still the better option for *evaluation* (it is the
real report_v2); this builder exists so the project can run and retrain when
that cache is not enough.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
DS = os.path.join(PROJECT, "solar_dataset")
P4 = os.path.join(DS, "processed", "04_lowres_images")
P3 = os.path.join(DS, "processed", "03_preprocessed_fits")
SPOT_CSV = os.path.join(PROJECT, "SunspotsReconstruct_DDPM", "DDPM",
                        "spot_params", "spot_params_tokens.csv")

#: ``sr_config.PRESETS['report_v2']`` -- the constants the checkpoints were
#: trained against.  Changing them moves the input distribution.
MEAN = 0.9997140482228458
STD = 0.0003512685203201443
REFERENCE = 1.0
#: ``norm_figure.py``: sigma = std(brightness) / mean(brightness)
SIGMA = STD / MEAN

NUM_FRAMES = 16
TARGET = 512
TS_RE = re.compile(r"(\d{8}_\d{6})")
#: solar_dataset split names -> report_v2 split names
SPLIT_MAP = {"training": "train", "validation": "validate",
             "train": "train", "validate": "validate"}


def _log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------- frame index
def index_frames(src_split: str) -> dict[str, tuple[str, str]]:
    """``{YYYYMMDD_HHMMSS: (kind, path)}``; ``.npy`` wins over ``.fits``."""
    out: dict[str, tuple[str, str]] = {}
    for kind, folder, ext in (
            ("npy", os.path.join(P4, src_split), ".continuum.npy"),
            ("fits", os.path.join(P3, src_split), ".continuum.fits")):
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not name.endswith(ext) or "_mask" in name:
                continue
            m = TS_RE.search(name)
            if m:
                out.setdefault(m.group(1), (kind, os.path.join(folder, name)))
    return out


def _read_npy(path: str):
    a = np.load(path).astype(np.float32)
    mask_path = path.replace(".continuum.npy", ".continuum_mask.npy")
    if os.path.isfile(mask_path):
        # In this tree the mask marks the *invalid* (off-disc) pixels.
        bad = np.load(mask_path)
        disc = ~bad & np.isfinite(a)
    else:
        disc = np.isfinite(a) & (a > 0)
    return a, disc


def _read_fits(path: str, meta: dict | None = None):
    """4096 FITS -> 512, exactly like ``solar_dataset/02_downsample.py``.

    That script crops the disc using the FITS header's own WCS
    (``CRPIX1/CRPIX2/CDELT1/RSUN_OBS``) and then resizes with a NaN-aware
    ``INTER_AREA`` (normalised convolution), so the values stay in the same
    absolute-continuum units as the ``.npy`` files.  Re-implementing it with
    PIL instead shifts the values by ~1.7% and silently wrecks the z-scores.
    """
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdul:
        ext = hdul[1] if len(hdul) > 1 and hdul[1].data is not None else hdul[0]
        data = np.asarray(ext.data, np.float32)
        hdr = ext.header
    if data.ndim != 2:
        raise ValueError(f"{path}: no 2-D image HDU")

    cr, cd = float(hdr["CRPIX1"]), float(hdr["CRPIX2"])
    cdl, rs = float(hdr["CDELT1"]), float(hdr["RSUN_OBS"])
    cx, cy = int(round(cr - 1.0)), int(round(cd - 1.0))
    half = int(round(rs / cdl))
    x0, x1 = cx - half, cx + half
    y0, y1 = cy - half, cy + half
    ny, nx = data.shape
    canvas = np.full((2 * half, 2 * half), np.nan, np.float32)
    sx0, sx1 = max(x0, 0), min(x1, nx)
    sy0, sy1 = max(y0, 0), min(y1, ny)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy0 - y0 + (sy1 - sy0),
               sx0 - x0:sx0 - x0 + (sx1 - sx0)] = data[sy0:sy1, sx0:sx1]

    finite = np.isfinite(canvas).astype(np.float32)
    vals = np.where(finite > 0, canvas, 0.0).astype(np.float32)
    try:
        import cv2
        num = cv2.resize(vals, (TARGET, TARGET), interpolation=cv2.INTER_AREA)
        den = cv2.resize(finite, (TARGET, TARGET), interpolation=cv2.INTER_AREA)
    except ImportError:                       # same area weighting, slower
        s = canvas.shape[0]
        f = s // TARGET
        num = vals[:f * TARGET, :f * TARGET].reshape(
            TARGET, f, TARGET, f).mean(axis=(1, 3))
        den = finite[:f * TARGET, :f * TARGET].reshape(
            TARGET, f, TARGET, f).mean(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out = np.where(den >= 0.5, out, np.nan).astype(np.float32)
    return out, np.isfinite(out)


def _meta_ts(text: str) -> str | None:
    """``2023.01.01_00:00:00.000_TAI`` -> ``20230101_000000``."""
    m = re.search(r"(\d{4})[.\-](\d{2})[.\-](\d{2})[T_ ](\d{2}):?(\d{2}):?(\d{2})",
                  str(text))
    if not m:
        return None
    y, mo, d, hh, mm, ss = m.groups()
    return f"{y}{mo}{d}_{hh}{mm}{ss}"


def _fits_meta(src_split: str) -> dict[str, dict]:
    """Crop window per timestamp.

    The crop columns live in ``04_lowres_images/metadata.csv`` (which still has
    the 2023-2024 rows even though those ``.npy`` files were never written), not
    next to the FITS.
    """
    out: dict[str, dict] = {}
    for folder in (P4, P3):
        p = os.path.join(folder, "metadata.csv")
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                ts = _meta_ts(row.get("T_REC", ""))
                if ts and "crop_x0" in row:
                    out.setdefault(ts, row)
    return out


# ------------------------------------------------------------- normalisation
def _to_png(img: np.ndarray, disc: np.ndarray, sigma: float) -> np.ndarray:
    """Absolute continuum -> uint8 exactly like ``norm_figure.py``.

    ``sigma`` is ``std(brightness series) / mean(brightness series)``; the
    upstream script anchored ``m = 1``.
    """
    lo = REFERENCE - 3.0 * sigma
    scaled = (np.where(disc, img, 0.0) - lo) / (6.0 * sigma) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def disc_mean(img: np.ndarray, disc: np.ndarray) -> float:
    v = img[disc]
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


# ------------------------------------------------------------------- windows
def build_windows(ts_list: list[str], step_hours: float, num_frames: int,
                  stride: int) -> list[list[str]]:
    """Contiguous runs of exactly ``step_hours`` spacing, cut into windows."""
    import datetime as dt

    fmt = "%Y%m%d_%H%M%S"
    step = dt.timedelta(hours=float(step_hours))
    runs: list[list[str]] = []
    cur: list[str] = []
    for ts in ts_list:
        if not cur:
            cur = [ts]
            continue
        prev = dt.datetime.strptime(cur[-1], fmt)
        now = dt.datetime.strptime(ts, fmt)
        if now - prev == step:
            cur.append(ts)
        else:
            runs.append(cur)
            cur = [ts]
    if cur:
        runs.append(cur)

    windows: list[list[str]] = []
    for run in runs:
        for i in range(0, len(run) - num_frames + 1, stride):
            windows.append(run[i:i + num_frames])
    return windows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output root (SUNSPOT_DATA_ROOT)")
    ap.add_argument("--split", default="validation",
                    choices=("training", "validation", "train", "validate"))
    ap.add_argument("--date-from", default="", metavar="YYYYMMDD")
    ap.add_argument("--date-to", default="", metavar="YYYYMMDD")
    ap.add_argument("--step-hours", type=float, default=24.0,
                    help="source cadence; solar_dataset is daily (default 24)")
    ap.add_argument("--num-frames", type=int, default=NUM_FRAMES)
    ap.add_argument("--stride", type=int, default=8, help="window stride in frames")
    ap.add_argument("--limit", type=int, default=0, help="stop after N windows")
    ap.add_argument("--norm", default="self", choices=("self", "report_v2"),
                    help="'self' recomputes mean/std from the brightness series "
                         "being built (the upstream norm_figure.py recipe, avoids "
                         "saturating the images); 'report_v2' reuses the "
                         "checkpoint's constants")
    ap.add_argument("--scratch", default="",
                    help="where to keep the 512 px float frames between the two "
                         "passes (default <out>/_scratch)")
    ap.add_argument("--no-spot-check", action="store_true",
                    help="keep windows even if spot_params_tokens.csv misses a "
                         "timestamp (the DDPM cache builder will drop them)")
    a = ap.parse_args(argv)

    src_split = SPLIT_MAP[a.split]
    dst_split = "training" if src_split == "train" else "validation"
    frames = index_frames(src_split)
    if not frames:
        raise SystemExit(f"no frames under {P4}/{src_split} or {P3}/{src_split}")

    ts_all = sorted(frames)
    if a.date_from:
        ts_all = [t for t in ts_all if t[:8] >= str(a.date_from)]
    if a.date_to:
        ts_all = [t for t in ts_all if t[:8] <= str(a.date_to)]
    if not ts_all:
        raise SystemExit("no frames in the requested date range")

    n_npy = sum(1 for t in ts_all if frames[t][0] == "npy")
    _log(f"source {src_split}: {len(ts_all)} frames "
         f"({n_npy} .npy, {len(ts_all) - n_npy} .fits)  {ts_all[0]} .. {ts_all[-1]}")

    spot_ts = set()
    if not a.no_spot_check and os.path.isfile(SPOT_CSV):
        with open(SPOT_CSV, encoding="utf-8-sig", newline="") as fh:
            spot_ts = {r["timestamp"] for r in csv.DictReader(fh)}
        _log(f"spot tokens: {len(spot_ts)} timestamps in {os.path.basename(SPOT_CSV)}")

    windows = build_windows(ts_all, a.step_hours, a.num_frames, a.stride)
    if spot_ts:
        kept = [w for w in windows if all(t in spot_ts for t in w)]
        _log(f"windows: {len(windows)} contiguous -> {len(kept)} with complete "
             f"spot tokens")
        windows = kept
    if not windows:
        raise SystemExit("no usable window; widen the date range or pass "
                         "--no-spot-check")
    if a.limit:
        windows = windows[:a.limit]

    used = sorted({ts for w in windows for ts in w})
    _log(f"using {len(used)} unique frames for {len(windows)} windows")

    # ---- pass 1: decode once, keep 512 px float frames in a scratch folder
    scratch = a.scratch or os.path.join(a.out, "_scratch")
    os.makedirs(scratch, exist_ok=True)
    meta = _fits_meta(src_split)
    bright: dict[str, float] = {}
    for i, ts in enumerate(used):
        kind, path = frames[ts]
        img, disc = (_read_npy(path) if kind == "npy"
                     else _read_fits(path, meta.get(ts)))
        bright[ts] = disc_mean(img, disc)
        np.save(os.path.join(scratch, ts + ".npy"),
                np.where(disc, img, np.nan).astype(np.float32))
        if (i + 1) % 25 == 0 or i + 1 == len(used):
            _log(f"  decoded {i + 1}/{len(used)}")

    series = np.asarray([bright[t] for t in used], np.float64)
    series = series[np.isfinite(series)]
    if a.norm == "self":
        mean = float(series.mean())
        std = float(series.std()) or STD
    else:
        mean, std = MEAN, STD
    sigma = std / mean
    _log(f"normalisation: norm={a.norm}  mean={mean:.9f}  std={std:.3e}  "
         f"sigma={sigma:.3e}  (6 sigma = {6 * sigma:.3e})")

    bright_dir = os.path.join(a.out, dst_split, "brightness", "L16-S8")
    fig_dir = os.path.join(a.out, dst_split, "figure", "360p", "L16-S8")
    os.makedirs(bright_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    for k, win in enumerate(windows):
        stem = win[0]
        z = []
        seq_dir = os.path.join(fig_dir, stem)
        os.makedirs(seq_dir, exist_ok=True)
        for ts in win:
            img = np.load(os.path.join(scratch, ts + ".npy"))
            disc = np.isfinite(img)
            z.append((bright[ts] - mean) / std)
            png = os.path.join(
                seq_dir, f"hmi.Ic_noLimbDark_720s.{ts}_TAI.3.continuum.png")
            if not os.path.isfile(png):
                from PIL import Image
                Image.fromarray(_to_png(img, disc, sigma)).save(png)
        np.savez_compressed(
            os.path.join(bright_dir, stem + ".npz"),
            data=np.asarray(z, np.float32),
            timestamps=np.asarray(win, dtype="U15"),
            window_idx=np.int64(k), window_size=np.int64(len(win)),
            stride=np.int64(a.stride))
        if (k + 1) % 10 == 0 or k + 1 == len(windows):
            _log(f"  {k + 1}/{len(windows)} {stem}")

    with open(os.path.join(a.out, "substitute_meta.json"), "w",
              encoding="utf-8") as fh:
        json.dump(dict(
            built_from=DS, split=dst_split, source_split=src_split,
            n_windows=len(windows), num_frames=a.num_frames,
            step_hours=a.step_hours, stride=a.stride, norm=a.norm,
            normalisation=dict(mean=mean, std=std, sigma=sigma,
                               recipe="clip((data-(m-3s))/(6s)*255)"),
            warning="daily cadence, 512/4096->512 resample; metrics are NOT "
                    "comparable with the published report_v2 tables",
        ), fh, indent=2)
    _log(f"\nwrote {len(windows)} windows -> {a.out}\n"
         f"  brightness: {bright_dir}\n  figures   : {fig_dir}\n"
         f"  scratch   : {scratch}  (safe to delete)\n"
         f"now set SUNSPOT_DATA_ROOT={a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
