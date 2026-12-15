# -*- coding: utf-8 -*-
"""Step 1: turn the Lanza (2019) ARC2 light curve into 10 invertible windows.

The chain takes ``16`` samples ``12 h`` apart (7.5 d) and nothing else, so the
whole job is to produce ten such windows that are (a) free of the planet,
(b) on a stable baseline, and (c) actually modulated -- a window that sits in a
flat stretch teaches the PINN nothing and would be a wasted row in the figure.

Pipeline, in order, with the reason each step is needed
-------------------------------------------------------
1. **Drop the planet -- only if it is actually there.**  Kepler-17b is 1.6 %
   deep and 2.2 h long, i.e. *larger* than the largest solar signal the PINN was
   calibrated on (1.15e-3), so it would dominate every fit.  But ``SRC_CSV`` is
   the Lanza (2019) ARC2 product and it is **already transit-cleaned**: the box
   is simply absent.  Applying the ephemeris blind therefore deletes 11.7 % of
   the good points and buys nothing, so ``measure_transit`` tests for the dip
   first (a real one scores ~50 sigma, an absent one ~1.5) and the mask is
   applied only when the measurement says it exists.  A running-median outlier
   cut still runs either way, to catch cosmic rays.
2. **Flatten the baseline.**  ARC2 is already corrected for instrumental drift,
   but a per-quarter **cubic** is removed so no slow trend can masquerade as a
   long-lived active region.  A cubic across ~90 d carries almost no power at
   ``P_rot = 12.01 d``, so the rotational modulation survives; a 60 d running
   median would have been the other option but it is unstable at quarter edges.
3. **Renormalise to an unspotted level of 1.0.**  ``deficit = 1 - flux`` must be
   *zero* on the quiet star, otherwise every window is offset by the mean spot
   covering fraction and the PINN reports a permanent offset source.  The quiet
   level is taken as the 97th percentile of the smoothed curve, which is the
   standard "brightest phase is unspotted" assumption for a spotted rotator.
4. **Bin onto the 12 h grid.**  A bin is accepted only if it holds at least 8 of
   the ~24 points that a 29.4 min cadence guarantees, so a data gap (Q4->Q5) can
   never be interpolated across.
5. **Slice 16-bin windows**, 50 % overlap, keep only fully-valid ones.
6. **Select 10** by amplitude, then spread them in time so the figure shows
   different rotational phases rather than ten views of the same starspot.
7. **Put the amplitude inside the PINN's calibrated domain -- just barely.**
   Kepler-17's modulation is 20x past ``PINN_DOMAIN_MAX``; inverting a 2.4e-2
   deficit returns a saturated source set and a fit that can collapse to
   ``R^2 = -0.37``.  Scaling the deficit by ``k`` and rebuilding the preset with
   ``mean' = 1 - k(1-mean)``, ``std' = k*std`` leaves ``z`` **identically**
   unchanged, so the U-Net's light-curve channel is untouched while the PINN sees
   a magnitude it was calibrated on.  ``k`` is chosen as the *smallest* rescale
   that fits (``--amp-target pinn-max``, headroom 0.75), which keeps the
   extrapolation in the recovered areas as small as possible -- shrinking
   further to ``AMP_IDENTIFIABLE`` pushes a 7 %-coverage star to the quiet end of
   the solar distribution, collapses ``N`` to 1 and blanks 4 of 10 discs.
   ``step2`` divides the areas by ``k`` and rewrites the spot tokens at physical
   scale, so the figures stay in real units.

Every intermediate number is written to ``work/step1_report.json`` and printed,
so the selection can be argued with rather than taken on trust.

Outputs
-------
``work/dataset_kepler17/kepler17_preset.json``   mean/std the preset reads back
``work/dataset_kepler17/bjd_index.json``         exact BJD grid per window
``work/dataset_kepler17/cleaned_curve.json``     the detrended curve (for fig1)
``work/dataset_kepler17/training/brightness/L16-S8/<stem>.npz``
``data_package/kepler17_windows/<stem>.npz``     same files, next to the delivery
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

import k17_common as K

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

#: Minimum accepted points in a 12 h bin.  The ARC2 median spacing is 29.4 min,
#: so a complete bin holds ~24; 8 leaves room for the quality mask without ever
#: accepting a bin that is mostly interpolated.
MIN_POINTS_PER_BIN = 8
#: A window is only kept if its peak-to-peak is at least this.  Kepler-17's
#: rotational modulation is ~1.5e-2, so 2e-3 is a fifth of that: it rejects
#: genuinely flat stretches while never rejecting a real spot crossing.
MIN_WINDOW_AMP = 2.0e-3
#: Candidate spacing in bins.  4 = 2 d, which is finer than the 8 d separation
#: the selection wants, so the picker has room to choose non-overlapping starts
#: instead of being forced onto whichever 4 d grid a coarser stride produced.
STRIDE_BINS = 4
#: How many windows to deliver.  Matches the shipped
#: ``data_package/figures20_kepler17`` set so ``run_k17.py`` reproduces it.
TARGET_N = 20
#: ``measure_transit`` threshold.  A genuine 16 400 ppm transit scores ~50, an
#: absent one ~1.5; 5 is far from both, so the decision cannot flip on noise.
TRANSIT_SNR = 5.0


# ------------------------------------------------------------------- load
def load_arc2(path: str) -> dict:
    if not os.path.exists(path):
        raise SystemExit(f"light curve not found: {path}")
    t, f, e, q = [], [], [], []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                bjd = float(row["time_bjd_tdb"])
                flux = float(row["relative_flux"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (np.isfinite(bjd) and np.isfinite(flux)) or flux <= 0:
                continue
            t.append(bjd)
            f.append(flux)
            try:
                e.append(float(row["relative_flux_err"]))
            except (KeyError, TypeError, ValueError):
                e.append(np.nan)
            try:
                q.append(int(row["quarter"]))
            except (KeyError, TypeError, ValueError):
                q.append(-1)
    if len(t) < 1000:
        raise SystemExit(f"{path}: only {len(t)} usable rows")
    t = np.asarray(t, float)
    order = np.argsort(t)
    return dict(bjd=t[order], flux=np.asarray(f, float)[order],
                err=np.asarray(e, float)[order], quarter=np.asarray(q, int)[order])


# ------------------------------------------------------------- mask the planet
def transit_mask(bjd: np.ndarray) -> np.ndarray:
    """``True`` where the point is inside a masked transit/eclipse window."""
    dt = ((bjd - K.PLANET_T0_BJD + 0.5 * K.PLANET_P_DAYS) % K.PLANET_P_DAYS) \
        - 0.5 * K.PLANET_P_DAYS
    return np.abs(dt) < K.TRANSIT_HALF_DAYS


def measure_transit(bjd, flux, span: float = 0.12, step_days: float = 0.0005,
                    core: float = 0.03, wing=(0.05, 0.15)) -> dict:
    """Does this curve actually contain Kepler-17b?

    ``SRC_CSV`` is the Lanza (2019) ARC2 product, which is **already
    transit-cleaned**; the 16 400 ppm box that ``(Rp/Rs)^2`` predicts is not in
    it.  Masking by the ephemeris anyway deletes 11.7 % of the good points and
    buys nothing -- so measure instead of assuming.

    The test scans the phase offset and keeps the deepest box the data will
    support, then divides by the scatter *of that scan*, which is exactly the
    depth a chance alignment can manufacture.  A real 1.6 % transit lands at
    ~50 sigma; nothing at all lands at ~1.5.
    """
    dt0 = ((bjd - K.PLANET_T0_BJD + 0.5 * K.PLANET_P_DAYS) % K.PLANET_P_DAYS) \
        - 0.5 * K.PLANET_P_DAYS
    depths = []
    for off in np.arange(-span, span + 1e-12, step_days):
        dt = dt0 - off
        a = np.abs(dt) < core
        b = (np.abs(dt) > wing[0]) & (np.abs(dt) < wing[1])
        if a.sum() < 20 or b.sum() < 200:
            continue
        depths.append(float(np.mean(flux[b]) - np.mean(flux[a])))
    d = np.asarray(depths)
    if d.size < 10:
        return dict(depth=float("nan"), sigma=float("nan"), snr=0.0,
                    present=False, n_offsets=int(d.size))
    best = float(d.max())
    sigma = float(np.std(d))
    snr = best / sigma if sigma > 0 else 0.0
    a = np.abs(dt0) < core
    b = (np.abs(dt0) > wing[0]) & (np.abs(dt0) < wing[1])
    nominal = (float(np.mean(flux[b]) - np.mean(flux[a]))
               if a.sum() >= 20 and b.sum() >= 200 else float("nan"))
    return dict(depth=best, sigma=sigma, snr=snr,
                nominal_depth=nominal,
                present=bool(snr >= TRANSIT_SNR),
                n_offsets=int(d.size))


def outlier_mask(bjd: np.ndarray, flux: np.ndarray, half_days: float = 0.75,
                 n_sigma: float = 4.0) -> np.ndarray:
    """Running-median outlier cut, robust to the transit itself.

    A +-0.75 d window holds ~73 points, so removing the 4-5 in transit cannot
    move the median by more than a fraction of a sigma; that is what makes this
    safe to apply *before* knowing whether the ephemeris is right.
    """
    order = np.argsort(bjd)
    b, f = bjd[order], flux[order]
    med = np.empty_like(f)
    mad = np.empty_like(f)
    lo = np.searchsorted(b, b - half_days, side="left")
    hi = np.searchsorted(b, b + half_days, side="right")
    for i in range(b.size):
        seg = f[lo[i]:hi[i]]
        med[i] = np.median(seg)
        mad[i] = 1.4826 * np.median(np.abs(seg - med[i])) + 1e-12
    bad = np.empty(b.size, bool)
    bad[order] = (f - med) < -n_sigma * mad
    return bad


# ------------------------------------------------------------------ detrend
def detrend_per_quarter(bjd, flux, quarter, good, n_iter: int = 3) -> np.ndarray:
    """Remove a per-quarter cubic; return ``flux / trend``.

    ``n_iter`` sigma-clipping passes so a surviving spot signal cannot drag the
    polynomial.  Fitted in a locally-scaled time variable: ``bjd ~ 2.45e6`` has
    no numerical room in a cubic otherwise.
    """
    out = np.array(flux, float, copy=True)
    for q in np.unique(quarter[good]):
        sel = good & (quarter == q)
        if sel.sum() < 50:
            continue
        x = bjd[sel]
        y = flux[sel]
        x0 = x.min()
        xs = (x - x0) / max(1.0, (x.max() - x0))
        keep = np.ones(y.size, bool)
        for _ in range(n_iter):
            if keep.sum() < 10:
                break
            coef = np.polyfit(xs[keep], y[keep], 3)
            resid = y - np.polyval(coef, xs)
            s = 1.4826 * np.median(np.abs(resid[keep] - np.median(resid[keep])))
            new = np.abs(resid) <= max(3.0 * s, 1e-6)
            if new.sum() < 10:      # never let clipping starve the fit
                break
            keep = new
        if keep.sum() < 10:
            keep = np.ones(y.size, bool)
        trend = np.polyval(np.polyfit(xs[keep], y[keep], 3), xs)
        # A trend that crosses zero is a normalisation accident, not a baseline.
        trend = np.where(np.abs(trend) < 1e-6, np.nan, trend)
        out[sel] = y / trend
    return out


# --------------------------------------------------------------------- binnning
def bin_to_grid(bjd, flux, good, step_days: float = K.STEP_HOURS / 24.0):
    """Bin onto the 12 h grid.  Returns ``(grid_bjd, values, counts)``."""
    half = 0.5 * step_days * 0.85     # 0.85 leaves a seam so bins cannot overlap
    t0 = np.ceil(bjd[good].min())
    t1 = np.floor(bjd[good].max())
    grid = np.arange(t0, t1 + 1e-9, step_days)
    vals = np.full(grid.size, np.nan)
    counts = np.zeros(grid.size, int)
    order = np.argsort(bjd)
    b = bjd[order]
    lo = np.searchsorted(b, grid - half, side="left")
    hi = np.searchsorted(b, grid + half, side="right")
    for i in range(grid.size):
        idx = order[lo[i]:hi[i]]
        idx = idx[good[idx]]
        counts[i] = idx.size
        if idx.size:
            vals[i] = float(np.mean(flux[idx]))
    return grid, vals, counts


def build_windows(grid, vals, counts):
    """All fully-valid 16-bin windows; ``[(start_index, amp)]``."""
    ok = (counts >= MIN_POINTS_PER_BIN) & np.isfinite(vals)
    out = []
    for s in range(0, grid.size - K.N_FRAMES + 1, STRIDE_BINS):
        seg = ok[s:s + K.N_FRAMES]
        if not seg.all():
            continue
        v = vals[s:s + K.N_FRAMES]
        amp = float(np.percentile(v, 99) - np.percentile(v, 1))
        out.append((s, amp))
    return out


def choose(cands, n: int, min_sep_bins: int = 12):
    """Pick ``n`` modulated windows that do not restate each other.

    Two filters, in order, because each rules out a different failure:

    ``amplitude``
        A flat stretch teaches the PINN nothing; it would be a wasted row.
    ``separation``
        Candidates are generated at a 2 d stride, so neighbouring windows can
        share up to 14 of 16 frames.  Picking three of them puts the *same* spot
        group on three rows and makes the figure look far more consistent than the
        input is.

    ``min_sep_bins = 12`` (6 d) is not arbitrary: Q4-Q6 contains a 31.5 d and a
    12 d Kepler data gap (Q5 safe mode), so fully non-overlapping starts (8 d)
    leave too few rows to fill the figure.  6 d is the largest separation that
    still does; it shares 4 of 16 frames between neighbours instead of 10 at the
    old 4 d stride.

    If the separation filter cannot yield ``n`` windows it is halved, and the
    separation actually used is reported by the caller.
    """
    qualified = [c for c in cands if c[1] >= MIN_WINDOW_AMP]
    if not qualified:
        raise SystemExit(
            f"no window reaches amp >= {MIN_WINDOW_AMP:g} of {len(cands)} "
            f"valid; lower --min-amp")
    qualified.sort(key=lambda c: -c[1])

    def sweep(sep):
        """Left-to-right time sweep: every kept start is >= ``sep`` from the last.

        The order matters for how many windows survive.  A sweep in *amplitude*
        order wastes picks on whichever cluster is most active and then starves the
        rest of the timeline, so the sweep runs in time order -- the same order the
        capacity diagnostic uses -- and amplitude is applied afterwards.
        """
        kept = []
        for start, amp in sorted(qualified, key=lambda c: c[0]):
            if not kept or start - kept[-1][0] >= sep:
                kept.append((start, amp))
        return kept

    picked, sep = [], int(min_sep_bins)
    while len(picked) < n and sep >= 1:
        kept = sweep(sep)
        if len(kept) >= n:
            best = sorted(kept, key=lambda c: -c[1])[:n]
            picked = best
            break
        sep //= 2
    if len(picked) < n:               # accept overlap rather than lose rows
        picked = sweep(1)
    return sorted(picked[:n], key=lambda c: c[0])


# ------------------------------------------------------------------------ main
def main(argv=None) -> int:
    global MIN_WINDOW_AMP

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=K.SRC_CSV)
    ap.add_argument("--n", type=int, default=TARGET_N)
    ap.add_argument("--min-amp", type=float, default=MIN_WINDOW_AMP)
    ap.add_argument("--transit-mask", choices=("auto", "always", "never"),
                    default="auto",
                    help="auto = mask only if the ephemeris is measured to be "
                         "present in this curve")
    ap.add_argument("--amp-scale", default="auto",
                    help="'auto' to put the windows inside the PINN calibration "
                         "domain, 1.0 to keep the raw amplitude, or a fixed k")
    ap.add_argument("--amp-target", choices=("pinn-max", "identifiable"),
                    default="pinn-max",
                    help="which ceiling the auto scale aims below.  'pinn-max' "
                         "is the smallest rescale that stays inside the data the "
                         "PINN was calibrated on; 'identifiable' is stricter but "
                         "puts a 7%%-coverage star at the quiet end of the solar "
                         "distribution and starves its source count")
    ap.add_argument("--amp-headroom", type=float, default=0.75,
                    help="fraction of the chosen ceiling the largest window may reach")
    args = ap.parse_args(argv)
    MIN_WINDOW_AMP = args.min_amp

    K.ensure_dirs()
    limits = K.solar_limits()
    raw = load_arc2(args.src)
    bjd, flux, quarter = raw["bjd"], raw["flux"], raw["quarter"]
    print(f"raw            {bjd.size} points  "
          f"BJD {bjd.min():.3f}..{bjd.max():.3f}  "
          f"quarters {sorted(set(quarter.tolist()))}")

    det = measure_transit(bjd, flux)
    if args.transit_mask == "always":
        use_transit = True
    elif args.transit_mask == "never":
        use_transit = False
    else:
        use_transit = det["present"]
    print(f"transit test   deepest box {det['depth']:+.3e} over +-2.9 h, "
          f"scan scatter {det['sigma']:.1e} -> {det['snr']:.1f} sigma "
          f"({'present' if det['present'] else 'absent'}); "
          f"depth at the nominal ephemeris {det['nominal_depth']:+.1e}")
    print(f"transit mask   {'applied' if use_transit else 'skipped'} "
          f"(--transit-mask {args.transit_mask})")

    tr = transit_mask(bjd) if use_transit else np.zeros(bjd.size, bool)
    out = outlier_mask(bjd, flux)
    good = ~tr & ~out
    print(f"               {tr.sum()} points ({100 * tr.mean():.1f} %)   "
          f"outlier cut {out.sum()}")
    if good.sum() < 0.8 * bjd.size:
        raise SystemExit(f"quality mask removed {100 * (~good).mean():.0f} % of the "
                         f"curve; something is wrong with the ephemeris")

    flat = detrend_per_quarter(bjd, flux, quarter, good)
    print(f"detrended      per-quarter cubic, 3 sigma-clipping passes")

    # unspotted level from the smoothed curve's 97th percentile
    grid, vals, counts = bin_to_grid(bjd, flat, good)
    smooth = vals.copy()
    bad = ~np.isfinite(smooth)
    if bad.any():
        smooth[bad] = np.interp(grid[bad], grid[~bad], vals[~bad])
    nk = 5
    kern = np.ones(nk) / nk
    smooth = np.convolve(smooth, kern, mode="same")
    quiet = float(np.percentile(smooth, 97))
    if not (0.9 < quiet < 1.1):
        raise SystemExit(f"unspotted level {quiet:.4f} is implausible; detrending "
                         f"or normalisation is broken")
    norm = flat / quiet
    print(f"normalised     unspotted level {quiet:.6f} -> 1.0")

    vals_n, counts_n = vals / quiet, counts
    print(f"grid           {grid.size} bins of {K.STEP_HOURS:g} h, "
          f"{int((counts_n >= MIN_POINTS_PER_BIN).sum())} valid")

    # The preset statistics are measured on the *whole* cleaned curve so that
    # every window maps onto the same z-scale -- exactly how the solar preset
    # works (one mean/std for the whole dataset, not one per window).
    valid = counts_n >= MIN_POINTS_PER_BIN
    used = vals_n[valid]
    used = used[np.isfinite(used)]
    if used.size < 20:
        raise SystemExit(f"only {used.size} usable bins; the grid is broken")
    mean = float(np.mean(used))
    std = float(np.std(used))
    if not std > 0:
        raise SystemExit("cleaned curve has zero scatter; nothing to fit")

    cands = build_windows(grid, vals_n, counts_n)
    print(f"candidates     {len(cands)} fully-sampled windows, "
          f"{sum(1 for c in cands if c[1] >= MIN_WINDOW_AMP)} above "
          f"amp {MIN_WINDOW_AMP:g}")
    if not cands:
        raise SystemExit("no complete window; check MIN_POINTS_PER_BIN")

    picked = choose(cands, args.n)

    # ---------------------------------------------------- amplitude headroom
    # The PINN was calibrated on solar dF_rel (p90 5.4e-5, max 1.15e-3).  These
    # windows reach 2.4e-2, i.e. 20x past the ceiling, and at that point the
    # optimiser reports a saturated source set rather than a measurement.
    #
    # Scaling the deficit by k and then rebuilding the preset with
    # mean' = 1 - k(1 - mean), std' = k*std leaves z *identically* unchanged:
    #     z = (v - mean)/std = (v' - mean')/std'
    # so the U-Net sees the same input while the PINN sees a deficit it was
    # calibrated on.  Recovered areas then divide by k to come back to physical
    # units (the deficit->area map is linear in this regime).
    max_amp = max(a for _, a in picked)
    if str(args.amp_scale).lower() == "auto":
        ceiling = (limits["pinn_max"] if args.amp_target == "pinn-max"
                   else min(limits["pinn_max"], limits["amp_identifiable"]))
        k = (float(np.clip(args.amp_headroom * ceiling / max_amp, 1e-6, 1.0))
             if max_amp > 0 else 1.0)
    else:
        ceiling = float("nan")
        k = float(args.amp_scale)
        if not 0 < k <= 1.0:
            raise SystemExit(f"--amp-scale {k} outside (0, 1]")
    mean_s = 1.0 - k * (1.0 - mean)
    std_s = k * std
    print(f"amp scale      k = {k:.4g}  (max window {max_amp:.2e} -> "
          f"{max_amp * k:.2e}; target {args.amp_target} "
          f"{ceiling:.2e} x headroom {args.amp_headroom:g})")
    K.register_preset(mean_s, std_s)
    print(f"preset         kepler17  mean {mean_s:.6f}  std {std_s:.6f}  "
          f"-> {os.path.basename(K.PRESET_JSON)}")

    # Report the separation actually achieved, so the reader can see whether the
    # ten rows are independent views or partly the same frames twice.
    starts = sorted(s for s, _ in picked)
    gaps = [(b - a) for a, b in zip(starts, starts[1:])]
    min_gap_bins = min(gaps) if gaps else 0
    shared = max(0, K.N_FRAMES - min_gap_bins)
    print(f"separation     closest starts {min_gap_bins * K.STEP_HOURS / 24:.1f} d "
          f"apart -> {shared} of {K.N_FRAMES} frames shared between neighbours")

    limits = K.solar_limits()
    good_bjd, good_q = bjd[good], quarter[good]
    entries, bjd_index, rows = {}, {}, []
    for s, amp in picked:
        g = grid[s:s + K.N_FRAMES]
        v = vals_n[s:s + K.N_FRAMES]
        deficit = 1.0 - v
        stamps = [K.bjd_to_stamp(x) for x in g]
        stem = stamps[0]
        if stem in entries:
            raise SystemExit(f"duplicate window stem {stem}")
        z = (v - mean) / std
        # ``z`` is the U-Net's input and is untouched by the amplitude scale;
        # ``flux``/``deficit`` stay in *physical* units so the figures and the
        # CSV never show a rescaled star.  The preset is what maps ``z`` onto
        # the scaled deficit the PINN inverts.
        np.savez(os.path.join(K.BRIGHT_DIR, stem + ".npz"),
                 data=z.astype(np.float32),
                 timestamps=np.asarray(stamps, dtype="U20"),
                 bjd=g.astype(np.float64),
                 flux=v.astype(np.float32),
                 deficit=deficit.astype(np.float32),
                 amp_scale=np.float64(k))
        np.savez(os.path.join(K.WIN_DIR, stem + ".npz"),
                 data=z.astype(np.float32),
                 timestamps=np.asarray(stamps, dtype="U20"),
                 bjd=g.astype(np.float64),
                 flux=v.astype(np.float32),
                 deficit=deficit.astype(np.float32),
                 amp_scale=np.float64(k))
        entries[stem] = g.tolist()
        bjd_index[stem] = g.tolist()
        nearest = int(np.argmin(np.abs(good_bjd - g[0])))
        rows.append(dict(
            window=stem, start_bjd=float(g[0]), end_bjd=float(g[-1]),
            phase_start=float(K.phase(g[0])), phase_end=float(K.phase(g[-1])),
            amp=amp, amp_scaled=float(amp * k),
            deficit_min=float(deficit.min()),
            deficit_max=float(deficit.max()),
            z_min=float(z.min()), z_max=float(z.max()),
            points_per_bin=[int(c) for c in counts_n[s:s + K.N_FRAMES]],
            quarter=int(good_q[nearest]),
            amp_over_identifiable=amp / limits["amp_identifiable"],
            amp_over_pinn_max=amp / limits["pinn_max"],
            amp_scaled_over_pinn_max=float(amp * k / limits["pinn_max"]),
        ))

    print("\nselected windows")
    print(f"{'#':>2} {'window':<16}{'amp':>10}{'def min':>10}{'def max':>10}"
          f"{'amp/lim':>9}")
    for i, r in enumerate(rows):
        print(f"{i:>2} {r['window']:<16}{r['amp']:>10.2e}"
              f"{r['deficit_min']:>10.2e}{r['deficit_max']:>10.2e}"
              f"{r['amp_over_identifiable']:>9.1f}x")

    occ = K.occupancy_reference()
    meta = dict(star=K.STAR, kic=K.KIC, source=args.src,
                n_raw=int(bjd.size), n_transit_masked=int(tr.sum()),
                n_outlier_masked=int(out.sum()),
                transit=det, transit_mode=args.transit_mask,
                transit_mask_applied=bool(use_transit),
                amp_scale=float(k), amp_scale_mode=str(args.amp_scale),
                amp_target=str(args.amp_target), amp_ceiling=float(ceiling),
                amp_headroom=float(args.amp_headroom),
                amp_max_physical=float(max_amp),
                amp_max_scaled=float(max_amp * k),
                bjd_min=float(bjd.min()), bjd_max=float(bjd.max()),
                quiet_level=quiet, mean=float(mean), std=float(std),
                preset_mean=float(mean_s), preset_std=float(std_s),
                period_rot_days=K.P_ROT_DAYS, l0_zero_bjd=K.L0_ZERO_BJD,
                n_frames=K.N_FRAMES, step_hours=K.STEP_HOURS,
                span_days=K.SPAN_DAYS, span_over_period=K.SPAN_DAYS / K.P_ROT_DAYS,
                phase_coverage=K.SPAN_DAYS / K.P_ROT_DAYS,
                solar_limits=limits, lanza_occupancy=occ,
                windows=rows)
    K.save_bjd_index(bjd_index, meta)
    with open(os.path.join(K.DS_ROOT, "step1_report.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)

    # cleaned curve for fig1's context panel, kept small (float32, rounded)
    with open(K.CURVE_JSON, "w", encoding="utf-8") as fh:
        json.dump(dict(bjd=(bjd[good] - K.L0_ZERO_BJD).round(4).tolist(),
                       flux=(norm[good]).round(6).tolist(),
                       quarter=quarter[good].tolist(),
                       windows=rows, meta=dict(
                           star=K.STAR, period=K.P_ROT_DAYS,
                           zero=K.L0_ZERO_BJD)), fh)

    print(f"\n-> {K.BRIGHT_DIR}")
    print(f"-> {K.WIN_DIR}")
    print(f"-> {os.path.join(K.DS_ROOT, 'step1_report.json')}")
    print(f"\nmean {mean:.6f}  std {std:.6f}  "
          f"(preset reads back {mean_s:.6f} / {std_s:.6f} from "
          f"{os.path.basename(K.PRESET_JSON)})")
    if occ:
        print(f"Lanza Fig.16 occupancy over Q4-Q6: median "
              f"{100 * occ['median']:.1f} % (range {100 * occ['lo']:.1f}"
              f"-{100 * occ['hi']:.1f} %)  <- compare with recovered areas")
    print(f"amplitude vs solar calibration: median "
          f"{np.median([r['amp_over_identifiable'] for r in rows]):.1f}x the "
          f"identifiability limit ({limits['amp_identifiable']:.1e}); "
          f"scaled by k={k:.4g} the largest window is "
          f"{max_amp * k / limits['amp_identifiable']:.2f}x AMP_IDENTIFIABLE "
          f"and {max_amp * k / limits['pinn_max']:.2f}x PINN_DOMAIN_MAX")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
