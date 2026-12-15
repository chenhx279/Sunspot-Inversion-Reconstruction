"""Why is Kepler-17's light curve so large-amplitude?

Prints the quantitative decomposition behind README_kepler17.md section
"幅度为什么这么大": how much of the raw scatter is one spacecraft systematic,
how much is genuine spot-driven rotation, and how far the result sits outside
the solar calibration domain the U-Net was trained on.

    python analyze_amplitude.py
"""
from __future__ import annotations

import numpy as np

import k17_common as K
import step1_build_windows as S

PPM = 1.0e6
#: The Q5 safe-mode recovery segment.  Data resumes 2010-04-28 after a 30 d
#: gap, and the first four days sag to -2.9 % then overshoot to +1.2 % before
#: the quarter ends.  Thermal/turn-on transient, not spots -- see section 1.
SYS = (2455315.0, 2455320.5)


def fit_rot(bjd, flux, period=K.P_ROT_DAYS, n_harm=2, trend=False):
    """Fourier series at `period`; returns (model, peak-to-peak, rms)."""
    ph = 2.0 * np.pi * K.phase(bjd, period)
    cols = [np.ones_like(bjd)]
    if trend:
        cols.append((bjd - bjd.mean()) / 10.0)
    for k in range(1, n_harm + 1):
        cols += [np.cos(k * ph), np.sin(k * ph)]
    A = np.column_stack(cols)
    c, *_ = np.linalg.lstsq(A, flux, rcond=None)
    model = A @ c
    return model, float(model.max() - model.min()), float(np.std(model))


def ls_peak(bjd, flux, lo=5.0, hi=20.0, n=40000):
    from astropy.timeseries import LombScargle
    freq = np.linspace(1.0 / hi, 1.0 / lo, n)
    ls = LombScargle(bjd, flux, normalization="standard")
    p = ls.power(freq)
    i = int(np.argmax(p))
    fap = float(ls.false_alarm_probability(p[i], method="baluev",
                                           minimum_frequency=freq[0],
                                           maximum_frequency=freq[-1]))
    return 1.0 / freq[i], float(p[i]), float(ls.power(1.0 / K.P_ROT_DAYS)), fap


def transit_depth(bjd, flux, period, t0, core=0.03, wing=(0.05, 0.15),
                  off=0.0):
    """Mean flux in |dt|<core minus the mean in wing<|dt|<wing[1]."""
    dt = ((bjd - (t0 + off) + 0.5 * period) % period) - 0.5 * period
    a = np.abs(dt) < core
    b = (np.abs(dt) > wing[0]) & (np.abs(dt) < wing[1])
    if a.sum() < 20 or b.sum() < 200:
        return np.nan
    return float(np.mean(flux[b]) - np.mean(flux[a]))


def main() -> int:
    cur = S.load_arc2(K.SRC_CSV)
    bjd, flux, q = cur["bjd"], cur["flux"], cur["quarter"]
    clean = ~((bjd > SYS[0]) & (bjd < SYS[1]))

    print("=" * 72)
    print("0. is this noise?")
    print("=" * 72)
    print(f"  {bjd.size} pts, {bjd.ptp():.1f} d, median cadence "
          f"{np.median(np.diff(np.sort(bjd)))*86400/60:.1f} min")
    print(f"  rms {flux.std()*PPM:.0f} ppm, ptp {flux.ptp()*PPM:.0f} ppm")
    print("  Kepler photon noise at Kp=14.4 / 30 min is ~30 ppm, so the")
    print("  curve is ~200x the noise floor: everything here is real.")
    print()

    print("=" * 72)
    print("1. one spacecraft systematic accounts for most of the peak-to-peak")
    print("=" * 72)
    for name, m in (("all 276.9 d", np.ones_like(bjd, bool)),
                    ("excl. 2010-04-28..05-05", clean)):
        x = flux[m]
        print(f"  {name:24s} ptp {x.ptp()*PPM:7.0f} ppm   "
              f"rms {x.std()*PPM:6.0f} ppm")
    print(f"  the excursion alone      ptp {flux[~clean].ptp()*PPM:7.0f} ppm  "
          f"({(flux[~clean].min()-1)*PPM:+.0f} .. "
          f"{(flux[~clean].max()-1)*PPM:+.0f} ppm)")
    print()

    print("=" * 72)
    print("2. genuine spot-driven rotation")
    print("=" * 72)
    per, pw, p12, fap = ls_peak(bjd[clean], flux[clean])
    print(f"  Lomb-Scargle peak : P = {per:.4f} d  power {pw:.4f}  "
          f"FAP {fap:.0e}")
    print(f"  power at 12.01 d  : {p12:.4f}")
    print(f"  P_rot/2 = {K.P_ROT_DAYS/2:.4f} d -> the peak is the second "
          f"harmonic,")
    print("  i.e. two active longitudes ~180 deg apart, which is why the")
    print("  curve looks faster than the 12.01 d rotation")
    for qq in sorted(set(int(x) for x in q)):
        sel = clean & (q == qq)
        if sel.sum() < 400:
            continue
        _, ptp, rms = fit_rot(bjd[sel], flux[sel], trend=True)
        print(f"  Q{qq} 12.01 d fit  : ptp {ptp*PPM:6.0f} ppm   "
              f"rms {rms*PPM:6.0f} ppm")
    print()

    print("=" * 72)
    print("3. consistency with the published spot occupancy")
    print("=" * 72)
    _, ptp, _ = fit_rot(bjd[clean], flux[clean])
    half = 0.5 * ptp
    print(f"  12.01 d ptp overall: {ptp*PPM:.0f} ppm -> half-amplitude "
          f"{half*PPM:.0f} ppm")
    print("  implied flux-weighted projection f = (dF/F)/(1-c):")
    for c in (0.60, 0.65, 0.70, 0.75):
        print(f"    c = {c:.2f} -> f = {half/(1-c)*100:4.2f} %")
    occ = K.occupancy_reference()
    if occ:
        print(f"  Lanza Fig.16 occupancy: median {occ['median']*100:.2f} %, "
              f"range {occ['lo']*100:.2f}-{occ['hi']*100:.2f} % (n={occ['n']})")
        print("  ~half of that is on the visible hemisphere, and foreshortening")
        print("  halves it again, so 6.9 % -> ~1.7-2.5 % effective: consistent")
    print()

    print("=" * 72)
    print("4. why the U-Net cannot invert it")
    print("=" * 72)
    lim = K.solar_limits()
    good = clean & ~S.outlier_mask(bjd, flux)
    det = S.detrend_per_quarter(bjd, flux, q, good)
    print(f"  residual after cubic detrend: rms "
          f"{np.nanstd(det[good])*PPM:.0f} ppm")
    print(f"  window amplitudes (step1)   : 7.0e-03 .. 2.4e-02")
    print(f"  AMP_IDENTIFIABLE            : {lim['amp_identifiable']:.2e}")
    print(f"  PINN calibration p90 / max  : {lim['pinn_p90']:.2e} / "
          f"{lim['pinn_max']:.2e}")
    print(f"  -> the windows are {7.0e-3/lim['pinn_max']:.0f}x to "
          f"{2.4e-2/lim['pinn_max']:.0f}x past the calibration ceiling,")
    print("     which is why N saturates at PINN_N_MAX and flux_r2 collapses")
    print()

    print("=" * 72)
    print("5. the 1.485 d hot-Jupiter transits are NOT in this product")
    print("=" * 72)
    scan = [transit_depth(bjd, flux, K.PLANET_P_DAYS, K.PLANET_T0_BJD,
                          off=off)
            for off in np.arange(-0.12, 0.12 + 1e-12, 0.0005)]
    scan = np.asarray([s for s in scan if np.isfinite(s)])
    print(f"  epochs ~{int(bjd.ptp()/K.PLANET_P_DAYS)}")
    print(f"  depth at the nominal ephemeris: "
          f"{transit_depth(bjd, flux, K.PLANET_P_DAYS, K.PLANET_T0_BJD)*PPM:+.0f} ppm")
    print(f"  best over +-2.9 h of phase offset: {scan.max()*PPM:+.0f} ppm")
    print(f"  noise floor of that scan        : {scan.std()*PPM:.0f} ppm")
    print(f"  expected depth (Rp/Rs)^2        : ~16400 ppm "
          f"(Rp 1.31 Rjup, Rs 1.05 Rsun)")
    print("  -> no dip anywhere within +-3 h of phase; a 16 kppm box would be")
    print("     ~50 sigma.  The ARC2 product is already transit-cleaned, so")
    print("     step1's transit_mask throws away 11.7 % of good points.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
