# -*- coding: utf-8 -*-
"""Three-row strip, chronological: input curve / PUBLISHED spot parameters / OUR reconstruction.

Row 1  the conditioning light curve (physical dF_rel, x1e4), selected frame marked
Row 2  PUBLISHED spot parameters at the epoch nearest the window start, drawn
       as the visible-disk schematic of the reference plate:
         globe    orthographic sphere, graticule every 30 deg, shaded limb
         arc      Lanza 2019 Fig.9 activity rank per 18 deg longitude bin
         strip    Valio 2017 transit strip at his assumed b = -4.6 deg
         dots     individual occultation spot detections, lettered A-F
         caption  N detections (plus 'ARC2 map gap' where Fig.9 is missing),
                  Fig.16 disc coverage +-3sigma, Namekata 2020 total
       The arc is a longitude-only encoding -- it carries no latitude, so it is
       never read as a spot position.  The dots do carry a measured (x, y).
Row 3  OUR reconstruction (SunspotsReconstruct U-Net) with N / area / pred_px

Kepler-17 has no resolved ground truth, so row 3 has nothing to be scored
against.  Row 2 is the nearest available epoch, not a simultaneous measurement;
the CSV carries that lag per window instead of implying otherwise.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Circle, Wedge

import k17_common as K
import k17_cases as KC


def fold_quarter(img):
    """First-quadrant fold of a centred disc image.

    Imported from ``viz_30`` so ``fig2``/``fig5`` and this figure cannot drift
    apart; the fallback keeps this script importable on its own.
    """
    import sys
    if K.SANDBOX not in sys.path:
        sys.path.insert(0, K.SANDBOX)
    from SunspotsReconstruct.viz_30 import fold_quarter as _fq
    return _fq(img)


REF = os.path.join(K.DELIVERY, "output_results")
FIG9 = os.path.join(REF, "lanza2019", "lanza2019_fig9_activity_Q4-Q6.csv")
FIG16 = os.path.join(REF, "lanza2019", "lanza2019_fig16_spot_occupancy_Q4-Q6.csv")
OCC = os.path.join(REF, "occultations", "kepler17_q4_q6_visible_disks_points.csv")
NK = os.path.join(REF, "namekata2020", "namekata2020_table1.csv")
REP1 = os.path.join(K.DS_ROOT, "step1_report.json")

TOL_MAP_D = 3.0        # max |dt| to accept a Fig.9 slice
TOL_COV_D = 12.0       # max |dt| to accept a Fig.16 coverage point
RANK_MAX = 6.0
BIN_DEG = 18.0         # Lanza Fig.9 longitude bin width
VIEW_LAT = 20.0        # tilt of the schematic globe (deg)
STRIP_LAT = -4.6       # Valio's assumed impact latitude b
STRIP_HALF = 1.7       # half-height of the drawn transit strip (deg)
R_ARC_IN = 1.030
R_ARC_OUT = 1.130
# Fig.9 ranks 1..6 as a saturated ramp.  A continuous YlOrRd put rank 1-2 within
# a few percent of white, which made the whole ring vanish: most bins are rank
# 0-2.  Paint the ramp from 0.28 so every observed rank is visibly warmer than
# the grey used for "no activity".
RANK_COLS = ["0.87"] + [matplotlib.colormaps["YlOrRd"](v)
                        for v in np.linspace(0.28, 1.00, int(RANK_MAX))]
RANK_CMAP = ListedColormap(RANK_COLS, name="k17_rank")
RANK_NORM = BoundaryNorm(np.arange(-0.5, RANK_MAX + 1.5), int(RANK_MAX) + 1)


# ------------------------------------------------------------------ reference
def _csv(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def load_fig9():
    """{bjd: {lon_deg: rank}} over coloured slices only."""
    out = {}
    for r in _csv(FIG9):
        if r["status"] != "colored":
            continue
        out.setdefault(round(float(r["time_bjd_tdb"]), 3), {})[
            float(r["longitude_lanza_frame_deg"])] = float(
                r["display_color_rank_0_to_9"])
    return out


def load_fig16():
    return [(float(r["approx_bjd_tdb"]),
             float(r["spot_occupancy_fraction_fig16"]),
             float(r["lower_3sigma_fraction_fig16"]),
             float(r["upper_3sigma_fraction_fig16"])) for r in _csv(FIG16)]


def load_occ():
    """(bjd, panel, arc2_available, x/rstar, y/rstar) per occultation.

    ``arc2_available`` is the published flag saying whether an ARC2 activity
    map exists for that transit; when it is 0 the Fig.9 ring cannot be checked
    against the detection, which is worth printing.
    """
    return [(float(r["mid_transit_bjd_tdb"]), r["panel"],
             int(float(r["fig9_arc2_map_available"])),
             float(r["x_over_rstar"]), float(r["y_over_rstar"]))
            for r in _csv(OCC)]


def load_nk():
    return [(int(r["component"]), float(r["max_area_MSH"]),
             float(r["period_days"])) for r in _csv(NK)]


def load_windows():
    """{stem: {start_bjd, end_bjd, quarter}} -- straight from step1's report."""
    with open(REP1, encoding="utf-8") as fh:
        rep = json.load(fh)
    return {w["window"]: dict(start=float(w["start_bjd"]),
                              end=float(w["end_bjd"]),
                              quarter=int(w.get("quarter", 0)))
            for w in rep["windows"]}


def nearest(items, t0, tol):
    """(value, |dt|) for the closest entry; (None, |dt|) when nothing is close."""
    if not items:
        return None, None
    best = min(items, key=lambda x: abs(x[0] - t0))
    dt = abs(best[0] - t0)
    return (best, dt) if dt <= tol else (None, dt)


# -------------------------------------------------------------------- drawing
def ortho(lat, lon, b0=VIEW_LAT):
    """Orthographic screen projection; lon=0 is the central meridian.

    Returns (x, y, visible).  ``x`` grows to the right with increasing
    longitude, ``y`` grows upward, and ``visible`` is False on the far side.
    """
    b, l = np.radians(lat), np.radians(lon)
    b0r = np.radians(b0)
    x = np.cos(b) * np.sin(l)
    y = -np.sin(b0r) * np.cos(b) * np.cos(l) + np.cos(b0r) * np.sin(b)
    vis = np.cos(b0r) * np.cos(b) * np.cos(l) + np.sin(b0r) * np.sin(b) >= 0.0
    return x, y, vis


def _globe(ax):
    """Shaded sphere + 30-degree graticule, as in the reference plate."""
    n = 260
    g = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(g, g)
    R = np.hypot(X, Y)
    Z = np.sqrt(np.clip(1.0 - R ** 2, 0.0, 1.0))
    lx, ly, lz = -0.40, 0.46, 0.79
    nn = np.hypot(np.hypot(lx, ly), lz)
    shade = np.clip((X * lx + Y * ly + Z * lz) / nn, 0.0, 1.0)
    val = np.ma.masked_where(R > 1.0, 0.60 + 0.36 * shade)
    ax.imshow(val, extent=(-1.0, 1.0, -1.0, 1.0), origin="lower", cmap="gray",
              vmin=0.0, vmax=1.0, interpolation="bilinear", zorder=0.5)
    lam = np.linspace(-180.0, 180.0, 361)
    for lat in (-60.0, -30.0, 0.0, 30.0, 60.0):
        x, y, vis = ortho(lat, lam)
        ax.plot(np.where(vis, x, np.nan), np.where(vis, y, np.nan),
                lw=0.26, color="0.68", zorder=1.5)
    bet = np.linspace(-90.0, 90.0, 181)
    for lm in range(-150, 180, 30):
        x, y, vis = ortho(bet, lm)
        ax.plot(np.where(vis, x, np.nan), np.where(vis, y, np.nan),
                lw=0.26, color="0.68", zorder=1.5)
    ax.add_patch(Circle((0, 0), 1.0, fc="none", ec="0.55", lw=0.5, zorder=2))
    ax.set_xlim(-1.22, 1.22)
    ax.set_ylim(-1.46, 1.20)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def _arc(ax, bins):
    """Fig.9 activity ring: 18-deg longitude bins, lon=0 at the top.

    Longitude only -- the ring deliberately encodes no latitude, so it can
    never be read as a spot position.  Every bin is painted, rank 0 in grey, so
    the wheel always reads as a ring instead of dissolving into the page
    whenever the activity is low.
    """
    for lo in range(0, 360, int(BIN_DEG)):
        lon = lo + BIN_DEG / 2.0
        rk = 0 if not bins else bins.get(lon, 0)
        base = 90.0 - lon
        ax.add_patch(Wedge((0, 0), R_ARC_OUT, base - BIN_DEG / 2 + 0.6,
                           base + BIN_DEG / 2 - 0.6,
                           width=R_ARC_OUT - R_ARC_IN,
                           fc=RANK_CMAP(RANK_NORM(min(rk, RANK_MAX))),
                           ec="none", zorder=3.0))


def _strip(ax):
    """Valio's transit strip: the band of the disc a transit chord sweeps."""
    lam = np.linspace(-180.0, 180.0, 361)
    lo_x, lo_y, lo_v = ortho(STRIP_LAT - STRIP_HALF, lam)
    hi_x, hi_y, hi_v = ortho(STRIP_LAT + STRIP_HALF, lam)
    vis = lo_v & hi_v
    ax.fill_between(np.where(vis, lo_x, np.nan), np.where(vis, lo_y, np.nan),
                    np.where(vis, hi_y, np.nan), color="#9ecae1", alpha=0.55,
                    lw=0.0, zorder=2.2)
    cx, cy, cv = ortho(STRIP_LAT, lam)
    ax.plot(np.where(cv, cx, np.nan), np.where(cv, cy, np.nan), lw=0.5,
            ls=(0, (2.5, 1.8)), color="#2171b5", zorder=2.4)


def draw_published(ax, bjd0, win, ref, fs):
    """Row 2: the reference plate's visible-disk schematic for this epoch.

    Everything drawn is a published quantity: the globe is schematic, the ring
    is Lanza Fig.9 activity (longitude only), the strip is Valio's assumed
    impact latitude, the dots are his measured occultation positions.
    """
    fig9, fig16, occ, nk = ref
    # nearest() returns (None, dt) when nothing is close enough, so unpack the
    # payload rather than trusting `hit is not None`.
    cand, _ = nearest([(t, v) for t, v in fig9.items()], bjd0, TOL_MAP_D)
    hit = cand[1] if cand is not None else None
    hit_t = cand[0] if cand is not None else None

    _globe(ax)
    _arc(ax, hit)
    _strip(ax)

    inside = [(t, p, a, x, y) for t, p, a, x, y in occ
              if win["start"] <= t <= win["end"]]
    letters = []
    for t, panel, _a, x, y in inside:
        ax.plot(x, y, "o", ms=max(1.8, fs * 0.55), mfc="k", mec="white",
                mew=0.5, zorder=5)
        if panel not in letters:
            letters.append(panel)
    if inside:
        t0 = min(t for t, _, _, _, _ in inside)
        ax.set_title(f"{''.join(letters)}   t\u2032={t0 - 2454900:.1f} d"
                     f" / Q{win['quarter']}", fontsize=fs - 0.3, pad=1.6,
                     color="0.15")
    elif hit_t is not None:
        ax.set_title(f"Fig.9 t={hit_t - 2454900:.0f}", fontsize=fs - 0.5,
                     pad=1.6, color="0.30")
    else:
        ax.set_title("", fontsize=fs)

    cov, dtc = nearest(fig16, bjd0, TOL_COV_D)
    if cov is not None:
        _, f, lo, hi = cov
        line = f"cov {100 * f:.1f}\u00b1{100 * 0.5 * (hi - lo):.1f}%"
    else:
        line = f"cov n/a ({dtc:.0f}d)"
    if inside:
        n = len(inside)
        cap = f"{n} detection" + ("" if n == 1 else "s")
        if any(a == 0 for _, _, a, _, _ in inside):
            cap += "  \u00b7  ARC2 gap"
    else:
        cap = "no transit"
    ax.text(0.0, -1.17, cap + "\n" + line, ha="center", va="top",
            fontsize=max(fs - 0.9, 2.6), linespacing=1.35, color="0.20",
            zorder=6)


def draw_ours(ax, case, fs, fold=True):
    img = np.asarray(case["_pred"], float)
    if fold:
        img = fold_quarter(img)
    ax.imshow(img, cmap="gray", vmin=-1.0, vmax=0.2,
              interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("0.75")
        sp.set_linewidth(0.4)
    if fold:
        # The fold puts the disc centre in the bottom-left corner, so the two
        # axes are the panel edges.  Label them or the quarter looks arbitrary.
        ax.text(0.985, 0.02, "|CMD| \u2192", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=fs - 1.0, color="0.72")
        ax.text(0.015, 0.985, "\u2191 |lat|", transform=ax.transAxes,
                ha="left", va="top", fontsize=fs - 1.0, color="0.72",
                rotation=90)
    areas = [s["area"] for s in case["sources"] if s.get("area") is not None]
    tot = sum(areas) / 1e3 if areas else 0.0
    ax.set_title(f"N={case['n']}  A={tot:.0f}e3\n"
                 f"{case['pred_px']}px  R\u00b2={case['flux_r2']:.2f}",
                 fontsize=fs - 0.5, pad=1.6)


# ----------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=os.path.join(K.WORK, "cases"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default=os.path.join(K.DELIVERY, "figures20_kepler17"))
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--fold", choices=("ours", "none"), default="ours",
                    help="quarter-disc fold of row 3.  'ours' (default) folds "
                         "the light-curve reconstruction, which fixes |lat| and "
                         "|CMD| but not their signs; 'none' shows the full disc.  "
                         "Row 2 is never folded -- its spot positions are "
                         "measured occultations, so the signs are known.")
    args = ap.parse_args(argv)

    wins = load_windows()
    all_cases = KC.load(args.cases)
    cases = [c for c in all_cases if c["window"] in wins]
    skipped = len(all_cases) - len(cases)
    if skipped:
        print(f"WARNING: {skipped} case(s) have no step1 entry and were dropped; "
              f"re-run step1/step2 so the two agree")
    cases.sort(key=lambda c: wins[c["window"]]["start"])       # chronological

    if len(cases) > args.n:
        idx = sorted(set(np.linspace(0, len(cases) - 1, args.n)
                         .round().astype(int).tolist()))
        cases = [cases[i] for i in idx]
    if len(cases) < args.n:
        print(f"WARNING: only {len(cases)} windows, requested {args.n}")

    ref = (load_fig9(), load_fig16(), load_occ(), load_nk())
    nc = len(cases)
    fs = 5.0 if nc <= 12 else 4.2
    col_w = 0.98 if nc <= 12 else 0.86

    fig = plt.figure(figsize=(col_w * nc + 1.5, 5.45))
    gs = fig.add_gridspec(3, nc, height_ratios=[0.95, 1.85, 0.95],
                          left=0.033, right=0.996, top=0.842, bottom=0.105,
                          wspace=0.14, hspace=0.30)

    for i, c in enumerate(cases):
        win = wins[c["window"]]
        bjd0, frame = win["start"], int(c["frame"])

        # ---- row 1 -----------------------------------------------------
        ax = fig.add_subplot(gs[0, i])
        t = np.asarray(c["t_hours"], float)
        y = np.asarray(c["deficit"], float) * 1e4
        ax.plot(t, y, "-o", ms=1.7, lw=0.9, color="#1f4e79")
        ax.axvline(t[frame], color="0.36", lw=0.6, ls="--")
        pad = 0.14 * max(np.ptp(y), 1e-9)
        ax.set_xlim(t[0] - 9, t[-1] + 9)
        ax.set_ylim(y.min() - pad, y.max() + pad)
        ax.tick_params(labelsize=max(fs - 0.6, 3.2), length=1.3, pad=1.1)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3, prune="both"))
        ax.set_title(f"{c['window'][:8]}\n{c['window'][9:13]}  Q{win['quarter']}",
                     fontsize=fs - 0.3, pad=1.6)
        ax.text(0.03, 0.95, f"amp {c['amp']:.1e}", transform=ax.transAxes,
                va="top", fontsize=max(fs - 0.7, 3.0), color="0.25")
        if i == 0:
            ax.set_ylabel("dF_rel\n[1e-4]", fontsize=fs + 0.6)
            ax.text(-0.46, 1.16, "row 1  input light curve",
                    transform=ax.transAxes, rotation=90, fontsize=fs + 0.4,
                    va="top", ha="center", fontweight="bold", color="#1f4e79")

        # ---- row 2 -----------------------------------------------------
        ax = fig.add_subplot(gs[1, i])
        draw_published(ax, bjd0, win, ref, fs)
        if i == 0:
            ax.text(-0.30, 1.02, "row 2  published visible disk",
                    transform=ax.transAxes, rotation=90, fontsize=fs,
                    va="top", ha="center", fontweight="bold", color="#8c2d04")

        # ---- row 3 -----------------------------------------------------
        ax = fig.add_subplot(gs[2, i])
        draw_ours(ax, c, fs, fold=(args.fold != "none"))
        if i == 0:
            ax.text(-0.34, 1.12, "row 3  our reconstruction",
                    transform=ax.transAxes, rotation=90, fontsize=fs,
                    va="top", ha="center", fontweight="bold", color="0.15")

    # One short line per idea: a single long sentence exceeds the sheet width
    # and gets clipped on both sides by savefig().
    st = [
        "Kepler-17 (KIC 10619192) \u2014 chronological, one sample per column",
        "row 1  input light curve (7.5 d = 0.62 P_rot)",
        "row 2  PUBLISHED visible stellar disk at the epoch nearest the window: "
        "outer arc = Lanza Fig.9 activity rank per 18\u00b0 bin "
        "(longitude only, no latitude);",
        "        blue strip = Valio transit strip at his assumed b=\u22124.6\u00b0; "
        "black dots = individual occultation detections A\u2013F; caption = "
        "#detections, Fig.16 coverage \u00b13\u03c3, missing ARC2 maps",
        "row 3  OUR U-Net reconstruction \u2014 Kepler-17 has no resolved ground "
        "truth, so row 3 cannot be scored and row 2 is a nearby epoch, not a "
        "simultaneous measurement",
    ]
    if args.fold != "none":
        st.append(
            "row 3 shows ONE QUADRANT: the four mirror images "
            "(+lat,+CMD)(+lat,\u2212CMD)(\u2212lat,+CMD)(\u2212lat,\u2212CMD) are "
            "superposed, since a light curve fixes |lat| and |CMD| but not their "
            "signs")
    fig.suptitle("\n".join(st), fontsize=fs + 2.0, y=0.998, linespacing=1.4)

    # ---- shared legend, in the band freed by bottom=0.105 ----------------
    cax = fig.add_axes([0.055, 0.038, 0.13, 0.017])
    sm = plt.cm.ScalarMappable(cmap=RANK_CMAP, norm=RANK_NORM)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 3, 6])
    cb.ax.tick_params(labelsize=max(fs - 1.0, 2.6), length=1.2, pad=1.0)
    cb.outline.set_linewidth(0.4)
    cax.set_title("outer arc / Fig.9 activity rank (grey = 0, none)",
                  fontsize=max(fs - 0.9, 3.0), pad=2.0, color="0.25")

    leg = fig.add_axes([0.26, 0.020, 0.72, 0.048])
    leg.set_xlim(0, 1)
    leg.set_ylim(0, 1)
    leg.axis("off")
    lf = max(fs - 0.6, 3.2)
    leg.plot(0.005, 0.66, "o", ms=max(2.0, fs * 0.55), mfc="k", mec="white",
             mew=0.5, clip_on=False)
    leg.text(0.018, 0.66, "transit spot detection", va="center",
             fontsize=lf, color="0.20")
    leg.add_patch(plt.Rectangle((0.150, 0.58), 0.016, 0.16, fc="#9ecae1",
                                alpha=0.75, ec="none"))
    leg.text(0.172, 0.66, "transit strip (b = \u22124.6\u00b0)", va="center",
             fontsize=lf, color="0.20")
    leg.add_patch(plt.Rectangle((0.315, 0.52), 0.036, 0.28, fc="none",
                                ec="0.55", lw=0.5))
    leg.text(0.357, 0.66, "schematic disk: graticule 30\u00b0, "
             "tilt +20\u00b0; all dots use one fitted latitude and a fixed "
             "symbol size", va="center", fontsize=lf, color="0.20")
    leg.text(0.005, 0.13, "sources: Lanza et al. (2019) Fig.9 and Fig.16, "
             "Valio et al. (2017), Namekata et al. (2020); Namekata "
             "four-component total "
             f"{sum(a for _, a, _ in ref[3]) / 1e3:.1f}e3 MSH",
             va="center", fontsize=lf - 0.4, color="0.35")

    os.makedirs(args.out, exist_ok=True)
    png = os.path.join(args.out, "fig_three_row_published_vs_ours.png")
    fig.savefig(png, dpi=args.dpi)
    plt.close(fig)
    print(f"  {png}   ({os.path.getsize(png) / 1e6:.2f} MB, {nc} columns)")

    # ---- side table: every lag made explicit ----------------------------
    out_csv = os.path.join(args.out, "three_row_samples.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["idx", "window", "bjd_start", "quarter", "amp", "n",
                     "area_msh", "pred_px", "flux_r2", "token_sat",
                     "fig9_bjd", "fig9_dt_d", "fig16_cov", "fig16_hi_3sig",
                     "fig16_dt_d", "transits_inside"])
        for i, c in enumerate(cases):
            win = wins[c["window"]]
            m, dtm = nearest([(t, v) for t, v in ref[0].items()], win["start"],
                             TOL_MAP_D)
            cv, dtc = nearest(ref[1], win["start"], TOL_COV_D)
            ins = [p for t, p, _a, _, _ in ref[2]
                   if win["start"] <= t <= win["end"]]
            areas = [s["area"] for s in c["sources"] if s.get("area") is not None]
            wr.writerow([i, c["window"], f"{win['start']:.5f}", win["quarter"],
                         f"{c['amp']:.6e}", c["n"], f"{sum(areas):.0f}",
                         c["pred_px"], f"{c['flux_r2']:.4f}",
                         f"{c.get('token_sat', float('nan')):.2f}",
                         f"{m[0]:.3f}" if m else "",
                         f"{dtm:.2f}" if dtm is not None else "",
                         f"{cv[1]:.5f}" if cv else "",
                         f"{cv[3]:.5f}" if cv else "",
                         f"{dtc:.2f}" if dtc is not None else "",
                         ";".join(ins)])
    print(f"  {out_csv}")

    n_lat = sum(1 for c in cases for f in c["flags"]
                if f == "latitude_not_determined")
    n_tr = sum(1 for c in cases for t, _, _, _, _ in ref[2]
               if wins[c["window"]]["start"] <= t <= wins[c["window"]]["end"])
    print(f"  latitude_not_determined {n_lat}/{nc}   transits inside: {n_tr}")
    print(f"  amp {min(c['amp'] for c in cases):.2e} .. "
          f"{max(c['amp'] for c in cases):.2e}   "
          f"k = {cases[0].get('amp_scale', float('nan')):.5f}")
    print(f"  span {cases[0]['window']} .. {cases[-1]['window']}  (chronological)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
