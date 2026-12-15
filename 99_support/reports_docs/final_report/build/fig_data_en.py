# -*- coding: utf-8 -*-
"""Data / inversion figures: Fig. 3, 5, 6, 7, 8 (English labels)."""
import json
import glob
import os
import re

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec

from fstyle import (C_BLUE, C_RED, C_GREEN, C_ORANGE, C_PURPLE, C_GRAY,
                    panel_label, pretty, thin_cbar, save)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(os.path.dirname(HERE), "figs")
LC = os.path.join(ROOT, "solar_dataset", "processed")


def load_windows():
    ws = []
    with open(os.path.join(LC, "08_lightcurve", "windows.jsonl"), encoding="utf-8") as f:
        for line in f:
            ws.append(json.loads(line))
    return ws


# ------------------------------------------------------------------ Fig. 3
# Six frames, three per activity class: mid-high years (cycle-24 maximum and
# its 2015 shoulder, plus the 2022 rise of cycle 25) and mid-low years (the
# declining phase, the cycle-24/25 minimum, the early rise of cycle 25).  The
# split mirrors the dataset design: the inversion must work at both ends of the
# activity cycle, so the sample strip is deliberately balanced.
SAMPLES_HIGH = ["20141023", "20150825", "20220420"]
SAMPLES_LOW = ["20160430", "20190508", "20211008"]
SAMPLES = SAMPLES_HIGH + SAMPLES_LOW
CROPS = slice(48, 464)
SPLIT_PCT = 0.05          # mean spot coverage separating mid-high from mid-low
CLASS_COL = {"high": C_RED, "low": C_BLUE}
CLASS_NAME = {"high": "Mid-high activity years", "low": "Mid-low activity years"}


def _frame(date):
    """Continuum frame and its deficit field for one calendar day."""
    p1 = glob.glob(os.path.join(LC, "04_lowres_images", "**",
                                f"*{date}_*continuum.npy"), recursive=True)[0]
    p2 = p1.replace("04_lowres_images", "05_delta_intensity") \
           .replace("continuum.npy", "continuum_dI.npy")
    return np.load(p1), np.load(p2)


def _yearly_coverage(n_per_year=18, seed=0):
    """Mean spot-area fraction per year -- the objective activity label."""
    rng = np.random.default_rng(seed)
    by_year = {}
    for split in ("train", "validate"):
        for f in glob.glob(os.path.join(LC, "04_lowres_images", split,
                                        "*continuum.npy")):
            m = re.search(r"\.(\d{8})_\d{6}_", os.path.basename(f))
            if m:
                by_year.setdefault(m.group(1)[:4], []).append(f)
    out = {}
    for y in sorted(by_year):
        files = sorted(by_year[y])
        pick = [files[i] for i in
                rng.choice(len(files), size=min(n_per_year, len(files)),
                           replace=False)]
        vals = []
        for f in pick:
            dp = f.replace("04_lowres_images", "05_delta_intensity") \
                  .replace("continuum.npy", "continuum_dI.npy")
            if not os.path.exists(dp):
                continue
            D = np.load(dp)
            ok = np.isfinite(D)
            if ok.any():
                vals.append(100.0 * ((D < -0.15) & ok).sum() / ok.sum())
        if vals:
            out[y] = float(np.mean(vals))
    return out


def _spot_area(D):
    """Spot area as a percentage of the visible disc for one deficit field."""
    ok = np.isfinite(D)
    if not ok.any():
        return np.nan
    return 100.0 * ((D < -0.15) & ok).sum() / ok.sum()


def fig3_dataset():
    w = [x for x in load_windows() if x["sample_id"] == "train_20170505"][0]
    cov = _yearly_coverage()
    frames = {d: _frame(d) for d in SAMPLES}
    _, dI = frames[SAMPLES[0]]
    areas = {d: _spot_area(frames[d][1]) for d in SAMPLES}
    cls_of = {d: ("high" if cov[d[:4]] >= SPLIT_PCT else "low") for d in SAMPLES}

    # the strip must stay balanced: three frames per activity class
    n_high = sum(1 for d in SAMPLES if cls_of[d] == "high")
    n_low = len(SAMPLES) - n_high
    if (n_high, n_low) != (len(SAMPLES_HIGH), len(SAMPLES_LOW)):
        raise ValueError("Fig. 3 sample split broke: %d mid-high / %d mid-low "
                         "(threshold %.2f%%)" % (n_high, n_low, SPLIT_PCT))

    fig = plt.figure(figsize=(6.0, 5.4))

    # ---- (a) one continuum frame per sample date, grouped by activity class
    TW, TH = 0.1408, 0.1565          # square tiles (0.845 in)
    GAP, GRP = 0.0045, 0.022         # in-group gap / between-group gap
    TILE_Y = 0.7735
    tile_ax = []
    x = 0.075
    for i, d in enumerate(SAMPLES):
        if i == len(SAMPLES_HIGH):
            x += GRP
        ax = fig.add_axes([x, TILE_Y, TW, TH])
        Im, dIm = frames[d]
        ax.imshow(Im[CROPS, CROPS], cmap="gray", vmin=0.90, vmax=1.05,
                  origin="lower")
        ax.contour(np.nan_to_num(dIm[CROPS, CROPS], nan=0.0), levels=[-0.15],
                   colors=C_ORANGE, linewidths=0.45)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(CLASS_COL[cls_of[d]])
            sp.set_linewidth(1.3)
        ax.set_title("%s-%s-%s" % (d[:4], d[4:6], d[6:]),
                     fontsize=6.4, color=CLASS_COL[cls_of[d]], pad=2.6)
        ax.set_xlabel(r"$A$ = %.2f%%" % areas[d], fontsize=6.0, labelpad=1.5)
        tile_ax.append(ax)
        x += TW + GAP

    # group headings, centred over each half of the strip
    for cls, idx in (("high", slice(0, len(SAMPLES_HIGH))),
                     ("low", slice(len(SAMPLES_HIGH), len(SAMPLES)))):
        pos = [a.get_position() for a in tile_ax[idx]]
        fig.text(0.5 * (pos[0].x0 + pos[-1].x1), 0.972, CLASS_NAME[cls],
                 fontsize=7.2, color=CLASS_COL[cls], fontweight="bold",
                 ha="center", va="center")
    fig.text(0.030, 0.972, "(a)", fontsize=8, fontweight="bold",
             ha="left", va="center")
    fig.text(0.075, 0.741,
             r"One HMI continuum frame per date; orange contour: $\Delta I$ < $-0.15$"
             r"   ($A$ = spot area, % of disc)", fontsize=6.6, color=C_GRAY,
             ha="left", va="top")

    # ---- (b) the deficit field of the first date
    ax = fig.add_axes([0.075, 0.470, 0.180, 0.200])
    im = ax.imshow(dI, cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -0.30, 0.30),
                   origin="lower")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Deficit field", fontsize=7.8, pad=3.0)
    cax = fig.add_axes([0.075, 0.432, 0.180, 0.009])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    thin_cbar(cb, labelsize=5.6)
    cb.set_label(r"$\Delta I/I_0$", fontsize=5.8, labelpad=1.2)
    panel_label(ax, "(b)", x=-0.13, y=1.06, fontsize=8)

    # ---- (c) yearly activity level, the split used to balance the strip
    ax = fig.add_axes([0.334, 0.425, 0.281, 0.247])
    years = sorted(cov)
    cols = [C_RED if cov[y] >= SPLIT_PCT else C_BLUE for y in years]
    ax.bar(range(len(years)), [cov[y] for y in years], color=cols, width=0.68,
           alpha=0.85)
    ax.axhline(SPLIT_PCT, color=C_GRAY, lw=0.7, ls="--")
    for d in SAMPLES:
        j = years.index(d[:4])
        ax.plot(j, areas[d], "o", ms=3.4, mfc="none",
                mec=CLASS_COL[cls_of[d]], mew=0.9)
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels([y[2:] for y in years], fontsize=6.6, rotation=0)
    ax.set_xlabel("Year", fontsize=7.4)
    ax.set_ylabel("Mean spot area (% of disc)", fontsize=7.2)
    ax.set_ylim(0, 0.90)
    ax.set_title("Activity level per year", fontsize=7.8, pad=3.0)
    ax.legend(handles=[
        plt.Line2D([], [], color=C_GRAY, lw=0.7, ls="--",
                   label="split %.2f%%" % SPLIT_PCT),
        plt.Line2D([], [], ls="", marker="o", mfc="none", mec=C_GRAY, ms=3.4,
                   mew=0.9, label="the %d samples" % len(SAMPLES))],
        loc="upper right", fontsize=5.6, handlelength=1.4,
        handletextpad=0.4, borderaxespad=0.25, labelspacing=0.3)
    pretty(ax)
    panel_label(ax, "(c)", x=-0.15, y=1.03, fontsize=8)

    # ---- (d) disc-integrated area-deficit calibration
    ax = fig.add_axes([0.672, 0.425, 0.303, 0.247])
    A, D = [], []
    for x in load_windows():
        a = np.array(x["a_total"], float)
        d = np.array(x["dF_rel"], float)
        m = np.isfinite(a) & np.isfinite(d)
        if m.sum() > 10:
            A.append(a[m].mean())
            D.append(d[m].mean())
    A = np.array(A); D = np.array(D)
    k, b = np.polyfit(A, D, 1)
    r = np.corrcoef(A, D)[0, 1]
    r2 = 1 - np.sum((D - (k * A + b)) ** 2) / np.sum((D - D.mean()) ** 2)
    ax.scatter(A * 1e6, D * 1e4, s=4.5, color=C_BLUE, alpha=0.5, lw=0)
    xs = np.linspace(A.min(), A.max(), 50)
    ax.plot(xs * 1e6, (k * xs + b) * 1e4, "-", color=C_RED, lw=1.1)
    ax.set_xlabel("Sunspot area fraction (ppm)", fontsize=7.8)
    ax.set_ylabel(r"Mean $\Delta F$ ($10^{-4}$)", fontsize=7.8)
    ax.set_title("Area-deficit calibration", fontsize=7.8, pad=3.0)
    ax.text(0.05, 0.86, f"$r$ = {r:.3f}\n$R^2$ = {r2:.2f}\nslope = {k:.3f}",
            transform=ax.transAxes, fontsize=6.8, va="top", linespacing=1.6)
    pretty(ax)
    panel_label(ax, "(d)", x=-0.16, y=1.03, fontsize=8)

    # ---- (e) one light-curve window
    ax = fig.add_axes([0.075, 0.095, 0.545, 0.225])
    t = np.arange(len(w["dF_rel"]))
    d = np.array(w["dF_rel"], float) * 1e4
    ok = np.array(w["bg_ok"], bool)
    ax.axhline(0, color=C_GRAY, lw=0.6, ls=":")
    ax.plot(t, d, "-", color=C_BLUE, lw=1.1)
    ax.plot(t[ok], d[ok], "o", ms=2.0, color=C_BLUE)
    ax.plot(t[~ok], d[~ok], "x", ms=4.2, color=C_RED, mew=0.9)
    ax.set_xlabel("Frame index within window (24 h cadence)", fontsize=7.6)
    ax.set_ylabel(r"$\Delta F_{\rm rel}$ ($10^{-4}$)", fontsize=7.6)
    ax.set_title("Light-curve window (56 frames $\\approx$ 55 d, mid-low year 2017)",
                 fontsize=7.8, pad=3.0)
    ax.text(0.015, 0.08, r"red crosses: bg\_ok = False (excluded)",
            transform=ax.transAxes, fontsize=6.4, color=C_RED)
    pretty(ax)
    panel_label(ax, "(e)", x=-0.10, y=1.03, fontsize=8)

    # ---- (f) dataset size
    ax = fig.add_axes([0.686, 0.095, 0.287, 0.225])
    vals = [1410, 444, 412]
    bars = ax.bar(range(3), vals, color=[C_BLUE, C_BLUE, C_GREEN], width=0.62)
    for bb, v in zip(bars, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v * 1.03, f"{v}",
                ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Frames", "Windows", "Clean"], fontsize=6.6)
    ax.set_ylabel("Count", fontsize=7.6)
    ax.set_ylim(0, 1650)
    ax.set_title("Dataset size", fontsize=7.8, pad=3.0)
    pretty(ax)
    panel_label(ax, "(f)", x=-0.20, y=1.03, fontsize=8)

    save(fig, os.path.join(OUT, "fig03_dataset.png"))


# ------------------------------------------------------------------ Fig. 5
def fig5_fits():
    D = json.load(open(os.path.join(ROOT, "solar_dataset", "pinn_lc", "out",
                                    "pred_phi.json"), encoding="utf-8"))
    rows = []
    for rec in D:
        if rec["split"] != "validate":
            continue
        o = np.array(rec["dF_obs"], float)
        h = np.array(rec["dF_hat"], float)
        m = np.isfinite(o) & np.isfinite(h)
        o, h = o[m], h[m]
        ss = np.sum((o - h) ** 2)
        st = np.sum((o - o.mean()) ** 2)
        rows.append((1 - ss / st, rec, o, h))
    rows.sort(key=lambda x: x[0])
    pick = [rows[int(q * (len(rows) - 1))] for q in (0.10, 0.50, 0.90)]

    fig = plt.figure(figsize=(6.0, 3.5))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[2.0, 1.0], hspace=0.14,
                  wspace=0.28, left=0.085, right=0.985, top=0.885, bottom=0.135)

    for i, (r2, rec, o, h) in enumerate(pick):
        ax = fig.add_subplot(gs[0, i])
        t = np.arange(len(o))
        ax.plot(t, o * 1e4, "o", ms=1.9, color=C_GRAY, label="observed")
        ax.plot(t, h * 1e4, "-", color=C_RED, lw=1.2, label="forward model")
        ax.axhline(0, color=C_GRAY, lw=0.5, ls=":")
        ax.set_ylabel(r"$\Delta F_{\rm rel}$ ($10^{-4}$)", fontsize=7.6)
        ax.text(0.04, 0.07, f"$R^2$ = {r2:.2f}", transform=ax.transAxes, fontsize=7.2)
        ax.set_title(rec["sample_id"].replace("_", " "), fontsize=7.4)
        if i == 0:
            ax.legend(loc="upper left", fontsize=6.2, handlelength=1.2)
        pretty(ax)
        if i > 0:
            ax.set_yticklabels([])
        panel_label(ax, f"({chr(97 + i)})", x=-0.24, y=1.04, fontsize=7.6)

        ax2 = fig.add_subplot(gs[1, i])
        res = (o - h) * 1e4
        ax2.bar(t, res, color=C_BLUE, width=0.85, alpha=0.85)
        ax2.axhline(0, color="k", lw=0.5)
        ax2.set_xlabel("Frame index", fontsize=7.6)
        ax2.set_ylabel("Residual", fontsize=7.6)
        ax2.set_ylim(-3.2, 3.2)
        pretty(ax2)
    fig.text(0.5, 0.955,
             r"Top: observed light curve and PINN forward fit; bottom: residuals"
             r" (10th / 50th / 90th percentile of $R^2$)",
             ha="center", fontsize=8.0)
    save(fig, os.path.join(OUT, "fig05_fits.png"))


# ------------------------------------------------------------------ Fig. 6
def fig6_identify():
    fig = plt.figure(figsize=(6.0, 2.8))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.0, 1.0], wspace=0.36,
                  left=0.075, right=0.985, top=0.83, bottom=0.18)

    ax = fig.add_subplot(gs[0, 0])
    mu = np.linspace(0.05, 1.0, 400)
    phi = 1 - (1 - mu) ** 1.9152
    alpha = 0.3251
    for frac in (0.2, 0.5, 1.0, 2.0):
        a = frac * 1e-3 / (alpha * phi)
        ax.plot(mu, a, lw=1.2, color=C_BLUE,
                alpha=0.45 + 0.15 * np.log10(frac * 5 + 1))
    ax.set_yscale("log")
    ax.set_xlabel(r"Projection cosine $\mu$", fontsize=8)
    ax.set_ylabel(r"Required area $A/A_\odot$", fontsize=8)
    ax.set_title("Area–position degeneracy", fontsize=8.4)
    ax.text(0.05, 0.90, "iso-$\\Delta F$ contours\nspan one decade",
            transform=ax.transAxes, fontsize=6.8, va="top", linespacing=1.6)
    ax.text(0.58, 0.17, r"$\Delta F$ increases $\rightarrow$", transform=ax.transAxes,
            fontsize=6.6, color=C_RED, rotation=-30)
    pretty(ax)
    panel_label(ax, "(a)", x=-0.32, y=1.04, fontsize=8)

    ax = fig.add_subplot(gs[0, 1])
    labs = ["Longitude", "Latitude", "Area"]
    vals = [82.1, 143.1, 21.7]
    ax.barh(labs, vals, color=[C_RED, C_RED, C_BLUE], height=0.56)
    for i, v in enumerate(vals):
        ax.text(v + 4, i, f"±{v:.1f}" + ("°" if i < 2 else "%"), va="center",
                fontsize=7)
    ax.set_xlim(0, 205)
    ax.set_xlabel(r"Fisher 1$\sigma$ bound", fontsize=8)
    ax.set_title("Identifiability (379 windows)", fontsize=8.2)
    ax.invert_yaxis()
    pretty(ax)
    panel_label(ax, "(b)", x=-0.38, y=1.04, fontsize=8)

    ax = fig.add_subplot(gs[0, 2])
    names = ["const", "linear", "power", "sat", "quad"]
    train = [np.nan, np.nan, np.nan, 0.9049, np.nan]
    test = [0.7466, 0.7374, 0.7384, 0.7411, 0.7390]
    x = np.arange(len(names))
    ax.bar(x - 0.19, [0 if np.isnan(v) else v for v in train], 0.36,
           color=C_BLUE, label="train block")
    ax.bar(x + 0.19, test, 0.36, color=C_ORANGE, label="test block")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6.6, rotation=32, ha="right")
    ax.set_ylim(0.60, 1.0)
    ax.set_ylabel("$R^2$", fontsize=8)
    ax.set_title(r"Choice of $\Phi(\mu)$ form", fontsize=8.4)
    ax.legend(loc="upper left", fontsize=6.2, handlelength=1.1)
    ax.annotate("adopted", xy=(3, 0.905), xytext=(0.70, 0.965), fontsize=6.6,
                arrowprops=dict(arrowstyle="->", lw=0.7, color=C_GRAY))
    pretty(ax)
    panel_label(ax, "(c)", x=-0.32, y=1.04, fontsize=8)

    save(fig, os.path.join(OUT, "fig06_identify.png"))


# ------------------------------------------------------------------ Fig. 7
def fig7_accuracy():
    fig, axes = plt.subplots(1, 3, figsize=(6.0, 2.4))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.18, wspace=0.38)
    cols = [C_BLUE, C_ORANGE]

    def paired(ax, vals, ylabel, title, ylim=None, ref=None, ref_label=None,
               fmt="{:.3f}"):
        ax.bar(["train", "test"], vals, color=cols, width=0.55)
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02 if ylim and ylim[1] < 2 else v + 0.03 * max(vals),
                    fmt.format(v), ha="center", va="bottom", fontsize=7)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(title, fontsize=8.4)
        if ylim:
            ax.set_ylim(*ylim)
        if ref is not None:
            ax.axhline(ref, color=C_RED, ls="--", lw=0.9)
            ax.text(0.98, ref, ref_label, transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=6.2, color=C_RED)
        pretty(ax)

    paired(axes[0], [0.8669, 0.4892], "$R^2$", "Light-curve fit", (0, 1.05))
    paired(axes[1], [0.837, 0.946], "Relative error", "Area inversion", (0, 1.16),
           ref=0.053, ref_label="noise floor")
    paired(axes[2], [61.65, 57.31], "Median error (°)", "Position inversion",
           (0, 104), ref=90, ref_label="random guess", fmt="{:.1f}")
    for i, ax in enumerate(axes):
        panel_label(ax, f"({chr(97 + i)})", x=-0.34, y=1.05, fontsize=8)
    save(fig, os.path.join(OUT, "fig07_accuracy.png"))


# ------------------------------------------------------------------ Fig. 8
def fig8_count():
    st = json.load(open(os.path.join(ROOT, "report", "stats.json"), encoding="utf-8"))
    cm = np.array(st["confusion_vs_max"], float)
    fig = plt.figure(figsize=(6.0, 2.7))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1.22], wspace=0.50,
                  left=0.085, right=0.97, top=0.83, bottom=0.17)

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(np.log10(cm + 1), cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7.4,
                    color="w" if cm[i, j] > 60 else "k")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xlabel("Predicted groups", fontsize=8)
    ax.set_ylabel("True max groups", fontsize=8)
    ax.set_title("Confusion matrix (279 windows, log colour)", fontsize=8.0)
    panel_label(ax, "(a)", x=-0.26, y=1.04, fontsize=8)

    ax = fig.add_subplot(gs[0, 1])
    labs = ["Has-spot\nbinary", "Group count\n(peak frame)",
            "Constant-mode\nbaseline", "Miss rate"]
    vals = [st["has_spot_acc"], st["n_acc_vs_peak"], st["n_peak_mode_acc"],
            st["under_detect"]]
    cols = [C_GREEN, C_BLUE, C_GRAY, C_RED]
    ax.barh(labs, vals, color=cols, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 0.015, i, f"{v * 100:.1f}%", va="center", fontsize=7.2)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Fraction", fontsize=8)
    ax.set_title("Key metrics", fontsize=8.4)
    ax.invert_yaxis()
    pretty(ax)
    panel_label(ax, "(b)", x=-0.44, y=1.04, fontsize=8)
    save(fig, os.path.join(OUT, "fig08_count.png"))


if __name__ == "__main__":
    fig3_dataset()
    fig5_fits()
    fig6_identify()
    fig7_accuracy()
    fig8_count()
