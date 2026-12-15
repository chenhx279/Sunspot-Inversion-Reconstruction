"""`_penumbra_diag.py` 的绘图部分（拆分出来便于单独重画出图）。"""
import gc
import os
import sys
import warnings

warnings.filterwarnings("ignore")
PROJ = r"F:/project_2026"
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.path.join(PROJ, "recognition", "data_validation")
RAW_ROOT = r"f:\DATA\2020.1.1(5a)@12h"

UMB_COLOR = "#3fa9ff"
PEN_COLOR = "#ff8c1a"


def _umb_pen_labels(cfg):
    return (r"本影  $\Delta I/I_0$ < %.2f" % cfg.UMBRA_DELTA,
            r"半影  %.2f ≤ $\Delta I/I_0$ < %.2f"
            % (cfg.UMBRA_DELTA, cfg.PENUMBRA_DELTA))


def _plot_grid(crops, cfg):
    """20 帧分割网格（蓝=本影，橙=半影）。"""
    if not crops:
        print("[skip] 无裁剪数据，跳过网格图")
        return
    n = len(crops)
    ncol = 5 if n >= 5 else n
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.8 * ncol, 3.9 * nrow),
                             squeeze=False)
    for k in range(nrow * ncol):
        ax = axes.flat[k]
        if k >= n:
            ax.axis("off")
            continue
        c = crops[k]
        ax.imshow(np.clip(c["rel"], -0.60, 0.05), cmap="gray", origin="lower",
                  vmin=-0.60, vmax=0.05)
        if c["umb"].any():
            ax.contour(c["umb"], [0.5], colors=UMB_COLOR, linewidths=0.9)
        if c["pen"].any():
            ax.contour(c["pen"], [0.5], colors=PEN_COLOR, linewidths=0.9)
        ratio = c["pen_msh"] / c["umb_msh"] if c["umb_msh"] > 0 else float("nan")
        ax.set_title("%s   pen/umb=%.2f\n本影 %.0f / 半影 %.0f MSH"
                     % (c["ts"][:8], ratio, c["umb_msh"], c["pen_msh"]),
                     fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])

    lu, lp = _umb_pen_labels(cfg)
    leg = [Line2D([], [], color=UMB_COLOR, lw=1.8, label=lu),
           Line2D([], [], color=PEN_COLOR, lw=1.8, label=lp)]
    fig.legend(handles=leg, loc="lower center", ncol=2, fontsize=11,
               frameon=False)
    fig.suptitle("%d 个 Sora 帧（4096 原始像素）黑子分割结果" % n, fontsize=13)
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    out = os.path.join(OUT_DIR, "penumbra_diag_20samples.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.basename(out))


def _plot_stats(df, pool, cfg):
    """4 幅统计诊断图。"""
    d = df[df.umb > 0].copy()
    d["ratio"] = d.pen / d.umb

    e = np.arange(-0.80, 0.0001, 0.005)
    h, _ = np.histogram(pool, bins=e)
    centers = (e[:-1] + e[1:]) / 2
    cum = np.cumsum(h)

    def cnt(t):
        return cum[min(np.searchsorted(centers, t), len(cum) - 1)]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    ax = axes[0, 0]
    ax.semilogy(centers, np.maximum(h, 1), color="k", lw=1.0)
    ax.axvline(cfg.UMBRA_DELTA, color=UMB_COLOR, ls="--", lw=2,
               label="当前本影阈值 %+.2f" % cfg.UMBRA_DELTA)
    ax.axvline(cfg.PENUMBRA_DELTA, color=PEN_COLOR, ls=":", lw=2,
               label="当前半影阈值 %+.2f" % cfg.PENUMBRA_DELTA)
    ax.axvline(-0.45, color=UMB_COLOR, ls="-", lw=1.2, alpha=.5,
               label="文献本影界 −0.45")
    ax.axvline(-0.10, color=PEN_COLOR, ls="-", lw=1.2, alpha=.5,
               label="文献半影外缘 −0.10")
    ax.set_xlabel(r"$\Delta I/I_0$")
    ax.set_ylabel("像素数（全部样本合计）")
    ax.set_title("(a) 暗区光度分布：阈值落在分布的哪里")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)

    ax = axes[0, 1]
    ax.hist(d.ratio.clip(0, 8), bins=np.arange(0, 8.2, 0.25),
            color="#7f7f7f", edgecolor="k")
    ax.axvspan(3, 5, color="g", alpha=.15, label="文献典型 3~5")
    ax.axvline(1, color="r", ls="--", lw=1.5, label="pen=umb")
    ax.axvline(d.ratio.median(), color="b", ls="-", lw=2,
               label="实测中位 %.2f" % d.ratio.median())
    ax.set_xlabel("半影 / 本影 面积比")
    ax.set_ylabel("群数")
    ax.set_title("(b) %d 个群的 半影/本影 比值" % len(d))
    ax.legend(fontsize=9)
    ax.grid(alpha=.3)

    ax = axes[1, 0]
    ts = np.arange(cfg.UMBRA_DELTA, -0.055, 0.005)
    u0 = cnt(cfg.UMBRA_DELTA)
    pen = np.array([cnt(t) - u0 for t in ts])
    ax.plot(ts, pen / max(pen.max(), 1.0), "o-", color=PEN_COLOR, ms=3,
            label="半影面积（归一化）")
    for t, lab in [(cfg.PENUMBRA_DELTA, "当前"), (-0.10, "外缘"), (-0.20, "更严")]:
        if t < ts[0] or t > ts[-1]:
            continue
        ax.axvline(t, ls=":", color="b", alpha=.5)
        ax.annotate(lab, (t, 0.5), rotation=90, fontsize=8, ha="right",
                    color="b")
    ax.set_xlabel("PENUMBRA_DELTA")
    ax.set_ylabel("相对面积")
    ax.set_title("(c) 半影面积对阈值的敏感性")
    ax.grid(alpha=.3)
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    ax.loglog(d.umb, d.pen, "o", ms=5, alpha=.7, color="#4a6fa5")
    lo, hi = d.umb.min() * .7, d.umb.max() * 1.4
    for k, col, lab in [(1, "r", "1:1"), (3, "g", "1:3"), (5, "darkgreen", "1:5")]:
        ax.plot([lo, hi], [lo * k, hi * k], ls="--", lw=1.2, color=col, label=lab)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("本影面积 (MSH)")
    ax.set_ylabel("半影面积 (MSH)")
    ax.set_title("(d) 本影 vs 半影")
    ax.legend(fontsize=9)
    ax.grid(alpha=.3, which="both")

    fig.suptitle("%d 帧 / %d 群 半影面积诊断（阈值 %.2f / %.2f）"
                 % (len(df["sample"].unique()), len(d),
                    cfg.UMBRA_DELTA, cfg.PENUMBRA_DELTA), fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(OUT_DIR, "penumbra_diag_stats.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.basename(out))


def _plot_thresholds(cfg):
    """同一黑子在 4 组双阈值下的对比图。"""
    from astropy.io import fits
    from dataclasses import replace
    from recognition import sunspot_detect, sunspot_group

    ts = "20241004_120000"
    p = None
    for dirpath, _dn, filenames in os.walk(RAW_ROOT):
        for fn in filenames:
            if fn.endswith(".fits") and ts in fn:
                p = os.path.join(dirpath, fn)
                break
        if p:
            break
    if not p:
        print("[skip] 找不到 %s 的 4096 帧，跳过阈值对比图" % ts)
        return

    with fits.open(p) as h:
        hdr = h[1].header.copy()
        data = np.asarray(h[1].data, dtype=np.float32)
    base = cfg
    combos = [(base.UMBRA_DELTA, base.PENUMBRA_DELTA),
              (-0.30, -0.15), (-0.45, -0.12), (-0.40, -0.10)]

    fig, axes = plt.subplots(2, 2, figsize=(13, 12))
    for ax, (u, pn) in zip(axes.flat, combos):
        c = replace(base, UMBRA_DELTA=u, PENUMBRA_DELTA=pn)
        seg = sunspot_detect.detect(hdr, data, c)
        recs, glab, _ = sunspot_group.analyze(hdr, data, seg, c)
        if not recs:
            ax.axis("off")
            continue
        best = max(recs, key=lambda z: z["area_spot_msh"])
        cx, cy = int(round(best["x_pix"])), int(round(best["y_pix"]))
        H = 260
        y0, y1 = max(0, cy - H), min(data.shape[0], cy + H)
        x0, x1 = max(0, cx - H), min(data.shape[1], cx + H)
        rel = seg["rel"][y0:y1, x0:x1]
        um = seg["umbra"][y0:y1, x0:x1]
        pe = seg["penumbra"][y0:y1, x0:x1]
        ax.imshow(np.clip(rel, -0.60, 0.05), cmap="gray", origin="lower",
                  vmin=-0.60, vmax=0.05)
        if um.any():
            ax.contour(um, [0.5], colors=UMB_COLOR, linewidths=1.3)
        if pe.any():
            ax.contour(pe, [0.5], colors=PEN_COLOR, linewidths=1.3)
        r = best["area_penumbra_msh"] / best["area_umbra_msh"] if best["area_umbra_msh"] > 0 else float("nan")
        tag = "  ← 当前" if (abs(u - base.UMBRA_DELTA) < 1e-9
                            and abs(pn - base.PENUMBRA_DELTA) < 1e-9) else ""
        ax.set_title("本影<%.2f  半影<%.2f%s\n本影 %.0f / 半影 %.0f MSH  比值 %.2f"
                     % (u, pn, tag, best["area_umbra_msh"],
                        best["area_penumbra_msh"], r), fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        print("  %.2f/%.2f -> umb=%.0f pen=%.0f ratio=%.2f"
              % (u, pn, best["area_umbra_msh"], best["area_penumbra_msh"], r),
              flush=True)
        del seg, recs, glab
        gc.collect()

    lu, lp = _umb_pen_labels(cfg)
    leg = [Line2D([], [], color=UMB_COLOR, lw=2, label="本影轮廓"),
           Line2D([], [], color=PEN_COLOR, lw=2, label="半影轮廓")]
    fig.legend(handles=leg, loc="lower center", ncol=2, fontsize=12,
               frameon=False)
    fig.suptitle("同一黑子（%s）在不同双阈值下的分割" % ts[:8], fontsize=13)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    out = os.path.join(OUT_DIR, "penumbra_diag_thresholds.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.basename(out))
