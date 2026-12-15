# -*- coding: utf-8 -*-
"""
d2 真值与 N 判定的可视化
=========================
三张图，对应本轮 d2 + recognition 真值工作的三个关键论点：

  fig_d2_truth_check.png    真值可信吗？
      跨活动周相位抽帧，把 recognition 检出的黑子群画在 ΔI/I0 图上。
      看的是：峰年群多、极小期群少/无、位置贴着实暗区。

  fig_d2_n_accuracy.png     哪个配置最好？
      按 segment（=活动周相位）比较三种配置的 N 准确率与「要不要画黑子」。
      数据来自 `eval_d2.py --save-pred` 落盘的逐窗预测，不重算。

  fig_d2_activity_bands.png 活动自适应分档的依据
      amp = p99(y) − p1(y) 对真值 N 的散点 + 2.5e-4 分界线 + 边缘分布。
      看的是：低 amp 区真值 N 基本 ≤2，高 amp 区可达 9——这就是分档理由。

用法
----
    python spot_count/plot_d2_results.py
    python spot_count/plot_d2_results.py --pred a.json b.json c.json
    python spot_count/plot_d2_results.py --skip-truth     # 不出真值核查图（省 30s）

字体
----
Windows 控制台与 matplotlib 默认字体都没有 CJK 字形，必须显式给回退链，
否则中文标题全变方框。见 MONO_FAMILY / SANS_FAMILY。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, _ROOT)

OUT = os.path.join(_HERE, "out")
TRUTH = os.path.join(_HERE, "d2_truth")
PRED = os.path.join(OUT, "pred")
RAW = os.path.join(_ROOT, "solar_lightcurve_dataset_2", "01_raw_fits")

# 中文字形回退链（matplotlib ≥3.6 支持列表逐字回退）
SANS_FAMILY = ["Microsoft YaHei", "SimHei", "DengXian", "DejaVu Sans"]
MONO_FAMILY = ["DejaVu Sans Mono", "Microsoft YaHei", "SimHei"]

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = SANS_FAMILY
plt.rcParams["axes.unicode_minus"] = False

#: 各 segment 的活动周相位标签（用于图例/标题）
SEG_LABEL = {
    "01_data": "01_data\n2013 峰年",
    "02_data": "02_data\n2016–18 下降",
    "03_data": "03_data\n2019–21 极小",
    "04_data": "04_data\n2022–24 上升",
    "05_data": "05_data\n2025–26 峰年",
}
SEG_ORDER = ["01_data", "02_data", "03_data", "04_data", "05_data"]

#: 配置显示名（越靠后越"新"）
CFG_STYLE = {
    "d2p/adapt/lam0": dict(label="d2p + 活动自适应 + λ=0", color="#c0392b"),
    "d2p/fixed3/lam10": dict(label="d2p + 固定 N_MAX=3 + λ=10", color="#2980b9"),
    "d2/fixed3/lam10": dict(label="d2 (z-score) + 固定 N_MAX=3 + λ=10",
                            color="#7f8c8d"),
}


# ======================================================================
# 图 1：真值核查
# ======================================================================
def plot_truth_check(path, n_per_row=4, seed=0):
    """
    每个相位抽若干帧，画 ΔI/I0 图 + recognition 检出的群。

    直接用 **4096 原生 FITS** 重算，不经 512 降采样图 —— 避免坐标映射
    （裁切+缩放）引入的偏差，图画出来的位置就是真值表里的位置。
    """
    from recognition import config as rcfg, load_data, sunspot_detect, sunspot_group

    # 从真值表里按相位挑「有代表性的帧」：优先群数多（看得清）+ 面积大
    frames = pd.concat(
        [pd.read_csv(p, encoding="utf-8-sig")
         for p in sorted(glob.glob(os.path.join(TRUTH, "frames_*.csv")))],
        ignore_index=True)
    rng = np.random.default_rng(seed)

    picks = []
    for seg in ("01_data", "03_data", "04_data"):
        sub = frames[frames["segment"] == seg].copy()
        if sub.empty:
            continue
        sub = sub[sub["n_groups"] > 0] if (sub["n_groups"] > 0).any() else sub
        # 高分区抽几个，保证活动区清楚
        sub = sub.sort_values("area_spot_msh_total", ascending=False)
        head = sub.head(max(n_per_row * 3, 12))
        idx = rng.choice(len(head), size=min(n_per_row, len(head)), replace=False)
        picks += [(seg, head.iloc[i]) for i in idx]

    if not picks:
        print("  [跳过] 没有可用的真值帧")
        return None

    nrow = len(set(s for s, _ in picks))
    ncol = int(np.ceil(len(picks) / nrow))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 3.3 * nrow))
    axes = np.atleast_2d(axes)
    if nrow == 1:
        axes = axes.reshape(1, -1)

    step = 0
    for k, (seg, row) in enumerate(picks):
        r, c = divmod(k, ncol)
        ax = axes[r][c]
        ax.set_axis_off()

        # 文件名里的序号（.1./.3. 等）与真值表 t_rec 无关，用日期+segment 定位
        date = row["date"]
        pat = os.path.join(RAW, seg, f"hmi.Ic_noLimbDark_720s.{date.replace('-', '')}_000000_TAI.*.continuum.fits")
        cand = glob.glob(pat)
        if not cand:
            ax.text(0.5, 0.5, f"缺 FITS\n{date}", ha="center", va="center",
                    fontsize=8)
            continue

        try:
            d = load_data.load_with_mask(cand[0])
            segm = sunspot_detect.detect(d["header"], d["data"], rcfg)
            recs, glab, ng = sunspot_group.analyze(
                d["header"], d["data"], segm, rcfg)
        except Exception as e:                                   # noqa: BLE001
            ax.text(0.5, 0.5, f"失败\n{type(e).__name__}", ha="center",
                    va="center", fontsize=8)
            continue

        rel = segm.get("rel")
        step = max(1, int(np.ceil(d["data"].shape[0] / 480.0)))
        img = np.nan_to_num((rel if rel is not None else d["data"])[::step, ::step],
                            nan=-0.6)
        ax.imshow(img, cmap="gray", vmin=-0.6, vmax=0.25, origin="lower")

        n = int(glab.max())
        cols = [plt.cm.tab10(i % 10) for i in range(max(n, 1))]
        for rec in recs:
            gid = int(rec["group_id"])
            col = cols[(gid - 1) % len(cols)]
            x, y = rec["x_pix"] / step, rec["y_pix"] / step
            ax.plot(x, y, "+", color=col, ms=9, mew=1.8)
            ax.annotate(f"G{gid}", (x, y), color=col, fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
        lab = SEG_LABEL.get(seg, seg).splitlines()
        ax.set_title(
            f"{lab[0]}  {lab[1] if len(lab) > 1 else ''}  {date}\n"
            f"n_groups={n}   ΣA={row['area_spot_msh_total']:.0f} MSH",
            fontsize=7.5)
        ax.set_axis_on()
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#888888")
            sp.set_linewidth(0.6)

    # 清掉多余的子图
    for k in range(len(picks), nrow * ncol):
        r, c = divmod(k, ncol)
        axes[r][c].set_axis_off()

    fig.suptitle(
        "d2 真值核查：recognition 在 4096 原生 FITS 上检出的黑子群"
        "（ΔI/I₀ 显示，+ 为群质心）", fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=115, bbox_inches="tight")
    plt.close(fig)
    return path


# ======================================================================
# 图 2：配置 × 相位 的准确率对比
# ======================================================================
def _acc(rows, key="n_pred"):
    if not rows:
        return np.nan
    return float(np.mean([r[key] == r["n_true"] for r in rows]))


def plot_n_accuracy(path, pred_files):
    """按 segment 比较各配置的 N 准确率与「要不要画黑子」。"""
    cfgs = []
    for p in pred_files:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        cfgs.append(d)
    if not cfgs:
        print("  [跳过] 没有预测文件")
        return None

    # 各配置的可用窗集不同（d2p 要求活动周基线可定义，比 z-score 少 533 窗）。
    # 直接比会不公平，故取**交集**，并在标题注明。
    common = set(r["sample_id"] for r in cfgs[0]["rows"])
    for c in cfgs[1:]:
        common &= {r["sample_id"] for r in c["rows"]}
    n_raw = [len(c["rows"]) for c in cfgs]
    for c in cfgs:
        c["rows"] = [r for r in c["rows"] if r["sample_id"] in common]
    matched = len(common) < min(n_raw)
    if matched:
        print(f"  取交集 {len(common)} 窗（原始 {n_raw}）")

    segs = [s for s in SEG_ORDER if any(
        r["seg"] == s for c in cfgs for r in c["rows"])]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    x = np.arange(len(segs))
    w = 0.8 / max(len(cfgs), 1)

    for ax, metric, title in (
            (axes[0], "n_pred", "N 精确命中率（真值 = 活动最强帧群数）"),
            (axes[1], None, "「要不要画黑子」准确率（N>0 与否）")):
        for i, c in enumerate(cfgs):
            vals, ns = [], []
            for s in segs:
                sub = [r for r in c["rows"] if r["seg"] == s]
                ns.append(len(sub))
                if metric:
                    vals.append(_acc(sub) if sub else np.nan)
                else:
                    vals.append(float(np.mean(
                        [(r["n_pred"] > 0) == (r["has_spot"]) for r in sub]))
                        if sub else np.nan)
            st = CFG_STYLE.get(c["tag"], dict(label=c["tag"], color=None))
            ax.bar(x + (i - (len(cfgs) - 1) / 2) * w, vals, w,
                   label=st["label"], color=st["color"],
                   edgecolor="white", linewidth=0.6)
        ax.set_xticks(x)
        # 在 x 轴标签里标出每个相位的窗数（交集后各配置相同）
        cnt = {s: len([r for r in cfgs[0]["rows"] if r["seg"] == s]) for s in segs}
        ax.set_xticklabels([f"{SEG_LABEL.get(s, s)}\nn={cnt[s]}" for s in segs],
                           fontsize=7.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("准确率")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3, linestyle=":")
        ax.legend(fontsize=7.5, loc="upper left")

    # 在左图标出「可辨识窗」的参考水平线
    best = cfgs[-1]
    ida = [r for r in best["rows"] if r.get("identifiable")]
    if ida:
        axes[0].axhline(_acc(ida), color="#27ae60", ls="--", lw=1.2,
                        label=f"可辨识窗参考 {_acc(ida):.1%}")
        axes[0].legend(fontsize=7.5, loc="upper left")

    note = (f"（窗集取交集 n={len(common)}）"
            if matched else "（全部可用窗）")
    fig.suptitle(
        "d2 + recognition 真值：三种配置按活动周相位对比 " + note + "\n"
        "高活动期 N_MAX=3 结构性不可能命中（真值 n 达 9–12），见 §11 可辨识性",
        fontsize=10, y=1.06)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# ======================================================================
# 图 3：活动自适应分档的依据
# ======================================================================
def plot_activity_bands(path, pred_file):
    """amp vs 真值 N 散点 + 分档边界 + 边缘分布。"""
    with open(pred_file, encoding="utf-8") as f:
        d = json.load(f)
    rows = d["rows"]
    if not rows:
        print("  [跳过] 预测为空")
        return None

    amp = np.array([r["amp"] for r in rows], float)
    n = np.array([r["n_true"] for r in rows], int)
    seg = np.array([r["seg"] for r in rows])

    import config
    bands = list(config.ACT_BANDS)
    bound = bands[0][0]

    fig = plt.figure(figsize=(12.5, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=(4, 1.05), height_ratios=(1, 4),
                          hspace=0.05, wspace=0.05)
    ax = fig.add_subplot(gs[1, 0])
    axh = fig.add_subplot(gs[0, 0], sharex=ax)
    axr = fig.add_subplot(gs[1, 1], sharey=ax)

    good = amp > 0
    cmap = plt.cm.get_cmap("tab10")
    for i, s in enumerate(SEG_ORDER):
        m = good & (seg == s)
        if not m.any():
            continue
        ax.scatter(amp[m], n[m] + np.random.default_rng(0).uniform(-0.18, 0.18, m.sum()),
                   s=12, alpha=0.55, color=cmap(i % 10),
                   label=SEG_LABEL.get(s, s).replace("\n", " "), linewidths=0)
    ax.axvline(bound, color="#c0392b", ls="--", lw=1.6)
    ax.set_xscale("log")
    ax.set_xlabel("活动代理量 amp = p99(y) − p1(y)   （纯输入，推理时可得）", fontsize=9)
    ax.set_ylabel("真值 N（活动最强帧群数）", fontsize=9)
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(fontsize=8, loc="upper left", ncol=2)

    ymax = max(n.max(), 3)
    ax.annotate(f"分界 {bound:.1e}\n左侧 83.9% 的窗 N≤2 → N_MAX=2\n"
                f"右侧峰年期 → N_MAX=3 只是下界",
                xy=(bound, ymax * 0.62), xytext=(bound * 0.10, ymax * 0.80),
                fontsize=8, color="#c0392b",
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.1))

    # 上边缘：amp 分布（按是否可辨识分色）
    bins = np.logspace(np.log10(max(amp[good].min(), 1e-6)),
                       np.log10(amp[good].max()), 45)
    axh.hist([amp[good & (amp <= bound)], amp[good & (amp > bound)]], bins=bins,
             stacked=True, color=["#27ae60", "#95a5a6"], linewidth=0)
    axh.set_ylabel("窗数", fontsize=8)
    axh.tick_params(labelbottom=False, labelsize=8)
    axh.axvline(bound, color="#c0392b", ls="--", lw=1.6)
    axh.text(bound * 0.95, axh.get_ylim()[1] * 0.72,
             f"可辨识 {int((good & (amp <= bound)).sum())}",
             ha="right", fontsize=8, color="#27ae60")
    axh.text(bound * 1.05, axh.get_ylim()[1] * 0.72,
             f"仅下界 {int((good & (amp > bound)).sum())}",
             ha="left", fontsize=8, color="#7f8c8d")

    # 右边缘：真值 N 分布
    nn = np.arange(0, ymax + 1)
    cnt = [int((n == v).sum()) for v in nn]
    axr.barh(nn, cnt, height=0.8, color="#34495e", alpha=0.75)
    axr.set_xlabel("窗数", fontsize=8)
    axr.tick_params(labelleft=False, labelsize=8)
    axr.set_ylim(ax.get_ylim())

    fig.suptitle("活动自适应 N_MAX 的依据：amp 与真值 N 的关系"
                 "（d2p profile，2507 窗）", fontsize=11, y=0.99)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# ======================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="*", default=None,
                    help="预测 JSON（默认取 out/pred/*.json）")
    ap.add_argument("--skip-truth", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    files = a.pred or sorted(glob.glob(os.path.join(PRED, "*.json")))
    # 让「新配置」排在最后（图例顺序与图 2 的 legend 参考线依赖它）
    files = sorted(files, key=lambda p: (
        list(CFG_STYLE).index(json.load(open(p, encoding="utf-8"))["tag"])
        if json.load(open(p, encoding="utf-8"))["tag"] in CFG_STYLE else 99))

    if not a.skip_truth:
        p = plot_truth_check(os.path.join(OUT, "fig_d2_truth_check.png"),
                             seed=a.seed)
        if p:
            print("已写", os.path.basename(p))

    if files:
        p = plot_n_accuracy(os.path.join(OUT, "fig_d2_n_accuracy.png"), files)
        if p:
            print("已写", os.path.basename(p))

        # 分档图用「活动自适应」那份（它的 amp 覆盖面最广）
        tgt = files[-1]
        for f in files:
            if "adapt" in json.load(open(f, encoding="utf-8"))["tag"]:
                tgt = f
                break
        p = plot_activity_bands(os.path.join(OUT, "fig_d2_activity_bands.png"), tgt)
        if p:
            print("已写", os.path.basename(p))
    else:
        print("没有预测文件，跳过图 2/3。先跑：")
        print("  python spot_count/eval_d2.py --profile d2p --split both "
              "--tag d2p/adapt/lam0 --save-pred spot_count/out/pred/d2p_adapt_lam0.json")


if __name__ == "__main__":
    main()
