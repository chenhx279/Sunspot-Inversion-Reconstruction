# -*- coding: utf-8 -*-
"""
把 run_compare.py 的结果画成对比图，输出到本目录。

生成
----
    fig1_count_compare.png      逐日黑子群数：recognition vs NOAA/USAF-MWL
    fig2_position_compare.png   位置对比：角距分布 + Δlon/Δlat（两个真值源）
    fig3_area_compare.png       群面积对比：1:1 散点 + 比值分布 + 总面积逐日
    fig4_per_segment.png        分活动周相位的系统偏差（与 HMI SHARP 位置对拍）
    fig5_overview.png           一页总览（四联图，适合直接放进汇报）
"""

import os
import json

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "compare_summary.json")
F_PU = os.path.join(HERE, "matched_pairs_usaf.csv")
F_PS = os.path.join(HERE, "matched_pairs_sharp.csv")
F_DU = os.path.join(HERE, "compare_per_day_usaf.csv")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.dpi"] = 160
plt.rcParams["savefig.bbox"] = "tight"

C_REC = "#c0392b"
C_TRU = "#2471a3"
C_OK = "#1e8449"
GREY = "0.45"

SEG_LABEL = {1: "SC24 峰 2013", 2: "SC24 降 2016", 3: "SC24 谷 2019",
             4: "SC25 升 2023", 5: "SC25 峰 2026"}


def _load():
    with open(OUT_JSON, encoding="utf-8") as f:
        summ = json.load(f)
    df_pu = pd.read_csv(F_PU) if os.path.exists(F_PU) else pd.DataFrame()
    df_ps = pd.read_csv(F_PS) if os.path.exists(F_PS) else pd.DataFrame()
    df_du = pd.read_csv(F_DU) if os.path.exists(F_DU) else pd.DataFrame()
    return summ, df_pu, df_ps, df_du


def _stat_note(ax, text, loc="upper left", fontsize=8.5):
    left = "left" in loc
    top = "upper" in loc
    ax.text(0.03 if left else 0.97, 0.97 if top else 0.03, text,
            transform=ax.transAxes, va="top" if top else "bottom",
            ha="left" if left else "right", fontsize=fontsize,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#b0b0b0", alpha=0.9))


def _one_to_one(ax, lim, bands=True, label1to1="1:1"):
    ax.plot(lim, lim, "--", color=GREY, lw=1, label=label1to1)
    if bands:
        ax.plot(lim, [2 * v for v in lim], ":", color=GREY, lw=1, label="2:1")
        ax.plot(lim, [0.5 * v for v in lim], ":", color=GREY, lw=1, label="1:2")


# ---------------------------------------------------------------- fig 1
def fig_count(summ, df_du):
    if not len(df_du):
        return
    stats = summ["stats"]["usaf_mwl"]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))

    a = ax[0]
    lim = max(df_du["n_rec"].max(), df_du["n_tru"].max()) + 1
    _one_to_one(a, [0, lim], bands=False)
    a.scatter(df_du["n_tru"], df_du["n_rec"], s=42, c=C_REC, alpha=0.75,
              edgecolor="k", linewidth=0.4, zorder=3)
    a.set_xlabel("NOAA/USAF-MWL 目视群数（≥20 MSH）")
    a.set_ylabel("recognition 群数（≥20 MSH）")
    a.set_title(f"逐日黑子群数（{stats['n_days']} 天）")
    a.set_xlim(-0.5, lim)
    a.set_ylim(-0.5, lim)
    a.grid(alpha=0.3)
    a.legend(loc="lower right", fontsize=8)
    _stat_note(a, f"合计 {stats['n_rec']} vs {stats['n_tru']}"
                  f"（比值 {stats['count_ratio']:.2f}）\n"
                  f"匹配 {stats['n_matched']}\n"
                  f"漏检 {stats['n_missed']} / 多检 {stats['n_extra']}")

    b = ax[1]
    cats = ["匹配", "漏检", "多检"]
    vals = [stats["n_matched"], stats["n_missed"], stats["n_extra"]]
    bars = b.bar(cats, vals, color=[C_OK, C_TRU, C_REC], alpha=0.85,
                 edgecolor="k", lw=0.4)
    for r, v in zip(bars, vals):
        if v:
            b.text(r.get_x() + r.get_width() / 2, v + max(vals) * 0.02, str(v),
                   ha="center", fontsize=9.5)
    b.set_ylabel("群数")
    b.set_title("一对一匹配结果（角距 ≤ %.0f°）" % summ["params"]["match_radius_deg"])
    b.grid(axis="y", alpha=0.3)
    if sum(vals):
        pct = 100.0 * vals[0] / max(1, sum(vals))
        recall = 100.0 * stats["n_matched"] / max(1, stats["n_tru"])
        _stat_note(b, f"匹配率 {pct:.1f}%\n按真值群数归一召回率 {recall:.1f}%")

    fig.suptitle("图 1  黑子群计数：recognition vs NOAA/USAF-MWL 目视观测",
                 fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig1_count_compare.png"))
    plt.close(fig)


# ---------------------------------------------------------------- fig 2
def fig_position(summ, df_pu, df_ps):
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.3))

    a = ax[0]
    for df, lab, c in ((df_pu, "vs USAF-MWL 目视", C_TRU),
                       (df_ps, "vs HMI SHARP", C_REC)):
        if len(df):
            a.hist(df["dsep_deg"], bins=np.arange(0, 16, 0.75), alpha=0.6,
                   label=f"{lab} (n={len(df)})", color=c, edgecolor="k", lw=0.3)
    a.axvline(5, ls=":", color="0.4")
    a.set_xlabel("群心角距（度）")
    a.set_ylabel("群数")
    a.set_title("(a) 群心位置偏差")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    b = ax[1]
    for df, lab, c, mk in ((df_pu, "USAF-MWL", C_TRU, "o"),
                           (df_ps, "HMI SHARP", C_REC, "^")):
        if len(df):
            b.scatter(df["dlon"], df["dlat"], s=26, alpha=0.7, c=c, marker=mk,
                      edgecolor="k", lw=0.3, label=f"{lab} (n={len(df)})", zorder=3)
    b.axhline(0, color="0.5", lw=0.8)
    b.axvline(0, color="0.5", lw=0.8)
    for r in (5, 10):
        b.add_patch(plt.Circle((0, 0), r, fill=False, ls="--", lw=0.8, color="0.6"))
    b.set_xlabel("Δlon = 我们 − 真值（度）")
    b.set_ylabel("Δlat（度）")
    b.set_title("(b) Δlon / Δlat 分布")
    b.set_aspect("equal", adjustable="datalim")
    b.legend(fontsize=8, loc="upper right")
    b.grid(alpha=0.3)

    c = ax[2]
    both = pd.concat([df_pu, df_ps], ignore_index=True)
    if len(both) and "seg" in both:
        segs = sorted(both["seg"].dropna().unique())
        x = np.arange(len(segs))
        for k, (col, lab, colr) in enumerate((("dlon", "|Δlon|", "#8e44ad"),
                                              ("dlat", "|Δlat|", "#d35400"),
                                              ("dsep_deg", "角距", "#16a085"))):
            med = [np.median(np.abs(both[both["seg"] == s][col]))
                   if len(both[both["seg"] == s]) else np.nan for s in segs]
            c.bar(x + (k - 1) * 0.26, med, width=0.26, label=lab, color=colr,
                  alpha=0.85, edgecolor="k", lw=0.3)
        c.set_xticks(x)
        c.set_xticklabels([SEG_LABEL.get(int(s), str(s)) for s in segs],
                          rotation=20, fontsize=8)
        c.set_ylabel("中位偏差（度）")
        c.set_title("(c) 分活动周相位的系统偏差")
        c.legend(fontsize=8)
        c.grid(axis="y", alpha=0.3)

    fig.suptitle("图 2  黑子群位置：recognition vs 官方真值（Stonyhurst 经纬度）",
                 fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig2_position_compare.png"))
    plt.close(fig)


# ---------------------------------------------------------------- fig 3
def fig_area(summ, df_pu, df_du):
    if not len(df_pu):
        return
    stats = summ["stats"]["usaf_mwl"]
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.3))
    d = df_pu.dropna(subset=["tru_area", "rec_area_msh"])
    d = d[(d["tru_area"] > 0) & (d["rec_area_msh"] > 0)]

    a = ax[0]
    a.scatter(d["tru_area"], d["rec_area_msh"], s=40, c=C_REC, alpha=0.75,
              edgecolor="k", lw=0.4, zorder=3, label=f"n={len(d)} 群")
    lim = [8, max(d["tru_area"].max(), d["rec_area_msh"].max()) * 1.4]
    _one_to_one(a, lim)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_xlabel("USAF-MWL 目视面积（MSH）")
    a.set_ylabel("recognition 面积（MSH）")
    a.set_title("(a) 群面积 1:1 对比")
    a.legend(fontsize=7.5, loc="upper left")
    a.grid(alpha=0.3, which="both")

    b = ax[1]
    r = d["area_ratio"].dropna()
    b.hist(r, bins=np.logspace(np.log10(max(0.15, r.min())),
                               np.log10(min(6, r.max() * 1.1)), 28),
           color=C_REC, alpha=0.8, edgecolor="k", lw=0.3)
    b.axvline(1, color="0.3", ls="--", lw=1.2, label="1:1")
    b.axvline(r.median(), color="k", ls="-", lw=1.4, label=f"中位 {r.median():.2f}")
    b.axvspan(stats["area_ratio_p16"], stats["area_ratio_p84"], color="0.7",
              alpha=0.28, label="16–84 分位")
    b.set_xscale("log")
    b.set_xlabel("面积比 = recognition / 目视")
    b.set_ylabel("群数")
    b.set_title("(b) 面积比分布")
    b.legend(fontsize=7.5)
    b.grid(alpha=0.3, which="both")
    _stat_note(b, f"中位 {r.median():.2f}\n"
                  f"[{stats['area_ratio_p16']:.2f}, {stats['area_ratio_p84']:.2f}]\n"
                  f"中位相对误差 {stats['area_rel_err_median']*100:.0f}%",
               loc="upper right")

    c = ax[2]
    if len(df_du):
        c.scatter(df_du["area_tru_sum"], df_du["area_rec_sum"], s=42, c=C_TRU,
                  alpha=0.8, edgecolor="k", lw=0.4, zorder=3)
        lim2 = [8, max(df_du["area_tru_sum"].max(), df_du["area_rec_sum"].max()) * 1.4]
        _one_to_one(c, lim2, bands=False)
        c.set_xscale("log")
        c.set_yscale("log")
        c.set_xlim(lim2)
        c.set_ylim(lim2)
        c.set_xlabel("USAF-MWL 日总面积（MSH）")
        c.set_ylabel("recognition 日总面积（MSH）")
        c.set_title("(c) 逐日总面积（整帧求和）")
        c.grid(alpha=0.3, which="both")
        _stat_note(c, f"中位比值 {stats['day_area_ratio_median']:.2f}\n"
                      f"n={len(df_du)} 天")

    fig.suptitle("图 3  黑子面积：recognition vs NOAA/USAF-MWL 目视面积", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig3_area_compare.png"))
    plt.close(fig)


# ---------------------------------------------------------------- fig 4
def fig_per_seg(summ, df_ps):
    if not len(df_ps):
        return
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    segs = sorted(df_ps["seg"].dropna().unique())
    x = np.arange(len(segs))

    a = ax[0]
    bp = [df_ps[df_ps["seg"] == s]["dsep_deg"].to_numpy() for s in segs]
    parts = a.violinplot(bp, positions=x, widths=0.7, showmedians=True)
    for pc in parts["bodies"]:
        pc.set_facecolor(C_REC)
        pc.set_alpha(0.55)
    for k in ("cmedians", "cbars", "cmins", "cmaxes"):
        if k in parts:
            parts[k].set_color("k")
            parts[k].set_linewidth(1)
    a.axhline(5, ls=":", color="0.4")
    a.set_xticks(x)
    a.set_xticklabels([f"{SEG_LABEL.get(int(s), s)}\n(n={int((df_ps['seg'] == s).sum())})"
                       for s in segs], fontsize=8)
    a.set_ylabel("群心角距（度）")
    a.set_title("(a) 与 HMI SHARP 的群心角距")
    a.set_ylim(bottom=0)
    a.grid(axis="y", alpha=0.3)

    b = ax[1]
    for s, c in zip(segs, plt.cm.viridis(np.linspace(0.1, 0.85, len(segs)))):
        d = df_ps[df_ps["seg"] == s]
        b.scatter(d["dlon"], d["dlat"], s=30, alpha=0.8, c=[c], edgecolor="k",
                  lw=0.3, label=SEG_LABEL.get(int(s), str(s)), zorder=3)
    b.axhline(0, color="0.5", lw=0.8)
    b.axvline(0, color="0.5", lw=0.8)
    for r in (5, 10):
        b.add_patch(plt.Circle((0, 0), r, fill=False, ls="--", lw=0.8, color="0.6"))
    b.set_xlabel("Δlon（度）")
    b.set_ylabel("Δlat（度）")
    b.set_title("(b) 各段 Δlon / Δlat")
    b.set_aspect("equal", adjustable="datalim")
    b.legend(fontsize=7.5, loc="upper right", ncol=2)
    b.grid(alpha=0.3)

    fig.suptitle("图 4  全时段（5 个活动周相位）位置一致性：vs SDO/HMI SHARP",
                 fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig4_per_segment.png"))
    plt.close(fig)


# ---------------------------------------------------------------- fig 5
def fig_overview(summ, df_pu, df_ps, df_du):
    fig, ax = plt.subplots(2, 2, figsize=(12.2, 9.0))

    a = ax[0, 0]
    if len(df_du):
        lim = max(df_du["n_rec"].max(), df_du["n_tru"].max()) + 1
        _one_to_one(a, [0, lim], bands=False)
        a.scatter(df_du["n_tru"], df_du["n_rec"], s=46, c=C_REC, alpha=0.75,
                  edgecolor="k", lw=0.4, zorder=3)
        a.set_xlabel("目视群数")
        a.set_ylabel("recognition 群数")
        a.set_title("(a) 逐日群数 vs NOAA/USAF-MWL", fontsize=10)
        s = summ["stats"]["usaf_mwl"]
        _stat_note(a, f"{s['n_days']} 天 / 我们 {s['n_rec']} 群 / 真值 {s['n_tru']} 群\n"
                      f"匹配 {s['n_matched']}"
                      f"（召回 {100*s['n_matched']/max(1,s['n_tru']):.0f}%）", fontsize=8)
        a.grid(alpha=0.3)

    b = ax[0, 1]
    for df, lab, c, mk in ((df_pu, "vs USAF-MWL", C_TRU, "o"),
                           (df_ps, "vs HMI SHARP", C_REC, "^")):
        if len(df):
            b.hist(df["dsep_deg"], bins=np.arange(0, 16, 0.8), alpha=0.6, color=c,
                   label=f"{lab} (n={len(df)})", edgecolor="k", lw=0.3)
    b.axvline(5, ls=":", color="0.4")
    b.set_xlabel("群心角距（度）")
    b.set_ylabel("群数")
    b.set_title("(b) 群心位置偏差", fontsize=10)
    b.legend(fontsize=8)
    b.grid(alpha=0.3)

    c_ = ax[1, 0]
    if len(df_pu):
        d = df_pu.dropna(subset=["tru_area", "rec_area_msh"])
        d = d[(d["tru_area"] > 0) & (d["rec_area_msh"] > 0)]
        c_.scatter(d["tru_area"], d["rec_area_msh"], s=40, c=C_REC, alpha=0.75,
                   edgecolor="k", lw=0.4, zorder=3)
        lim = [8, max(d["tru_area"].max(), d["rec_area_msh"].max()) * 1.4]
        _one_to_one(c_, lim)
        c_.set_xscale("log")
        c_.set_yscale("log")
        c_.set_xlim(lim)
        c_.set_ylim(lim)
        c_.set_xlabel("目视面积（MSH）")
        c_.set_ylabel("recognition 面积（MSH）")
        c_.set_title("(c) 群面积 1:1", fontsize=10)
        s = summ["stats"]["usaf_mwl"]
        _stat_note(c_, f"中位比值 {s['area_ratio_median']:.2f}\n"
                       f"[{s['area_ratio_p16']:.2f}, {s['area_ratio_p84']:.2f}] 16–84 分位",
                   fontsize=8)
        c_.grid(alpha=0.3, which="both")

    d_ = ax[1, 1]
    if len(df_ps):
        segs = sorted(df_ps["seg"].dropna().unique())
        vals = [np.median(df_ps[df_ps["seg"] == s]["dsep_deg"]) for s in segs]
        d_.bar(range(len(segs)), vals, color="#16a085", alpha=0.85,
               edgecolor="k", lw=0.4)
        d_.set_xticks(range(len(segs)))
        d_.set_xticklabels([SEG_LABEL.get(int(s), str(s)) for s in segs],
                           rotation=20, fontsize=8)
        d_.set_ylabel("中位群心角距（度）")
        d_.set_title("(d) 各活动周相位的位置一致性 vs HMI SHARP", fontsize=10)
        d_.grid(axis="y", alpha=0.3)

    fig.suptitle("recognition 黑子参数 vs 官方真值  总览", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig5_overview.png"))
    plt.close(fig)


def main():
    summ, df_pu, df_ps, df_du = _load()
    fig_count(summ, df_du)
    fig_position(summ, df_pu, df_ps)
    fig_area(summ, df_pu, df_du)
    fig_per_seg(summ, df_ps)
    fig_overview(summ, df_pu, df_ps, df_du)
    for f in sorted(os.listdir(HERE)):
        if f.startswith("fig") and f.endswith(".png"):
            print(f"  {f}  {os.path.getsize(os.path.join(HERE, f))//1024} KB")


if __name__ == "__main__":
    main()
