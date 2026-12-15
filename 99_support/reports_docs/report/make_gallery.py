# -*- coding: utf-8 -*-
"""
make_gallery.py —— 30 个随机测试样本的五列可视化
=================================================
列定义（严格按要求）：
    ① 光变曲线窗口（观测 + 反演拟合）
    ② 对应的原始日面图（512×512，DN/s）
    ③ 有标注的日面图（真值=红色实线圆，反演=青色虚线叉，附编号）
    ④ 黑子参数真值（黑子数、经纬度、面积…）
    ⑤ 反演得到的黑子参数

样本：d1 `validate`（held-out 测试集）随机抽 30 窗，种子固定可复现。
目标帧：窗内 a_total 最大的帧（黑子最清楚的时刻）；无黑子则取窗中点。

产物（report/）：
    fig_gallery_30.png          全部 30 行
    fig_gallery_30_p1..p3.png   分页（每页 10 行，便于阅读）
    gallery_samples.json        抽样清单与逐窗参数（可追溯）
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_PINN = os.path.join(os.path.dirname(_HERE), "solar_dataset", "pinn_lc")
sys.path.insert(0, _HERE)
sys.path.insert(0, _PINN)

import geomfix as G  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LC_ROOT = os.path.join(os.path.dirname(_HERE), "solar_dataset", "processed",
                       "04_lowres_images")

# 04_lowres_images 存的是 HMI `Ic_noLimbDark` 单位（quiet Sun ≈ 1.0，非 DN/s÷1.5），
# 因此不再乘 1.5。显示用固定物理范围，保证跨帧可比、黑子（≈0.3–0.7）可见。
VMIN, VMAX = 0.30, 1.05


# ------------------------------------------------------------------ 资源
def load_meta_index():
    """T_REC → 512 图元数据行（**不按 split 筛**：图像 split 与窗口 split 是两套）。"""
    m = pd.read_csv(os.path.join(LC_ROOT, "metadata.csv"))
    return {str(r.T_REC): r for r in m.itertuples(index=False)}


def load_image(meta_row):
    p = os.path.join(LC_ROOT, str(meta_row.processed_path))
    if not os.path.exists(p):
        return None
    return np.load(p).astype(np.float32)


# 日面外 NaN 若留白会与盘面（quiet Sun 映射到显示值≈0.93）几乎同亮度，
# 结构看不出来。这里把 NaN 填成低于 vmin 的哨兵值 → 灰度映射为纯黑，
# 盘面自然凸显；比依赖 axes patch 更稳（set_axis_off 会隐藏 patch）。
DISK_BG = "#0d0d0d"

# 等宽字族的**回退链**：中文用 YaHei/SimHei，数字与拉丁仍走等宽。
# ⚠️ 只写 "DejaVu Sans Mono" 会让所有中文字符渲染成方框（缺 CJK 字形）——
#    实测 ④⑤ 两列参数文本里的「黑子数」「主导群」「未定」等全变成方框。
#    matplotlib ≥ 3.6 支持 font family 列表逐字回退。
MONO_FAMILY = ["DejaVu Sans Mono", "Microsoft YaHei", "SimHei"]
SANS_FAMILY = ["Microsoft YaHei", "SimHei", "DengXian", "DejaVu Sans"]


def show_disk(ax, img, vmin=VMIN, vmax=VMAX):
    a = np.array(img, dtype=np.float32, copy=True)
    a[~np.isfinite(a)] = vmin - (vmax - vmin) * 0.2
    ax.set_facecolor(DISK_BG)
    ax.imshow(a, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    ax.set_axis_off()


def obs_angles(meta_row):
    """(B0, L0, P) 度，按该帧 T_REC 计算。"""
    from astropy.time import Time
    from sunpy.coordinates import sun
    s = str(meta_row.T_REC).replace("_TAI", "")
    d, t = s.split("_", 1)[:2]
    tm = Time(d.replace(".", "-") + "T" + t.split(".")[0], scale="tai")
    return float(sun.B0(tm).deg), float(sun.L0(tm).deg), float(sun.P(tm).deg)


# ------------------------------------------------------------------ 画图
def _fmt(v, nd=2, unit=""):
    if v is None:
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(f):
        return "—"
    return f"{f:.{nd}f}{unit}"


def draw_row(axs, rec, win, meta_idx, inv, rng):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    y = np.asarray(win["dF_rel"], float)
    B0 = np.asarray(win["B0"], float)
    L0 = np.asarray(win["L0"], float)
    T = len(y)
    tau = np.arange(T)

    # ---------- ① 光变曲线 ----------
    ax = axs[0]
    ax.plot(tau, y * 1e5, color="#1f77b4", lw=1.2, label="观测")
    dh = rec.get("dF_hat")
    if dh is not None and len(dh) == T:
        ax.plot(tau, np.asarray(dh) * 1e5, color="#d62728", lw=1.1,
                ls="--", label="拟合")
    ax.axhline(0, color="0.7", lw=0.6)
    ax.set_ylabel("dF (×10$^{-5}$)", fontsize=7)
    ax.set_xlabel("帧（1 天）", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_title(f"① 光变曲线  $R^2$={rec['flux_r2']:.2f}", fontsize=8)
    ax.legend(fontsize=6, loc="best", framealpha=0.7)
    ax.grid(alpha=0.25, lw=0.4)

    # ---------- 目标帧 ----------
    at = np.asarray([v if v is not None else 0.0 for v in win["a_total"]], float)
    t_star = int(np.argmax(at)) if at.max() > 0 else T // 2
    t_rec = win["T_REC"][t_star]
    mr = meta_idx.get(str(t_rec))

    # ---------- ② 原始日面图 ----------
    ax = axs[1]
    img = load_image(mr) if mr is not None else None
    if img is None:
        ax.text(0.5, 0.5, "图像缺失", ha="center", va="center",
                transform=ax.transAxes, fontsize=9, color="crimson")
        ax.set_axis_off()
    else:
        show_disk(ax, img)
    ax.set_title(f"② 原始日面图\n{t_rec[:10]}（第 {t_star} 帧）", fontsize=8)

    # ---------- ③ 标注图 ----------
    ax = axs[2]
    if img is None:
        ax.text(0.5, 0.5, "图像缺失", ha="center", va="center",
                transform=ax.transAxes, fontsize=9, color="crimson")
        ax.set_axis_off()
    else:
        show_disk(ax, img)
        b0, l0, pp = obs_angles(mr)
        mrow = dict(CRPIX1=mr.CRPIX1, CRPIX2=mr.CRPIX2,
                    CDELT1=mr.CDELT1, RSUN_OBS=mr.RSUN_OBS)
        # 日面边缘
        cx, cy = float(mr.CRPIX1) - 1, float(mr.CRPIX2) - 1
        rr = float(mr.RSUN_OBS) / float(mr.CDELT1)
        ax.add_patch(Circle((cx, cy), rr, fill=False, color="0.55",
                            lw=0.7, ls=":"))
        # 真值（该帧）
        if rec["truth"] is not None and bool(win["dom_has"][t_star]):
            tl = G.fix_lon([win["dom_lon"][t_star]], [L0[t_star]])[0]
            tlat = float(win["dom_lat"][t_star])
            px, py = G.helio_to_pix_fast(mrow, (b0, l0, pp), tl, tlat)
            ax.add_patch(Circle((px, py), 9, fill=False, color="#ff2d2d",
                                lw=1.4))
            ax.annotate("T", (px, py), color="#ff2d2d", fontsize=7,
                        xytext=(px + 10, py + 8), textcoords="data")
        # 反演
        for k, s in enumerate(rec["sources"], 1):
            px, py = G.helio_to_pix_fast(mrow, (b0, l0, pp), s["lon"], s["lat"])
            if not (0 <= px < 512 and 0 <= py < 512):
                continue
            ax.plot([px - 9, px + 9], [py - 9, py + 9], color="#00e5ff",
                    lw=1.4, solid_capstyle="round")
            ax.plot([px - 9, px + 9], [py + 9, py - 9], color="#00e5ff",
                    lw=1.4, solid_capstyle="round")
            ax.annotate(f"P{k}", (px, py), color="#00e5ff", fontsize=7,
                        xytext=(px + 10, py - 12), textcoords="data")
        ax.set_xlim(0, 511)
        ax.set_ylim(0, 511)
    ax.set_title("③ 标注图\n红○真值  青×反演", fontsize=8)

    # ---------- ④ 真值参数 ----------
    ax = axs[3]
    ax.set_axis_off()
    tr = rec["truth"]
    lines = ["【真值】"]
    if tr is None:
        lines += ["无黑子"]
    else:
        lines += [
            f"黑子数(该帧) = {int(win['n_groups'][t_star])}",
            f"群数最大     = {rec['n_true_max']}",
            f"群数中位     = {rec['n_true_med']:.1f}",
            "",
            "主导群：",
            f"  λ  = {_fmt(tr['lon'], 1, '°')}",
            f"  φ  = {_fmt(tr['lat'], 1, '°')}",
            f"  A  = {tr['area']:.2e}",
            f"  A_u/A_p = {tr['area_umbra']:.1e}",
            f"          /{tr['area_penumbra']:.1e}",
            "",
            f"可见帧 {tr['n_visible']}/{rec['T']}",
        ]
    ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=6.6,
            family=MONO_FAMILY, transform=ax.transAxes)
    ax.set_title("④ 黑子参数真值", fontsize=8)

    # ---------- ⑤ 反演参数 ----------
    ax = axs[4]
    ax.set_axis_off()
    lines = ["【反演】",
             f"黑子数 N   = {rec['n_pred']}",
             f"  (count N̂={rec['n_count_hat']})",
             f"  P(N)={rec['n_conf']:.2f}",
             f"  族={rec['model']}",
             f"  band={rec['n_band']}",
             ""]
    for k, s in enumerate(rec["sources"], 1):
        sl = s.get("sigma_lon")
        lines.append(f"源{k}:")
        lines.append(f"  λ = {_fmt(s['lon'], 1, '°')}"
                     + (f" ±{_fmt(sl, 0)}" if sl else ""))
        lines.append(f"  φ = {_fmt(s['lat'], 1, '°')}"
                     + ("(未定)" if not s.get("lat_determined", True) else ""))
        lines.append(f"  A = {s['area']:.2e}")
    lines += ["", f"R²={rec['flux_r2']:.3f} χ²/dof={rec['chi2_dof']:.2f}"]
    ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=6.6,
            family=MONO_FAMILY, transform=ax.transAxes)
    ax.set_title("⑤ 反演黑子参数", fontsize=8)


def main():
    import matplotlib
    matplotlib.use("Agg")
    # 中文字体（Windows 自带）；缺字会让标题变成方块。
    # 同时显式关闭 unicode_minus，否则负号（−）也会变成方框。
    matplotlib.rcParams["font.family"] = ["sans-serif"]
    matplotlib.rcParams["font.sans-serif"] = SANS_FAMILY
    matplotlib.rcParams["font.monospace"] = MONO_FAMILY
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    import splits
    from pipeline import SolarSpotInverter

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--ckpt", default=None, help="摊销权重路径（默认 v3）")
    ap.add_argument("--outdir", default=_HERE)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")

    splits.verify_disjoint()

    wins_all = splits.d1_windows(splits.TEST)
    rng = np.random.default_rng(a.seed)
    idx = np.sort(rng.choice(len(wins_all), size=min(a.n, len(wins_all)),
                             replace=False))
    wins = [wins_all[i] for i in idx]
    print(f"从 d1/{splits.TEST}（{len(wins_all)} 窗）随机抽 {len(wins)} 个，"
          f"seed={a.seed}")

    inv = SolarSpotInverter(profile="d1", use_amortized=True,
                            refine_epochs=a.epochs, ckpt=a.ckpt)
    meta_idx = load_meta_index()

    recs = []
    for i, w in enumerate(wins):
        y = np.asarray(w["dF_rel"], float)
        B0 = np.asarray(w["B0"], float)
        L0 = np.asarray(w["L0"], float)
        out = inv.predict(y, B0, L0, return_all=True)
        # 真值（与 make_report 同口径）
        has = np.asarray(w["dom_has"], bool)
        tr = None
        if has.any():
            lf = G.fix_lon(np.asarray(w["dom_lon"])[has],
                           np.asarray(w["L0"])[has])
            ang = np.radians(lf)
            tr = dict(
                lon=float(np.degrees(np.arctan2(np.median(np.sin(ang)),
                                                np.median(np.cos(ang))))) % 360,
                lat=float(np.median(np.asarray(w["dom_lat"])[has])),
                area=float(np.median(np.asarray(w["dom_au"])[has]
                                     + np.asarray(w["dom_ap"])[has])),
                area_umbra=float(np.median(np.asarray(w["dom_au"])[has])),
                area_penumbra=float(np.median(np.asarray(w["dom_ap"])[has])),
                n_visible=int(has.sum()))
        ng = np.asarray(w["n_groups"], float)
        rec = dict(sample_id=w["sample_id"], date=w["end_T_REC"][:10],
                   n_pred=out["n"], model=out["source_model"],
                   n_count_hat=out["n_count_hat"], n_conf=out["n_conf"],
                   n_band=out["n_band"], n_ambiguous=out["n_ambiguous"],
                   sources=out["sources"], flux_r2=out["flux_r2"],
                   chi2_dof=out["chi2_per_dof"], collapsed=out["collapsed"],
                   truth=tr, n_true_max=int(w["n_groups_max"]),
                   n_true_med=float(np.median(ng[ng > 0])) if (ng > 0).any() else 0.0,
                   T=len(y), dF_obs=out["dF_obs"], dF_hat=out.get("dF_hat"))
        recs.append(rec)
        print(f"  {i+1}/{len(wins)} {rec['sample_id']}  N={rec['n_pred']} "
              f"R²={rec['flux_r2']:.2f}", flush=True)

    # ---------- 作图 ----------
    def render(rows, path, dpi):
        nr = len(rows)
        fig, axs = plt.subplots(nr, 5, figsize=(22, 2.15 * nr),
                                gridspec_kw={"width_ratios": [1.7, 1, 1, 1.15, 1.15]})
        axs = np.atleast_2d(axs)
        for r, (idx, rec) in enumerate(rows):
            w = dict(wins[idx])
            draw_row(axs[r], rec, w, meta_idx, inv, rng)
            axs[r, 0].set_ylabel(
                f"#{rec['sample_id'].split('_')[1]}\ndF×10$^{{-5}}$", fontsize=6.5)
        fig.suptitle(
            f"d1 测试集（held-out, 2019.08–2020.10）随机 {nr} 样本 · "
            f"五列：光变曲线 / 原图 / 标注 / 真值 / 反演   "
            f"(seed={a.seed})", fontsize=13, y=0.998)
        fig.tight_layout(rect=[0, 0, 1, 0.995])
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"✓ {path}")

    os.makedirs(a.outdir, exist_ok=True)
    render(list(enumerate(recs)), os.path.join(a.outdir,
                                               "fig_gallery_30.png"), 100)
    for p, chunk in enumerate(((0, 10), (10, 20), (20, 30)), 1):
        part = list(enumerate(recs))[chunk[0]:chunk[1]]
        if part:
            render(part, os.path.join(a.outdir, f"fig_gallery_30_p{p}.png"), 150)

    with open(os.path.join(a.outdir, "gallery_samples.json"), "w",
              encoding="utf-8") as f:
        json.dump([{k: v for k, v in r.items() if k != "dF_obs"}
                   for r in recs], f, ensure_ascii=False, default=_js)
    print(f"✓ 抽样清单 -> gallery_samples.json")


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return float(o) if isinstance(o, np.floating) else int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


if __name__ == "__main__":
    main()
