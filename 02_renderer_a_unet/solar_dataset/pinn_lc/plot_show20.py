# -*- coding: utf-8 -*-
"""
plot_show20.py —— 20 个测试窗的三联可视化
==========================================
产出
----
    out/pred_show20.json :  20 个测试窗的**现场推理**结果（不覆盖 pred_phi.json）
    out/fig_show20.png   :  20 行 × 3 列
        ① 光变曲线拟合   —— fig_lc_samples.png 左列（观测 vs PINN）
        ② 面积对比       —— fig_lc_samples.png 右列（PINN / 主导群 / 全群）
        ③ 预测标记图     —— fig_gallery.png 第二列，**去掉放大插图与黄框**

坐标换算复用 `plot_gallery.helio_to_pix`（`recognition.coordinate.pix_to_helio`
的解析逆映射），灰阶固定 `gray 0.0–1.5 DN/s`，与 recognition/sample_gallery.png 一致。

用法
----
    & "E:\\Anaconda\\envs\\opensora12\\python.exe" plot_show20.py            # 有缓存则复用
    ... --force       # 强制重新推理
    ... --n 20
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_PROJECT = os.path.dirname(_HERE)
if os.path.basename(_PROJECT) == "solar_dataset":
    _PROJECT = os.path.dirname(_PROJECT)
sys.path.insert(0, _PROJECT)

import config_lc as C
import data_lc as D
from evaluate_lc import _nan_arr, angular_distance, per_window
from plot_gallery import (helio_to_pix, geom, display_frame, draw_markers,
                          IMG_VMIN, IMG_VMAX, META, LOWRES)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SHOW20 = os.path.join(C.OUT_DIR, "pred_show20.json")


# ---------------------------------------------------------------- 选样
def select_ids(n=20):
    """测试块按拟合 R² 排序后等间隔取 n 个（覆盖好→差，非挑优）。"""
    recs = json.load(open(os.path.join(C.OUT_DIR, "pred_phi.json"),
                          encoding="utf-8"))
    rows = [(r, per_window(r)) for r in recs if r["split"] == C.SPLIT_VALID]
    rows = [(r, m) for r, m in rows if np.isfinite(m["r2"])]
    rows.sort(key=lambda x: x[1]["r2"])
    idx = np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int)
    return [rows[i][0]["sample_id"] for i in idx]


# ---------------------------------------------------------------- 推理
def run_inference(ids, force=False):
    """对指定窗口现场逐窗反演（seed 固定），结果单独存 pred_show20.json。"""
    if os.path.exists(SHOW20) and not force:
        recs = json.load(open(SHOW20, encoding="utf-8"))
        if {r["sample_id"] for r in recs} == set(ids):
            print(f"复用缓存 {SHOW20}（{len(recs)} 条）")
            return recs
        print("缓存窗集合不符 → 重新推理")

    import torch
    from phi_lc import PhiCalib
    from train_lc import solve_window, _tolist

    dev = C.DEVICE if torch.cuda.is_available() else "cpu"
    wins = {w["sample_id"]: w for w in D.load_windows(only_clean_n1=True)}
    pc = PhiCalib()
    print(f"现场推理 {len(ids)} 个测试窗  device={dev}  epochs={C.EPOCHS}")

    out, t0 = [], time.time()
    for k, sid in enumerate(ids):
        w = wins[sid]
        pred, a, log = solve_window(w, pc, dev, C.EPOCHS, C.LR,
                                    use_phi=True, seed=C.SEED)
        out.append(dict(
            sample_id=w["sample_id"], split=w["split"], date=a["date"],
            dF_obs=_tolist(a["dF"]), dF_hat=_tolist(pred["dF_hat"]),
            lon_pred=_tolist(pred["lon"]), lat_pred=_tolist(pred["lat"]),
            au_pred=_tolist(pred["au"]), ap_pred=_tolist(pred["ap"]),
            lon_true=_tolist(a["truth"]["lon"]),
            lat_true=_tolist(a["truth"]["lat"]),
            au_true=_tolist(a["truth"]["au"]), ap_true=_tolist(a["truth"]["ap"]),
            has_true=[bool(v) for v in a["truth"]["has"]],
            a_total_true=_tolist(a["truth"]["a_total"]),
            clean1=bool(w.get("clean1", False)),
            n_groups_max=int(w.get("n_groups_max", 0)),
            dom_share_true=_tolist(a["truth"]["share"]),
            infer_log=log,
        ))
        print(f"  {k+1}/{len(ids)}  {sid}  [{time.time()-t0:.0f}s]", flush=True)

    with open(SHOW20, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"✓ 推理完成 {time.time()-t0:.0f}s -> {SHOW20}")
    return out


def cross_check(recs):
    """现场推理 vs 既有基线 pred_phi.json 的确定性校验。"""
    base = {r["sample_id"]: r for r in
            json.load(open(os.path.join(C.OUT_DIR, "pred_phi.json"),
                           encoding="utf-8"))}
    dmax = 0.0
    for r in recs:
        b = base.get(r["sample_id"])
        if b is None:
            continue
        for k in ("dF_hat", "lon_pred", "lat_pred", "au_pred", "ap_pred"):
            dmax = max(dmax, float(np.nanmax(np.abs(
                _nan_arr(np.ravel(r[k])) - _nan_arr(np.ravel(b[k]))))))
    print(f"确定性校验：与 pred_phi.json 的最大逐值差 = {dmax:.3e}")


# ---------------------------------------------------------------- 绘图
def _img_path(mr):
    return os.path.join(LOWRES, mr["processed_path"].replace("/", os.sep))


def fig_show20(recs, wins, mmap):
    n = len(recs)
    fig, axes = plt.subplots(n, 3, figsize=(15.5, 1.75 * n),
                             gridspec_kw=dict(width_ratios=[2.05, 1.25, 1.0]))
    if n == 1:
        axes = axes[None, :]

    for i, r in enumerate(recs):
        m = per_window(r)
        w = wins[r["sample_id"]]
        t = np.arange(len(r["dF_obs"]))

        # ---------- ① 光变曲线拟合 ----------
        ax = axes[i, 0]
        obs = _nan_arr(r["dF_obs"]) * 1e5
        hat = _nan_arr(r["dF_hat"]) * 1e5
        ax.axhline(0, color="0.85", lw=0.6)
        ax.plot(t, obs, "k.-", ms=3.0, lw=0.8, label="观测 ΔF")
        ax.plot(t, hat, "r-", lw=1.4, label="PINN 拟合")
        ax.set_ylabel("ΔF (1e-5)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(f"① {r['sample_id']}   ({r['date']})   R²={m['r2']:.3f}",
                     fontsize=9, loc="left")
        if i == 0:
            ax.legend(fontsize=7, loc="best")
        if i == n - 1:
            ax.set_xlabel("窗口内帧序号（天）", fontsize=8)

        # ---------- ② 面积 ----------
        ax2 = axes[i, 1]
        ap_pred = _nan_arr(r["au_pred"][0]) + _nan_arr(r["ap_pred"][0])
        a_dom = _nan_arr(r["au_true"]) + _nan_arr(r["ap_true"])
        a_tot = _nan_arr(r["a_total_true"])
        ax2.plot(t, ap_pred * 1e5, "r-", lw=1.4, label="PINN 面积")
        ax2.plot(t, a_dom * 1e5, "gv", ms=4, label="真值(主导群)")
        ax2.plot(t, a_tot * 1e5, "b^", ms=3, alpha=0.6, label="真值(全群)")
        ax2.set_ylabel("面积占比 (1e-5)", fontsize=8)
        ax2.tick_params(labelsize=7)
        ax2.set_title(f"② 面积   e_dom={m['area_err_dom']:.2f}  "
                      f"e_tot={m['area_err_tot']:.2f}", fontsize=9, loc="left")
        if i == 0:
            ax2.legend(fontsize=6.5, loc="best")

        # ---------- ③ 预测标记图（无放大插图） ----------
        ax3 = axes[i, 2]
        jf = display_frame(w, r)
        tr = str(w["T_REC"][jf])
        mr = mmap.get(tr)
        ax3.set_xticks([]); ax3.set_yticks([])
        if mr is None or not os.path.exists(_img_path(mr)):
            ax3.axis("off")
            ax3.text(0.5, 0.5, "无对应 512² 图像", ha="center", va="center",
                     transform=ax3.transAxes, fontsize=8)
            continue

        img = np.load(_img_path(mr)).astype(np.float32)
        g = geom(mr)
        ax3.imshow(img, cmap="gray", vmin=IMG_VMIN, vmax=IMG_VMAX,
                   interpolation="nearest")
        ax3.add_patch(Circle((g["cx"], g["cy"]), g["R_px"], fill=False,
                             ec="0.45", lw=0.5, ls=":"))

        at = _nan_arr(w["dom_au"]) + _nan_arr(w["dom_ap"])
        apd = _nan_arr(r["au_pred"][0]) + _nan_arr(r["ap_pred"][0])
        xt = yt = rt = np.nan
        if bool(w["dom_has"][jf]) and np.isfinite(_nan_arr(w["dom_lon"])[jf]):
            xt, yt = helio_to_pix(w["dom_lon"][jf], w["dom_lat"][jf],
                                  w["B0"][jf], w["L0"][jf], w["P"][jf],
                                  g["cx"], g["cy"], g["px_arcsec"],
                                  g["rsun_arcsec"])
            rt = g["R_px"] * np.sqrt(max(at[jf], 0.0))
        xp, yp = helio_to_pix(_nan_arr(r["lon_pred"][0])[jf],
                              _nan_arr(r["lat_pred"][0])[jf],
                              w["B0"][jf], w["L0"][jf], w["P"][jf],
                              g["cx"], g["cy"], g["px_arcsec"],
                              g["rsun_arcsec"])
        rp = g["R_px"] * np.sqrt(max(apd[jf], 0.0))
        draw_markers(ax3, g, xp, yp, max(rp, 3.0), xt, yt, max(rt, 3.0))

        if np.isfinite(xt):
            dpos = angular_distance(_nan_arr(r["lon_pred"][0])[jf],
                                    _nan_arr(r["lat_pred"][0])[jf],
                                    w["dom_lon"][jf], w["dom_lat"][jf])
            tt = f"③ {tr[:10]}   位置差 {dpos:.1f}°"
        else:
            tt = f"③ {tr[:10]}   该帧无主导群真值"
        ax3.set_title(tt, fontsize=9, loc="left")
        if i == 0:
            ax3.plot([], [], "r-", label="PINN")
            ax3.plot([], [], "--", color="#00b050", label="真值(主导群)")
            ax3.legend(fontsize=6.5, loc="lower left", framealpha=0.8)

    fig.suptitle("光变曲线 PINN · 20 个测试窗（现场推理）\n"
                 "① 观测 vs 拟合    ② 面积：红=PINN，绿=主导群真值，蓝=全群真值"
                 "    ③ 512² HMI 连续谱 + 预测/真值标记（无放大插图）",
                 fontsize=13, y=0.9995)
    fig.tight_layout(rect=(0, 0, 1, 0.996))
    p = os.path.join(C.OUT_DIR, "fig_show20.png")
    fig.savefig(p, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {p}  ({os.path.getsize(p)/1024:.0f} KB)")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--force", action="store_true", help="强制重新推理")
    args = ap.parse_args()

    ids = select_ids(args.n)
    print(f"选取 {len(ids)} 个测试窗：{ids[0]} … {ids[-1]}")

    recs = run_inference(ids, force=args.force)
    recs.sort(key=lambda r: r["sample_id"])
    cross_check(recs)

    wins = {}
    with open(C.WINDOWS, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                w = json.loads(line)
                wins[w["sample_id"]] = w
    meta = pd.read_csv(META)
    meta["T_REC"] = meta["T_REC"].astype(str)
    mmap = meta.set_index("T_REC").to_dict("index")

    print("\n逐窗指标")
    print(f"{'sample_id':<20}{'R²':>7}{'e_dom':>8}{'e_tot':>8}{'pos°':>7}"
          f"{'ngrp':>5}")
    for r in recs:
        m = per_window(r)
        print(f"{r['sample_id']:<20}{m['r2']:>7.3f}{m['area_err_dom']:>8.2f}"
              f"{m['area_err_tot']:>8.2f}{m['pos_med']:>7.1f}"
              f"{r['n_groups_max']:>5}")

    print("\n生成 20 行三联图 ...")
    fig_show20(recs, wins, mmap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
