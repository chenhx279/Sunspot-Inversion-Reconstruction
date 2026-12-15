# -*- coding: utf-8 -*-
"""
plot_lc.py —— 光变曲线 PINN 结果可视化
========================================
产出
----
    out/fig_lc_samples.png  : 若干测试窗 —— 观测 vs 拟合光变曲线 / 面积 / 位置
    out/fig_lc_errors.png   : 误差分布 + 消融对比

用法
----
    & "E:\\Anaconda\\envs\\opensora12\\python.exe" plot_lc.py
"""
import os
import sys
import json
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config_lc as C
from evaluate_lc import _nan_arr, angular_distance, per_window

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load(tag):
    p = os.path.join(C.OUT_DIR, f"pred_{tag}.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def pick_samples(recs, n=6):
    """从测试块里挑 n 个代表窗（按拟合 R² 排序取中位附近）。"""
    rows = [(r, per_window(r)) for r in recs if r["split"] == C.SPLIT_VALID]
    rows = [(r, m) for r, m in rows if np.isfinite(m["r2"])]
    rows.sort(key=lambda x: x[1]["r2"])
    if len(rows) <= n:
        return rows
    idx = np.linspace(0, len(rows) - 1, n).astype(int)
    return [rows[i] for i in idx]


def fig_samples(recs, tag):
    sel = pick_samples(recs, 6)
    fig, axes = plt.subplots(len(sel), 2, figsize=(13, 2.2 * len(sel)),
                             gridspec_kw=dict(width_ratios=[2, 1.2]))
    for i, (r, m) in enumerate(sel):
        obs = _nan_arr(r["dF_obs"]) * 1e5
        hat = _nan_arr(r["dF_hat"]) * 1e5
        t = np.arange(len(obs))
        ax = axes[i, 0]
        ax.plot(t, obs, "k.-", ms=3, lw=0.8, label="观测")
        ax.plot(t, hat, "r-", lw=1.4, label="PINN 拟合")
        ax.set_ylabel("dF (1e-5)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(f"{r['sample_id']}  ({r['date']})   "
                     f"R²={m['r2']:.3f}  拟合/观测R²", fontsize=9)
        if i == 0:
            ax.legend(fontsize=8)
        if i == len(sel) - 1:
            ax.set_xlabel("窗口内帧序号（天）", fontsize=8)

        # 右：面积对比
        ax2 = axes[i, 1]
        ap_pred = _nan_arr(r["au_pred"][0]) + _nan_arr(r["ap_pred"][0])
        a_dom = _nan_arr(r["au_true"]) + _nan_arr(r["ap_true"])
        a_tot = _nan_arr(r["a_total_true"])
        ax2.plot(t, ap_pred * 1e5, "r-", lw=1.4, label="PINN 面积")
        ax2.plot(t, a_dom * 1e5, "gv", ms=4, label="真值(主导群)")
        ax2.plot(t, a_tot * 1e5, "b^", ms=3, alpha=0.6, label="真值(全群)")
        ax2.set_ylabel("面积占比 (1e-5)", fontsize=8)
        ax2.tick_params(labelsize=7)
        ax2.set_title(f"面积  位置误差 {m['pos_med']:.2f}°", fontsize=9)
        if i == 0:
            ax2.legend(fontsize=7)
    plt.tight_layout()
    p = os.path.join(C.OUT_DIR, "fig_lc_samples.png")
    fig.savefig(p, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {p}")


def fig_errors(recs_phi, recs_nophi=None):
    rows = [per_window(r) for r in recs_phi]
    tr = [x for x in rows if np.isfinite(x["r2"])]
    r2 = np.array([x["r2"] for x in tr])
    ae_dom = np.array([x["area_err_dom"] for x in tr])
    ae_tot = np.array([x["area_err_tot"] for x in tr])
    pos = np.array([x["pos_med"] for x in tr])

    ncol = 4 if recs_nophi else 3
    fig, axes = plt.subplots(1, ncol, figsize=(4.2 * ncol, 3.8))

    axes[0].hist(r2[np.isfinite(r2)], bins=30, color="tab:blue", alpha=0.8)
    axes[0].axvline(np.nanmedian(r2), color="r", ls="--",
                    label=f"中位 {np.nanmedian(r2):.3f}")
    axes[0].set_title("光变曲线拟合 R²", fontsize=10)
    axes[0].set_xlabel("R²"); axes[0].legend(fontsize=8)

    for ax, arr, nm in ((axes[1], ae_dom, "面积相对误差（对主导群）"),
                        (axes[2], ae_tot, "面积相对误差（对全群）")):
        v = arr[np.isfinite(arr)]
        ax.hist(np.clip(v, 0, 3), bins=30, color="tab:orange", alpha=0.85)
        ax.axvline(np.nanmedian(v), color="r", ls="--",
                   label=f"中位 {np.nanmedian(v):.2f}")
        ax.set_title(nm, fontsize=10)
        ax.set_xlabel("|pred-true|/true"); ax.legend(fontsize=8)

    if recs_nophi:
        r_np = [per_window(r) for r in recs_nophi]
        r2_np = np.array([x["r2"] for x in r_np])
        axes[3].hist(np.clip(r2[np.isfinite(r2)], -1, 1), bins=30, alpha=0.65,
                     color="tab:red", label="Φ(μ)")
        axes[3].hist(np.clip(r2_np[np.isfinite(r2_np)], -1, 1), bins=30,
                     alpha=0.65, color="tab:gray", label="Φ≡1")
        axes[3].set_title("消融：Φ(μ) vs Φ≡1", fontsize=10)
        axes[3].set_xlabel("R²"); axes[3].legend(fontsize=8)

    plt.tight_layout()
    p = os.path.join(C.OUT_DIR, "fig_lc_errors.png")
    fig.savefig(p, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {p}")


def main():
    recs = load("phi")
    if recs is None:
        print("无 pred_phi.json，请先训练")
        return 1
    recs_np = load("nophi")
    print("生成可视化 ...")
    fig_samples(recs, "phi")
    fig_errors(recs, recs_np)
    return 0


if __name__ == "__main__":
    sys.exit(main())
