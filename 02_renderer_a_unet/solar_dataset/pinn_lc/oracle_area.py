# -*- coding: utf-8 -*-
"""
oracle_area.py —— 位置先知（position-oracle）诊断
==================================================
目的：把"位置不可辨识"与"实现问题"分开。

做法：对每个窗，**把 lon/lat 固定为真值**，只用光变曲线最小二乘估计面积，
      看能恢复到什么程度。若此时面积很准 ⇒ 反演失败的根源是**位置简并**，
      而不是正演/优化实现有问题。

三种估计：
  A. 逐帧闭式      : 每帧独立解 A(t) = dF_obs(t) / [α_eff·Φ(μ_true(t))]
  B. 逐窗常数      : 整个窗共用一个 A（7 个数量级上最稳的假设）
  C. 逐窗光滑      : 窗内 A(t) 用二次多项式（模拟 PINN 的平滑先验）

用法
----
    & "E:\\Anaconda\\envs\\opensora12\\python.exe" oracle_area.py
"""
import os
import sys
import json
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config_lc as C
import data_lc as D
from phi_lc import PhiCalib
from geometry_lc import mu_from_angles


def main():
    pc = PhiCalib()
    wins = D.load_windows(only_clean_n1=True)
    print("=" * 78)
    print("位置先知诊断（lon/lat 固定为真值，只估面积）")
    print("=" * 78)
    print(f"Φ: {pc.summary()}")
    print(f"窗口 {len(wins)}\n")

    rows = []
    for w in wins:
        a = D.to_arrays(w)
        has = a["truth"]["has"]
        lon_t = a["truth"]["lon"].astype(float)
        lat_t = a["truth"]["lat"].astype(float)
        a_true = (a["truth"]["au"] + a["truth"]["ap"]).astype(float)
        dF = a["dF"].astype(float)
        B0, L0 = a["B0"].astype(float), a["L0"].astype(float)

        m = has & np.isfinite(lon_t) & np.isfinite(lat_t) & np.isfinite(a_true)
        # 含黑子帧必须够多（否则窗内无信息）
        if m.sum() < 3:
            continue
        # μ 用真值位置（numpy 版，与 torch 版一致）
        mu = (np.sin(np.deg2rad(lat_t)) * np.sin(np.deg2rad(B0))
              + np.cos(np.deg2rad(lat_t)) * np.cos(np.deg2rad(B0))
              * np.cos(np.deg2rad(lon_t - L0)))
        phi = 1.0 - np.clip(1.0 - mu, 0, None) ** pc.shape[0]   # sat 形式
        g = pc.alpha_eff * phi                                   # 单位面积的 dF

        # 只在含黑子帧上比较（宁静帧面积=0，会稀释指标）
        gg, yy, at = g[m], dF[m], a_true[m]

        # A. 逐帧闭式
        A_frame = yy / gg
        # B. 逐窗常数（最小二乘）
        A_const = float((gg * yy).sum() / max((gg * gg).sum(), 1e-30))
        # C. 逐窗线性（时间趋势）
        t = np.arange(len(gg), dtype=float)
        t = (t - t.mean()) / (t.std() + 1e-9)
        Xd = np.stack([np.ones_like(t), t], axis=1)
        W = gg[:, None]
        beta = np.linalg.lstsq(W * Xd, gg * yy, rcond=None)[0]
        A_lin = Xd @ beta

        def rel(pred, true):
            return float(np.median(np.abs(pred - true) / np.maximum(true, 1e-12)))

        rows.append(dict(
            split=w["split"], sample_id=w["sample_id"], n=m.sum(),
            err_frame=rel(A_frame, at),
            err_const=rel(A_const, at),
            err_lin=rel(A_lin, at),
            bias_const=float(np.median(A_const / max(np.median(at), 1e-12))),
            a_true=float(np.median(at)), a_const=A_const,
        ))

    for sp in (C.SPLIT_TRAIN, C.SPLIT_VALID):
        rs = [r for r in rows if r["split"] == sp]
        if not rs:
            continue
        print(f"[{sp}] n={len(rs)}  （位置固定为真值）")
        for k, nm in (("err_frame", "A. 逐帧闭式         "),
                      ("err_const", "B. 逐窗常数（LS）   "),
                      ("err_lin", "C. 逐窗线性趋势     ")):
            v = np.array([r[k] for r in rs])
            print(f"   {nm} 面积相对误差: 中位 {np.median(v):.3f}  "
                  f"p25 {np.percentile(v,25):.3f}  p75 {np.percentile(v,75):.3f}")
        b = np.array([r["bias_const"] for r in rs])
        print(f"   逐窗常数的 偏差比 pred/true: 中位 {np.median(b):.3f}  "
              f"(1.0 = 无偏)")
        print()

    # ---- 与"位置自由"的 PINN 对比 ----
    print("=" * 78)
    print("对比：位置固定 vs 位置自由")
    print("=" * 78)
    p = os.path.join(C.OUT_DIR, "eval_summary.json")
    if os.path.exists(p):
        s = json.load(open(p, encoding="utf-8"))
        if "phi" in s:
            print(f"  位置自由（PINN）: test 面积误差 "
                  f"{s['phi']['test']['area_err_tot']:.3f}, "
                  f"拟合 R² {s['phi']['test']['r2']:.3f}, "
                  f"位置 {s['phi']['test']['pos_med']:.1f}°")
    rs = [r for r in rows if r["split"] == C.SPLIT_VALID]
    if rs:
        v = np.array([r["err_const"] for r in rs])
        print(f"  位置固定（先知）: test 面积误差 "
              f"{np.median(v):.3f}（逐窗常数）")
    print("\n⇒ 若两者差距巨大，说明失败根源是**位置简并**（A↔μ 不可分），")
    print("  而不是正演或优化实现。")


if __name__ == "__main__":
    main()
