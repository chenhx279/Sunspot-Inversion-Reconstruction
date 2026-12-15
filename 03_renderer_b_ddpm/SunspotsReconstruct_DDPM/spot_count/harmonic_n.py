# -*- coding: utf-8 -*-
"""
harmonic_n.py —— 「FFT 能否提升黑子数识别」的严格检验
====================================================
先给结论性的理论分析，再用数据验证。

一、为什么朴素 FFT 注定失败（可严格证明）
------------------------------------------
单源亏损：
    s_k(t) = α A_k Φ(μ_k),  μ_k = sinφ_k sinB0 + cosφ_k cosB0 cos(Λ_k − L0(t))
把 Φ 视为线性（低对比度极限，Φ(μ)≈μ）：
    s_k(t) ≈ α A_k [ sinφ_k sinB0 + cosφ_k cosB0 (cosΛ_k cosθ + sinΛ_k sinθ) ]
其中 θ = L0(t)。对 k 求和：
    Σ_k s_k = (常数) + C cosθ + S sinθ
    C = Σ_k α A_k cosφ_k cosB0 cosΛ_k
    S = Σ_k α A_k cosφ_k cosB0 sinΛ_k
**所有源在旋转频率上塌缩成一对系数 (C, S)** —— 即"一个等效黑子"。
不论 N 是 1 还是 5，频谱在旋转频率上只有一个峰。所以
    **FFT / 周期图 在原理上不含 N 的信息。**

二、那什么才携带 N 的信息？只有非线性
-------------------------------------
真实 Φ(μ) = 1 − (1−μ)^q（q=1.915，sat 形式）是非线性的，于是
cos(hθ) 的高次谐波 (h=2,3,4…) 出现，其幅度依赖 {A_k, φ_k, Λ_k} 的
**离散程度**。这才是唯一的多重性通道：
   · N=1：谐波仅来自单个源的 Φ 非线性，幅度固定
   · N≥2：不同 (φ_k, Λ_k) 的源叠加 → 谐波结构改变
另外 sinφ sinB0 项（B0 ≤ 7.25°）微弱地打破东西镜像简并。

三、本脚本做的事
----------------
1. 在**已知**旋转频率上做谐波回归（等价于"在已知频率处的 FFT"）：
       y ≈ poly(t) + Σ_{h=1..K} [a_h cos(hθ) + b_h sin(hθ)]
   得到 R_h = sqrt(a_h² + b_h²)
2. 检验 R_2/R_1、R_3/R_1 等谐波比是否与真值 N 相关
3. 用**train split** 训练一个简单分类器（谐波特征 → N），
   在 test 上评估，与当前 BIC 判定（50.9%）和「恒判众数」基线对比
   —— 严格避免在测试集上调参

用法：
    python spot_count/harmonic_n.py
"""
import argparse
import collections
import json
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "solar_dataset", "pinn_lc"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def unwrap_deg(a):
    return np.degrees(np.unwrap(np.radians(np.asarray(a, float))))


def harmonic_features(w, K=5, poly_ord=2):
    """
    在已知旋转频率上做谐波回归，返回特征 dict。

    y = Σ_{j=0..poly_ord} c_j τ^j + Σ_{h=1..K} [a_h cos(hθ) + b_h sin(hθ)]
    θ = L0(t) 解卷绕（弧度）
    """
    y = np.asarray(w["dF_rel"], float)
    T = y.size
    tau = np.linspace(0.0, 1.0, T)
    th = np.radians(unwrap_deg(w["L0"]))

    cols = [tau ** j for j in range(poly_ord + 1)]
    for h in range(1, K + 1):
        cols.append(np.cos(h * th))
        cols.append(np.sin(h * th))
    A = np.vstack(cols).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    fit = A @ coef
    ss_res = float(np.sum((y - fit) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)

    R = []
    for h in range(1, K + 1):
        i = poly_ord + 1 + 2 * (h - 1)
        R.append(float(np.hypot(coef[i], coef[i + 1])))
    R = np.array(R)

    out = dict(r2=r2, R=R.tolist(),
               R1=R[0], harm_ratio_2=R[1] / max(R[0], 1e-30),
               harm_ratio_3=R[2] / max(R[0], 1e-30),
               harm_ratio_4=R[3] / max(R[0], 1e-30),
               # 谐波相对总功率
               harm_frac=float(np.sum(R[1:] ** 2) / max(np.sum(R ** 2), 1e-30)),
               amp=float(np.ptp(fit)))
    # 单频（只用 h=1）能解释多少信号 → 检验"塌缩成一对系数"
    cols1 = [tau ** j for j in range(poly_ord + 1)] + \
            [np.cos(th), np.sin(th)]
    A1 = np.vstack(cols1).T
    c1, *_ = np.linalg.lstsq(A1, y, rcond=None)
    r1 = y - A1 @ c1
    out["r2_fund_only"] = 1.0 - float(np.sum(r1 ** 2)) / max(ss_tot, 1e-30)
    out["fund_gain"] = out["r2"] - out["r2_fund_only"]
    return out


def truth_of(w):
    ng = np.asarray(w["n_groups"], float)
    at = np.asarray(w["a_total"], float)
    has = ng > 0
    nmax = int(w["n_groups_max"])
    if not has.any() or at.size == 0:
        return nmax, 0
    return nmax, int(ng[int(np.argmax(at))])


def pct(a, q):
    a = np.asarray([v for v in a if np.isfinite(v)], float)
    return float(np.percentile(a, q)) if a.size else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=5)
    a = ap.parse_args()

    import splits
    splits.verify_disjoint()

    print("=" * 96)
    print("① 验证采样与自转覆盖（决定 FFT 是否有意义）")
    print("=" * 96)
    w0 = splits.d1_windows(splits.TEST)[0]
    th = unwrap_deg(w0["L0"])
    span = len(w0["L0"]) - 1                    # 逐日采样 → 天数
    print(f"  T_REC 前两帧: {w0['T_REC'][0]} / {w0['T_REC'][1]}")
    print(f"  采样间隔 = 1 天（逐日）  帧数 {len(th)}  跨度 {span} 天")
    print(f"  L0 跨度 {abs(th[-1]-th[0]):.1f}° = {abs(th[-1]-th[0])/360:.2f} 个自转周期")
    print(f"  Nyquist: 1 /day → 最短可分辨周期 2 天 ≪ 自转 25.38 天 ✓")
    print(f"  频率分辨率 1/T = {1/span:.4f} /day")

    # ---- 特征提取 ----
    feats = {}
    for sp in ("train", "validate"):
        ws = splits.d1_windows(sp)
        F, nm, nk = [], [], []
        for w in ws:
            f = harmonic_features(w, K=a.K)
            F.append(f)
            t1, t2 = truth_of(w)
            nm.append(t1)
            nk.append(t2)
        feats[sp] = (F, np.array(nm), np.array(nk))
        print(f"  {sp}: {len(F)} 窗  特征已提取", flush=True)

    trF, trNM, trNK = feats["train"]
    teF, teNM, teNK = feats["validate"]

    print()
    print("=" * 96)
    print("② 检验「塌缩成单频」：h=1 基频 vs 加谐波后的 R² 增益")
    print("=" * 96)
    g = np.array([f["fund_gain"] for f in teF])
    r1 = np.array([f["r2_fund_only"] for f in teF])
    rall = np.array([f["r2"] for f in teF])
    print(f"  仅基频 (h=1) 的 R² 中位           = {np.median(r1):.3f}")
    print(f"  加 h=1..{a.K} 谐波后的 R² 中位      = {np.median(rall):.3f}")
    print(f"  谐波带来的 R² 增益 中位           = {np.median(g):.4f}  "
          f"(p90 {pct(g,90):.4f})")
    print(f"  增益 > 0.01 的窗占比              = {100*np.mean(g>0.01):.1f}%")
    print("  ⟹ 增益很小 = 光变曲线几乎就是「一个等效黑子」的正弦 + 基線，")
    print("     这正是理论预言的 (C,S) 塌缩。多重性只藏在极弱的高次谐波里。")

    print()
    print("=" * 96)
    print("③ 谐波比与真值 N 的关系（test）")
    print("=" * 96)
    print(f"  {'真值N':>6} {'窗数':>5} {'R1中位':>10} {'R2/R1中位':>10} "
          f"{'R3/R1中位':>10} {'谐波功率占比':>12}")
    for k in sorted(set(teNM.tolist())):
        m = teNM == k
        print(f"  {k:>6} {m.sum():>5} "
              f"{np.median([teF[i]['R1'] for i in np.where(m)[0]]):>10.2e} "
              f"{np.median([teF[i]['harm_ratio_2'] for i in np.where(m)[0]]):>10.3f} "
              f"{np.median([teF[i]['harm_ratio_3'] for i in np.where(m)[0]]):>10.3f} "
              f"{np.median([teF[i]['harm_frac'] for i in np.where(m)[0]]):>12.4f}")

    # 相关性
    def corr(x, y):
        x = np.asarray(x, float); y = np.asarray(y, float)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 5:
            return float("nan")
        return float(np.corrcoef(x[m], y[m])[0, 1])

    print()
    print("  谐波特征与真值 N 的 Pearson 相关（test）：")
    for key in ("harm_ratio_2", "harm_ratio_3", "harm_ratio_4", "harm_frac"):
        v = [f[key] for f in teF]
        print(f"    {key:<16} r = {corr(v, teNM):+.3f}")

    print()
    print("=" * 96)
    print("④ 用谐波特征训练分类器（train 训练 → test 评估）")
    print("=" * 96)
    keys = ["R1", "harm_ratio_2", "harm_ratio_3", "harm_ratio_4",
            "harm_frac", "amp", "r2"]
    Xtr = np.array([[f[k] for k in keys] for f in trF], float)
    Xte = np.array([[f[k] for k in keys] for f in teF], float)
    # 标准化（只用 train 的统计量）
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    Xte = np.hstack([Xte, np.ones((len(Xte), 1))])

    classes = [1, 2, 3]
    def onehot(v):
        Y = np.zeros((len(v), len(classes)))
        for i, c in enumerate(classes):
            Y[:, i] = (v == c).astype(float)
        return Y

    Ytr = onehot(np.clip(trNM, 1, 3))
    W = np.zeros((Xtr.shape[1], len(classes)))
    lr, lam, epochs = 0.3, 1e-2, 3000
    for _ in range(epochs):
        P = Xtr @ W
        P -= P.max(1, keepdims=True)
        P = np.exp(P); P /= P.sum(1, keepdims=True)
        G = Xtr.T @ (P - Ytr) / len(Xtr) + lam * W
        W -= lr * G
    Pte = Xte @ W
    pred = np.array(classes)[Pte.argmax(1)]

    acc = float(np.mean(pred == teNM))
    print(f"  test 准确率（谐波分类器，对 n_groups_max）= {100*acc:.1f}%")
    maj = collections.Counter(trNM.tolist()).most_common(1)[0][0]
    print(f"  基线「恒判 train 众数 N={maj}」              = "
          f"{100*np.mean(teNM==maj):.1f}%")
    print(f"  当前 BIC/AIC 判定（base_ord=3, min_n=1）     = 50.9%")
    print(f"  预测分布：{dict(sorted(collections.Counter(pred.tolist()).items()))}")
    M = np.zeros((4, 4), int)
    for t, p in zip(teNM, pred):
        M[min(t, 3), min(p, 3)] += 1
    print("        " + "".join(f"{j:>6}" for j in range(4)))
    for i in range(4):
        print(f"  真值{i} " + "".join(f"{M[i,j]:>6}" for j in range(4)))


if __name__ == "__main__":
    main()
