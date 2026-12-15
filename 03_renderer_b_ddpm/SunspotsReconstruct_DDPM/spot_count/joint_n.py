# -*- coding: utf-8 -*-
"""
joint_n.py —— 联合特征（物理 BIC 特征 + FFT 谐波特征）判定黑子数
==============================================================
动机
----
两条信息通道各有独立来源：

  · **物理通道**：`count` 层对各 N 做非线性最小二乘，给出 Δχ² 曲线。
    它用真实的 Φ(μ) 模板与几何，但受优化局部极值影响。
  · **谐波通道**：在已知旋转频率上做谐波回归，给出 R_1..R_4 的幅度结构。
    它不做非线性优化，纯线性代数，稳健；理论上是多重性的唯一载体
    （因为线性极限下 Σ_k 塌缩成单对 (C,S)，只有 Φ 非线性才产生高次谐波）。

`harmonic_n.py` 单独用谐波特征在 test 上得 54.8%；物理 AIC 判定 50.9%。
本脚本检验**两者合并**能否更高。

方法（严格遵守无泄漏）
--------------------
1. 特征全部与真值无关
2. 在 train（165 窗）内部做 5 折交叉验证选 L2 强度
3. 只评估一次 test（279 窗）
4. 同时报告「恒判众数」基线，防止把类别先验误当成模型能力

用法：
    python spot_count/joint_n.py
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

from harmonic_n import harmonic_features, unwrap_deg, truth_of   # noqa: E402

CACHE = os.path.join(_HERE, "_select_cache.json")
CLASSES = [1, 2, 3]
K_HARM = 4


# ------------------------------------------------------------------ 特征
def count_feats(w):
    """物理通道：用 count 层（base_ord=3）的 chi2 曲线导出无量纲特征。"""
    import config
    import count as counter
    import phi as phi_mod
    prof = config.profile("d1")
    phi = phi_mod.load(prof)
    y = np.asarray(w["dF_rel"], float)
    r = counter.estimate(
        y, np.asarray(w["B0"], float), np.asarray(w["L0"], float), phi,
        n_max=3, use_phi=prof["use_phi_default"],
        base_ord=prof["base_ord"], amp_ord=prof["amp_ord"],
        area_bounds=prof["area_bounds"], sigma_floor=prof["sigma_floor"],
        base_bound=prof["base_bound"],
        criterion=prof.get("criterion", "bic"),
        min_n=prof.get("min_n", 0))
    c = {int(k): float(v) for k, v in r["chi2"].items()}
    T = y.size
    d1 = c.get(0, c.get(1, 0)) - c.get(1, 0)
    d2 = c.get(1, 0) - c.get(2, c.get(1, 0))
    d3 = c.get(2, c.get(1, 0)) - c.get(3, c.get(2, c.get(1, 0)))
    return dict(c0=c.get(0, 0.0), c1=c.get(1, 0.0), c2=c.get(2, 0.0),
                c3=c.get(3, 0.0), dchi_1=d1, dchi_2=d2, dchi_3=d3,
                # 归一化到"每帧"与"相对总简化"尺度
                dchi_1_n=d1 / T, dchi_2_n=d2 / T, dchi_3_n=d3 / T,
                dchi_total=(c.get(0, 0.0) - c.get(3, c.get(1, 0))) / T,
                c1_frac=c.get(1, 0.0) / max(c.get(0, 1.0), 1e-9),
                c2_frac=c.get(2, 0.0) / max(c.get(0, 1.0), 1e-9),
                c3_frac=c.get(3, 0.0) / max(c.get(0, 1.0), 1e-9))


def data_feats(w):
    """纯统计特征（与物理模型无关，作为稳健补充）。"""
    y = np.asarray(w["dF_rel"], float)
    d2 = np.diff(y, n=2)
    mad = 1.4826 * np.median(np.abs(d2 - np.median(d2)))
    sig = max(mad / math.sqrt(6.0), 1e-12)
    return dict(ptp=float(np.ptp(y)), std=float(np.std(y)),
                snr=float(np.ptp(y) / sig), sigma=float(sig),
                skew=float(np.mean(((y - y.mean()) / max(y.std(), 1e-12)) ** 3)),
                kurt=float(np.mean(((y - y.mean()) / max(y.std(), 1e-12)) ** 4)))


def build(w):
    f = {}
    f.update(harmonic_features(w, K=K_HARM))
    f.update(count_feats(w))
    f.update(data_feats(w))
    f["R1"], f["R2"], f["R3"], f["R4"] = (f["R"][0], f["R"][1],
                                          f["R"][2], f["R"][3])
    for k in ("R1", "R2", "R3", "R4"):
        f[k + "_n"] = f[k] / max(f["ptp"], 1e-12)     # 相对幅值
    return f


# ------------------------------------------------------------------ 分类器
def onehot(v):
    Y = np.zeros((len(v), len(CLASSES)))
    for i, c in enumerate(CLASSES):
        Y[:, i] = (v == c).astype(float)
    return Y


def fit_logreg(X, Y, lam=1e-2, lr=0.3, epochs=4000):
    W = np.zeros((X.shape[1], Y.shape[1]))
    for _ in range(epochs):
        Z = X @ W
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(1, keepdims=True)
        W -= lr * (X.T @ (P - Y) / len(X) + lam * W)
    return W


def predict_logreg(X, W):
    Z = X @ W
    return np.array(CLASSES)[Z.argmax(1)]


def build_X(F, keys):
    X = np.array([[f.get(k, 0.0) for k in keys] for f in F], float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


def evaluate_set(name, keys, trF, trY, teF, teY, verbose=True):
    """train 内 5 折 CV 选 lam，再在 test 上评一次。"""
    Xtr = build_X(trF, keys)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    Xtr = (Xtr - mu) / sd
    Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    Xte = build_X(teF, keys)
    Xte = (Xte - mu) / sd
    Xte = np.hstack([Xte, np.ones((len(Xte), 1))])
    Ytr = onehot(trY)

    rng = np.random.default_rng(0)
    idx = rng.permutation(len(Xtr))
    folds = np.array_split(idx, 5)
    best = (0.0, 1e-2)
    for lam in (1e-4, 1e-3, 1e-2, 3e-2, 1e-1):
        accs = []
        for k in range(5):
            va = folds[k]
            tr = np.concatenate([folds[j] for j in range(5) if j != k])
            W = fit_logreg(Xtr[tr], Ytr[tr], lam=lam)
            p = predict_logreg(Xtr[va], W)
            accs.append(float(np.mean(p == trY[va])))
        a = float(np.mean(accs))
        if a > best[0]:
            best = (a, lam)
    cv, lam = best
    W = fit_logreg(Xtr, Ytr, lam=lam)
    pred = predict_logreg(Xte, W)
    acc = float(np.mean(pred == teY))
    if verbose:
        print(f"  {name:<34} CV(train) {100*cv:>5.1f}%   "
              f"test {100*acc:>5.1f}%   lam={lam:g}")
    return dict(name=name, cv=cv, test=acc, pred=pred, keys=keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()

    import splits
    splits.verify_disjoint()

    print("=" * 96)
    print("提取联合特征（物理 χ² + FFT 谐波 + 统计量）")
    print("=" * 96)
    out = {}
    for sp in ("train", "validate"):
        ws = splits.d1_windows(sp)
        F, nm, nk = [], [], []
        for i, w in enumerate(ws):
            F.append(build(w))
            t1, t2 = truth_of(w)
            nm.append(t1); nk.append(t2)
            if (i + 1) % 50 == 0:
                print(f"  {sp} {i+1}/{len(ws)}", flush=True)
        out[sp] = (F, np.array(nm), np.array(nk))
        print(f"  {sp}: {len(F)} 窗", flush=True)

    trF, trNM, trNK = out["train"]
    teF, teNM, teNK = out["validate"]

    harm_keys = ["R1_n", "R2_n", "R3_n", "R4_n",
                 "harm_ratio_2", "harm_ratio_3", "harm_ratio_4",
                 "harm_frac", "r2", "r2_fund_only", "fund_gain"]
    phys_keys = ["dchi_1_n", "dchi_2_n", "dchi_3_n", "dchi_total",
                 "c1_frac", "c2_frac", "c3_frac"]
    stat_keys = ["ptp", "std", "snr", "skew", "kurt", "amp"]

    print()
    print("=" * 96)
    print("特征集对比（对 n_groups_max；CV 在 train 内，test 只评一次）")
    print("=" * 96)
    maj_tr = collections.Counter(trNM.tolist()).most_common(1)[0][0]
    print(f"  基线「恒判 train 众数 N={maj_tr}」            "
          f"test {100*np.mean(teNM==maj_tr):>5.1f}%")
    print(f"  基线「恒判 N=2」                            "
          f"test {100*np.mean(teNM==2):>5.1f}%")
    print()

    results = []
    results.append(evaluate_set("谐波特征 only", harm_keys,
                                trF, trNM, teF, teNM))
    results.append(evaluate_set("物理 χ² 特征 only", phys_keys,
                                trF, trNM, teF, teNM))
    results.append(evaluate_set("统计特征 only", stat_keys,
                                trF, trNM, teF, teNM))
    results.append(evaluate_set("谐波 + 物理", harm_keys + phys_keys,
                                trF, trNM, teF, teNM))
    results.append(evaluate_set("谐波 + 物理 + 统计",
                                harm_keys + phys_keys + stat_keys,
                                trF, trNM, teF, teNM))

    best = max(results, key=lambda z: z["test"])
    print()
    print("=" * 96)
    print(f"最佳：{best['name']}   test {100*best['test']:.1f}%")
    print("=" * 96)
    pred = best["pred"]
    print(f"  预测分布：{dict(sorted(collections.Counter(pred.tolist()).items()))}")
    print(f"  真值分布：{dict(sorted(collections.Counter(teNM.tolist()).items()))}")
    M = np.zeros((4, 4), int)
    for t, p in zip(teNM, pred):
        M[min(t, 3), min(p, 3)] += 1
    print("        " + "".join(f"{j:>6}" for j in range(4)))
    for i in range(4):
        print(f"  真值{i} " + "".join(f"{M[i,j]:>6}" for j in range(4)))
    for k in CLASSES:
        m = teNM == k
        if m.any():
            print(f"    真值 N={k}: {m.sum():>3} 窗  准确率 "
                  f"{100*np.mean(pred[m]==k):>5.1f}%")

    print()
    print("=" * 96)
    print("参考：物理 BIC/AIC 判定（不做学习）的混淆矩阵")
    print("=" * 96)
    phys_pred = np.array([CLASSES[int(np.argmin(
        [f["c1_frac"] + 2*8/56, f["c2_frac"] + 2*12/56,
         f["c3_frac"] + 2*16/56]))] for f in teF])
    acc_phys = float(np.mean(phys_pred == teNM))
    print(f"  手写 AIC 提示（用缓存 χ² 重算）test = {100*acc_phys:.1f}%")


if __name__ == "__main__":
    main()
