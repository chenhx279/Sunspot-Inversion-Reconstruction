# -*- coding: utf-8 -*-
"""
improve_n.py —— 提升 N 识别准确率的实验台（只做测量与消融，不改核心模型）
=======================================================================
三个已确认的事实（见 `_fact.py` 输出）：

1. **d1 里不存在 N=0 的真值**（444 窗的 n_groups_max 最小为 1）。
   d1 的窗口是从「有黑子的日子」里构造的，所以「N=0」这个假设在本数据集上
   从不成立。当前 61.6% 的窗输出 N=0 ⇒ 必然判错。

2. **σ 被写死**：`count.estimate_sigma` 的返回值在 100% 的窗上都低于下限
   `SIGMA_OBS = 1.05e-5`，于是 σ 恒等于这个常数，与数据无关。
   而 χ²/dof 中位仅 0.46 ⇒ σ 高估约 1.47×，所有 Δχ² 被缩小 2.16×，
   BIC 的固定惩罚项相对变大 ⇒ 系统性偏向 N=0。

3. 预测 N=1 只有 3 个窗（真值有 45 个）⇒ N=1 几乎从不被选中。

本脚本做三件事：
  A. 用**无黑子帧**（n_groups == 0）实测真实噪声 σ_true，给出标定依据
  B. 一次遍历缓存 count 层各 N 的 χ²，然后离线评估多种判定规则
  C. 报告每条改进的边际贡献

用法：
    python spot_count/improve_n.py                # 全部 279 测试窗
    python spot_count/improve_n.py --limit 60
    python spot_count/improve_n.py --sigma q20    # 换另一种 σ 估计器
"""
import argparse
import collections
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

import config              # noqa: E402
import count as counter    # noqa: E402
import phi as phi_mod      # noqa: E402

NMAX = 3
_E8 = math.sqrt(6.0)


# ------------------------------------------------------------------ A. 真实噪声
def sigma_from_quiet_frames(wins, min_frames=8):
    """
    无黑子帧实测噪声：取窗口内 n_groups == 0 的帧，去线性趋势后求残差 RMS。
    这些帧上不存在黑子亏损，残差就是观测噪声（含仪器与处理误差）。
    返回 (中位 σ, 各窗 σ 列表, 参与统计的窗数)。
    """
    out = []
    for w in wins:
        ng = np.asarray(w["n_groups"], float)
        y = np.asarray(w["dF_rel"], float)
        ok = np.isfinite(y) & (ng == 0)
        if ok.sum() < min_frames:
            continue
        yy = y[ok]
        t = np.linspace(-1.0, 1.0, yy.size)
        A = np.vstack([np.ones_like(t), t]).T
        beta, *_ = np.linalg.lstsq(A, yy, rcond=None)
        r = yy - A @ beta
        # 稳健：用 MAD → σ（正态下 MAD*1.4826）
        mad = 1.4826 * np.median(np.abs(r - np.median(r)))
        if mad > 0:
            out.append(float(mad))
    return (float(np.median(out)) if out else float("nan"), out, len(out))


# ------------------------------------------------------------------ B. 缓存
def cache_count(wins, phi, prof, base_ord, amp_ord):
    """一次遍历缓存 count 层各 N 的 chi2（含 N=0 的纯基线）。"""
    rows = []
    for i, w in enumerate(wins):
        y = np.asarray(w["dF_rel"], float)
        B0 = np.asarray(w["B0"], float)
        L0 = np.asarray(w["L0"], float)
        r = counter.estimate(
            y, B0, L0, phi, n_max=NMAX,
            use_phi=prof["use_phi_default"],
            base_ord=base_ord, amp_ord=amp_ord,
            area_bounds=prof["area_bounds"],
            sigma_floor=prof["sigma_floor"],
            base_bound=prof["base_bound"])
        rows.append(dict(
            sid=w["sample_id"], T=int(y.size), n_true=int(w["n_groups_max"]),
            sigma=float(r["sigma_hat"]),
            chi2={int(k): float(v) for k, v in r["chi2"].items()},
            bo=base_ord, ao=amp_ord))
        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(wins)}", flush=True)
    return rows


# ------------------------------------------------------------------ C. 判定规则
def decide(rows, crit="bic", cand=(0, 1, 2, 3), sigma_scale=1.0,
           prior=None):
    """
    在候选集上取最小准则值。
      crit        : "bic"（k·lnT）或 "aic"（2k）
      sigma_scale : χ² 的缩放。δχ² = Σ(δr/σ)²，若真实 σ 是 σ̂/scale，
                    则 χ²_true = χ²_hat · scale²
      prior       : 可选 {N: log P(N)}，加到准则值上（负对数后验）
    """
    nh = []
    s2 = float(sigma_scale) ** 2
    for r in rows:
        vals = {}
        for n in cand:
            if n not in r["chi2"]:
                continue
            k = counter.n_params(n, r["bo"], r["ao"])
            pen = k * math.log(r["T"]) if crit == "bic" else 2.0 * k
            v = r["chi2"][n] * s2 + pen
            if prior and n in prior:
                v -= 2.0 * prior[n]
            vals[n] = v
        nh.append(min(vals, key=vals.get) if vals else 0)
    return np.array(nh)


def score(name, rows, nh):
    nt = np.array([r["n_true"] for r in rows])
    acc = float(np.mean(nt == nh))
    mae = float(np.mean(np.abs(nt - nh)))
    n0 = float(np.mean(nh == 0))
    m = nh > 0
    cond = float(np.mean(nt[m] == nh[m])) if m.any() else float("nan")
    print(f"  {name:<44} 准确率 {100*acc:>5.1f}%  MAE {mae:>4.2f}  "
          f"判0 {100*n0:>5.1f}%  出源窗 {100*cond:>5.1f}%")
    return dict(name=name, acc=acc, mae=mae, n0=n0, cond=cond)


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="validate", choices=["train", "validate"])
    a = ap.parse_args()

    import splits
    splits.verify_disjoint()

    # 无黑子帧标定要用两个 split 的全部窗（只用帧级 n_groups，不含任何评估信息）
    all_w = splits.d1_windows("train") + splits.d1_windows("validate")
    sig_t, per, nq = sigma_from_quiet_frames(all_w)
    print("=" * 96)
    print("A. 用无黑子帧实测真实噪声（n_groups == 0 的帧，去线性趋势后 MAD）")
    print("=" * 96)
    print(f"  参与统计的窗：{nq} / {len(all_w)}（其余窗没有 ≥8 个无黑子帧）")
    if per:
        print(f"  逐窗 σ 中位 = {sig_t:.3e}    p25 {np.percentile(per,25):.3e}  "
              f"p75 {np.percentile(per,75):.3e}")
    print(f"  当前代码写死的 σ  = {config.SIGMA_OBS:.3e}（estimate_sigma 恒被下限截断）")
    if per and sig_t > 0:
        ratio = config.SIGMA_OBS / sig_t
        print(f"  ⟹ σ̂ / σ_true = {ratio:.2f}×   所有 Δχ² 被缩小 {ratio**2:.2f}×")
        print(f"  ⟹ 等价于把 χ² 乘以 scale² = {(sig_t/config.SIGMA_OBS)**2:.3f}")

    wins = splits.d1_windows(a.split)
    if a.limit:
        wins = wins[:a.limit]
    nt = np.array([int(w["n_groups_max"]) for w in wins])
    print()
    print("=" * 96)
    print(f"B. 在 d1/{a.split} 的 {len(wins)} 窗上跑 count 层并缓存")
    print(f"   真值分布：{dict(sorted(collections.Counter(nt.tolist()).items()))}")
    print("=" * 96)
    prof = config.profile("d1")
    phi = phi_mod.load(prof)
    rows = cache_count(wins, phi, prof, config.BASE_ORD, config.AMP_ORD)

    scale_true = (sig_t / config.SIGMA_OBS) if (per and sig_t > 0) else 1.0
    # 经验先验：只用 train split 的 n_groups_max 分布（不碰测试集）
    if a.split == "validate":
        tr_ng = np.array([int(w["n_groups_max"])
                          for w in splits.d1_windows("train")])
        cnt = collections.Counter(tr_ng.tolist())
        tot = sum(cnt.values())
        n0 = float(np.mean(tr_ng == 0))
        prior = {k: math.log(cnt[k] / tot) for k in cnt}
        prior[0] = math.log(max(n0, 1e-6))
    else:
        prior = None

    print()
    print("=" * 96)
    print("C. 判定规则消融（同一批拟合，只改判定规则）")
    print("=" * 96)
    rows_out = []
    rows_out.append(score("S0 现状：BIC，候选 0..3",
                          rows, decide(rows, "bic", (0, 1, 2, 3))))
    print("  --- 改进 1：候选集去掉 N=0（d1 从无 N=0 窗）---")
    rows_out.append(score("S1  BIC，候选 1..3",
                          rows, decide(rows, "bic", (1, 2, 3))))
    print("  --- 改进 2：σ 按无黑子帧标定（scale² 修正 χ²）---")
    rows_out.append(score(f"S2  BIC，候选 0..3，σ×{scale_true:.2f}",
                          rows, decide(rows, "bic", (0, 1, 2, 3),
                                       sigma_scale=1.0 / scale_true)))
    rows_out.append(score(f"S3  BIC，候选 1..3，σ×{scale_true:.2f}",
                          rows, decide(rows, "bic", (1, 2, 3),
                                       sigma_scale=1.0 / scale_true)))
    print("  --- 改进 3：换准则 / 加经验先验 ---")
    rows_out.append(score("S4  AIC，候选 1..3",
                          rows, decide(rows, "aic", (1, 2, 3))))
    rows_out.append(score(f"S5  BIC，候选 1..3，σ×{scale_true:.2f}，+train 先验",
                          rows, decide(rows, "bic", (1, 2, 3),
                                       sigma_scale=1.0 / scale_true,
                                       prior=prior)))
    print("  --- 参照：全用 S3 规则的混淆矩阵 ---")
    nh3 = decide(rows, "bic", (1, 2, 3), sigma_scale=1.0 / scale_true)
    lim = max(nt.max(), nh3.max()) + 1
    M = np.zeros((lim, lim), int)
    for t, p in zip(nt, nh3):
        M[t, p] += 1
    print("        " + "".join(f"{j:>6}" for j in range(lim)))
    for i in range(lim):
        print(f"  真值{i} " + "".join(f"{M[i,j]:>6}" for j in range(lim)))

    print()
    print("=" * 96)
    print("排名")
    print("=" * 96)
    for r in sorted(rows_out, key=lambda z: -z["acc"]):
        print(f"  {r['name']:<44} {100*r['acc']:>5.1f}%")


if __name__ == "__main__":
    main()
