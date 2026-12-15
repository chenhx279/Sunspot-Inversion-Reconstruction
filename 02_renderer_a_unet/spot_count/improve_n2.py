# -*- coding: utf-8 -*-
"""
improve_n2.py —— 第二组 N 判定改进实验：profile 似然 + 高阶基线
=============================================================
`improve_n.py` 的关键发现（矛盾点）：

  · 无黑子帧实测 σ_true = 5.63e-6，而代码写死的 σ̂ = 1.05e-5（大 1.87×）
  · 但把 σ 改成真值后准确率**下降**（S1 48.4% → S3 36.6%），且大量真值 N=2
    被推成 N=3（90/190）

这个组合只能有一个解释：**残差不是独立同分布白噪声**。若为白噪声，修正 σ 后
增加 4 个参数平均只降低 χ²≈4，远小于 BIC 罚项 4·ln56=16.1；实测却有近半数窗
超过该阈值 ⇒ 多余自由度在拟合**未被基线段描述的结构**（滚动中位基线的残余、
窗口内活动演化等）。也就是说：二次基线不够，第三/四个源被用来"补背景"。

本脚本验证两条对策：

  A. **profile 似然 BIC**：不预设 σ，每个 N 各自用 ML 估 σ̂_N² = SS_N/T。
     BIC_N = T·ln(SS_N/T) + k_N·ln T
     这消除了 σ 标定这个任意常数，也自动反映"更多参数总能降低 SS"。
  B. **提高基线阶数** base_ord = 2/3/4/5：把背景结构交给基线，而不是让源去补。

用法：
    python spot_count/improve_n2.py                 # 全部 279 测试窗
    python spot_count/improve_n2.py --limit 60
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

import config              # noqa: E402
import count as counter    # noqa: E402
import phi as phi_mod      # noqa: E402

NMAX = 3
CACHE = os.path.join(_HERE, "_improve_cache.json")
SIGMA_HAT = 1.05e-5        # 代码当前写死的值
SIGMA_TRUE = 5.63e-6       # improve_n.py 用无黑子帧实测


def cache_count(wins, phi, prof, base_ord, amp_ord):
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
        rows.append(dict(sid=w["sample_id"], T=int(y.size),
                         n_true=int(w["n_groups_max"]),
                         chi2={int(k): float(v) for k, v in r["chi2"].items()},
                         bo=base_ord, ao=amp_ord))
        if (i + 1) % 50 == 0:
            print(f"    base_ord={base_ord}  {i+1}/{len(wins)}", flush=True)
    return rows


def load_or_build(wins, phi, prof, ne):
    """按 (base_ord) 分组缓存到磁盘，避免重复计算。"""
    allc = {}
    if os.path.exists(CACHE):
        try:
            allc = json.load(open(CACHE, encoding="utf-8"))
        except Exception:
            allc = {}
    changed = False
    for bo in (2, 3, 4, 5):
        key = f"bo{bo}"
        if key in allc and allc[key].get("n") == ne:
            continue
        if bo in (2, 3, 4, 5):
            if bo == 2:
                print(f"  计算 base_ord={bo}（AMP_ORD={config.AMP_ORD}）…",
                      flush=True)
            else:
                print(f"  计算 base_ord={bo}（AMP_ORD={config.AMP_ORD}）…",
                      flush=True)
        allc[key] = dict(n=ne,
                         rows=cache_count(wins, phi, prof, bo,
                                          config.AMP_ORD))
        changed = True
    if changed:
        json.dump(allc, open(CACHE, "w", encoding="utf-8"),
                  ensure_ascii=False)
        print(f"  缓存 -> {os.path.basename(CACHE)}")
    return allc


# ------------------------------------------------------------------ 判定规则
def decide(rows, rule, cand=(1, 2, 3), sigma=1.0):
    """
    rule:
      "bic"      : χ²_σ + k·lnT           （预设 σ）
      "aic"      : χ²_σ + 2k
      "pbic"     : T·ln(χ²/T) + k·lnT     （profile：σ 每模型重估，尺度无关）
      "paic"     : T·ln(χ²/T) + 2k
    chi2 里已含 1/σ̂²，换成任意 sigma 只需乘 (σ̂/sigma)²。
    """
    sc2 = (SIGMA_HAT / float(sigma)) ** 2
    nh = []
    for r in rows:
        T = r["T"]
        vals = {}
        for n in cand:
            c2 = r["chi2"].get(n)
            if c2 is None:
                continue
            k = counter.n_params(n, r["bo"], r["ao"])
            if rule == "bic":
                vals[n] = c2 * sc2 + k * math.log(T)
            elif rule == "aic":
                vals[n] = c2 * sc2 + 2.0 * k
            elif rule == "pbic":
                vals[n] = T * math.log(max(c2, 1e-12) / T) + k * math.log(T)
            elif rule == "paic":
                vals[n] = T * math.log(max(c2, 1e-12) / T) + 2.0 * k
            else:
                raise ValueError(rule)
        nh.append(min(vals, key=vals.get) if vals else 0)
    return np.array(nh)


def score(name, rows, nh, quiet=False):
    nt = np.array([r["n_true"] for r in rows])
    acc = float(np.mean(nt == nh))
    mae = float(np.mean(np.abs(nt - nh)))
    m = nh > 0
    cond = float(np.mean(nt[m] == nh[m])) if m.any() else float("nan")
    if not quiet:
        print(f"  {name:<40} 准确率 {100*acc:>5.1f}%  MAE {mae:>4.2f}  "
              f"判N=1 {100*np.mean(nh==1):>5.1f}%  出源窗 {100*cond:>5.1f}%")
    return dict(name=name, acc=acc, mae=mae, cond=cond)


def confmat(rows, nh):
    nt = np.array([r["n_true"] for r in rows])
    lim = max(nt.max(), nh.max()) + 1
    M = np.zeros((lim, lim), int)
    for t, p in zip(nt, nh):
        M[t, p] += 1
    print("        " + "".join(f"{j:>6}" for j in range(lim)))
    for i in range(lim):
        print(f"  真值{i} " + "".join(f"{M[i,j]:>6}" for j in range(lim)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rebuild", action="store_true", help="忽略磁盘缓存")
    a = ap.parse_args()
    if a.rebuild and os.path.exists(CACHE):
        os.remove(CACHE)

    import splits
    splits.verify_disjoint()
    wins = splits.d1_windows(splits.TEST)
    if a.limit:
        wins = wins[:a.limit]
    nt = np.array([int(w["n_groups_max"]) for w in wins])
    prof = config.profile("d1")
    phi = phi_mod.load(prof)

    print("=" * 92)
    print(f"在 {len(wins)} 个测试窗上跑 base_ord = 2/3/4/5 的 count 层")
    print(f"真值分布 {dict(sorted(collections.Counter(nt.tolist()).items()))}"
          "   候选集固定为 1..3（d1 从无 N=0 窗）")
    print("=" * 92)
    allc = load_or_build(wins, phi, prof, len(wins))

    rows_by_bo = {bo: allc[f"bo{bo}"]["rows"] for bo in (2, 3, 4, 5)}

    print()
    print("=" * 92)
    print("A/B 联合消融：基线阶数 × 判定规则")
    print("=" * 92)
    print(f"  {'base_ord':>8} {'BIC(σ̂=1.05e-5)':>16} {'BIC(σ_true)':>14} "
          f"{'AIC(σ̂)':>10} {'profile-BIC':>13} {'profile-AIC':>13}")
    best = None
    for bo in (2, 3, 4, 5):
        rr = rows_by_bo[bo]
        accs = []
        for rule, sg in (("bic", SIGMA_HAT), ("bic", SIGMA_TRUE),
                         ("aic", SIGMA_HAT), ("pbic", SIGMA_HAT),
                         ("paic", SIGMA_HAT)):
            nh = decide(rr, rule, (1, 2, 3), sigma=sg)
            s = score("", rr, nh, quiet=True)
            accs.append(s["acc"])
            if best is None or s["acc"] > best[0]:
                best = (s["acc"], bo, rule, sg, s, nh)
        print(f"  {bo:>8} " + "".join(f"{100*v:>15.1f}%" if i == 0
                                      else f"{100*v:>13.1f}%" if i == 1
                                      else f"{100*v:>9.1f}%" if i == 2
                                      else f"{100*v:>12.1f}%"
                                      for i, v in enumerate(accs)))

    print()
    print("=" * 92)
    print("BEST 组合的混淆矩阵")
    print("=" * 92)
    acc, bo, rule, sg, s, nh = best
    print(f"  base_ord={bo}  rule={rule}  sigma={sg:.2e}  准确率 {100*acc:.1f}%  "
          f"MAE {s['mae']:.2f}")
    confmat(rows_by_bo[bo], nh)

    print()
    print("=" * 92)
    print("按真值 N 的明细（BEST 组合）")
    print("=" * 92)
    rr = rows_by_bo[bo]
    for k in (1, 2, 3):
        m = nt == k
        if not m.any():
            continue
        d = collections.Counter(nh[m].tolist())
        print(f"  真值 N={k}: {m.sum():>3} 窗  预测分布 "
              f"{dict(sorted(d.items()))}  准确率 {100*np.mean(nh[m]==k):.1f}%")

    print()
    print("提示：若 BEST 的 base_ord > 2，说明二次基线确实把背景残余留给了源参数。")


if __name__ == "__main__":
    main()
