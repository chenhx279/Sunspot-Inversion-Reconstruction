# -*- coding: utf-8 -*-
"""
select_n.py —— 在 train split 上做 N 判定的模型选择，再一次性评估 test
====================================================================
为什么必须这样做
----------------
`improve_n2.py` 里我直接看了测试集所有组合的成绩再挑最好（50.9%），
这是**在测试集上调参**，属于乐观偏差。本脚本改为：

    1. 在 d1/train（165 窗）上跑 grid，按 train 准确率选模型
    2. 用选出的模型在 d1/test（279 窗）上评估一次
    3. 同时报出「恒判 N=1」基线，说明任务本身的难度下限

两个真值口径并列评估
--------------------
`n_groups_max`（数据自带）: 56 帧上的极值统计
    → 交叉表显示 190 个真值 N=2 的窗里 140 个在最强帧只有 1 群，
      所以这是**窗口长度造成的伪标签**，物理上不可从光变曲线判定。
`n_at_peak`（最强帧群数）: 窗内 a_total 最大那一帧的 n_groups
    → 物理上对应「观测条件最好时盘面上有几个群」，才是可判定的量。

用法：
    python spot_count/select_n.py
    python spot_count/select_n.py --rebuild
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
SIGMA_HAT = 1.05e-5        # 代码当前写死的值（estimate_sigma 恒被下限截断）
SIGMA_TRUE = 5.63e-6       # 无黑子帧实测（improve_n.py）
CACHE = os.path.join(_HERE, "_select_cache.json")
BASE_ORDS = (2, 3, 4)
RULES = ("bic", "aic", "pbic")
MIN_N_OPTS = (0, 1)


# ------------------------------------------------------------------ 真值口径
def truth_of(w):
    """返回两种口径的真值。"""
    ng = np.asarray(w["n_groups"], float)
    at = np.asarray(w["a_total"], float)
    has = ng > 0
    nmax = int(w["n_groups_max"])
    if not has.any() or at.size == 0:
        return nmax, 0
    i = int(np.argmax(at))
    return nmax, int(ng[i])


# ------------------------------------------------------------------ 缓存
def cache_split(split, phi, prof, bo, ao):
    import splits
    key = f"{split}_bo{bo}"
    if os.path.exists(CACHE):
        try:
            allc = json.load(open(CACHE, encoding="utf-8"))
        except Exception:
            allc = {}
    else:
        allc = {}
    wins = splits.d1_windows(split)
    if key in allc and allc[key].get("n") == len(wins):
        return allc, allc[key]["rows"]
    rows = []
    print(f"  计算 {split}/base_ord={bo} …", flush=True)
    for i, w in enumerate(wins):
        y = np.asarray(w["dF_rel"], float)
        B0 = np.asarray(w["B0"], float)
        L0 = np.asarray(w["L0"], float)
        r = counter.estimate(
            y, B0, L0, phi, n_max=NMAX,
            use_phi=prof["use_phi_default"], base_ord=bo, amp_ord=ao,
            area_bounds=prof["area_bounds"],
            sigma_floor=prof["sigma_floor"], base_bound=prof["base_bound"])
        tn, tp = truth_of(w)
        rows.append(dict(sid=w["sample_id"], T=int(y.size),
                         n_max=tn, n_peak=tp,
                         chi2={int(k): float(v) for k, v in r["chi2"].items()},
                         bo=bo, ao=ao))
        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(wins)}", flush=True)
    allc[key] = dict(n=len(wins), rows=rows)
    json.dump(allc, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)
    return allc, rows


# ------------------------------------------------------------------ 判定
def decide(rows, rule, min_n=0, sigma=SIGMA_HAT):
    sc2 = (SIGMA_HAT / float(sigma)) ** 2
    cand = tuple(range(min_n, NMAX + 1))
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
            else:                                    # profile BIC
                vals[n] = T * math.log(max(c2, 1e-12) / T) + k * math.log(T)
        nh.append(min(vals, key=vals.get) if vals else min_n)
    return np.array(nh)


def acc(rows, nh, key):
    t = np.array([r[key] for r in rows])
    return float(np.mean(t == nh)), t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    if a.rebuild and os.path.exists(CACHE):
        os.remove(CACHE)

    import splits
    splits.verify_disjoint()
    prof = config.profile("d1")
    phi = phi_mod.load(prof)

    print("=" * 94)
    print("阶段 1：在 train（165 窗）上做模型选择 —— 不碰测试集")
    print("=" * 94)
    cache = {}
    tr_rows = {}
    for bo in BASE_ORDS:
        cache, r = cache_split("train", phi, prof, bo, config.AMP_ORD)
        tr_rows[bo] = r

    grid = []
    for bo in BASE_ORDS:
        for rule in RULES:
            for mn in MIN_N_OPTS:
                nh = decide(tr_rows[bo], rule, mn)
                a_max, t_max = acc(tr_rows[bo], nh, "n_max")
                a_pk, t_pk = acc(tr_rows[bo], nh, "n_peak")
                # 选择依据：两种口径的均值（不偏向任何单一口径）
                obj = 0.5 * (a_max + a_pk)
                grid.append(dict(bo=bo, rule=rule, min_n=mn,
                                 a_max=a_max, a_pk=a_pk, obj=obj))
    grid.sort(key=lambda z: -z["obj"])
    print(f"  {'base_ord':>8} {'rule':>6} {'min_n':>6} "
          f"{'acc(n_groups_max)':>18} {'acc(最强帧)':>13} {'目标值':>8}")
    for g in grid:
        print(f"  {g['bo']:>8} {g['rule']:>6} {g['min_n']:>6} "
              f"{100*g['a_max']:>17.1f}% {100*g['a_pk']:>12.1f}% "
              f"{100*g['obj']:>7.1f}%")
    best = grid[0]
    print(f"\n  ★ train 上选定：base_ord={best['bo']}, rule={best['rule']}, "
          f"min_n={best['min_n']}  (train 目标值 {100*best['obj']:.1f}%)")

    print()
    print("=" * 94)
    print("阶段 2：在 test（279 窗）上评估一次")
    print("=" * 94)
    te_rows = {}
    for bo in BASE_ORDS:
        cache, r = cache_split("validate", phi, prof, bo, config.AMP_ORD)
        te_rows[bo] = r

    # 基线：恒判某个常数（说明任务本身的难度下限）
    for key, lab in (("n_max", "n_groups_max"), ("n_peak", "最强帧群数")):
        t = np.array([r[key] for r in te_rows[2]])
        d = collections.Counter(t.tolist())
        best_const = max(d, key=d.get)
        print(f"  基线「恒判 N={best_const}」  acc({lab}) = "
              f"{100*np.mean(t==best_const):.1f}%  分布 {dict(sorted(d.items()))}")
    print()

    print(f"  {'base_ord':>8} {'rule':>6} {'min_n':>6} "
          f"{'acc(n_groups_max)':>18} {'acc(最强帧)':>13}")
    for bo in BASE_ORDS:
        for rule in RULES:
            for mn in MIN_N_OPTS:
                nh = decide(te_rows[bo], rule, mn)
                a_max, _ = acc(te_rows[bo], nh, "n_max")
                a_pk, _ = acc(te_rows[bo], nh, "n_peak")
                mark = ""
                if (bo, rule, mn) == (best["bo"], best["rule"], best["min_n"]):
                    mark = "  ★(train 选出)"
                print(f"  {bo:>8} {rule:>6} {mn:>6} "
                      f"{100*a_max:>17.1f}% {100*a_pk:>12.1f}%{mark}")

    print()
    print("=" * 94)
    print("★ 选定模型在 test 上的详细结果")
    print("=" * 94)
    nh = decide(te_rows[best["bo"]], best["rule"], best["min_n"])
    for key, lab in (("n_max", "n_groups_max"), ("n_peak", "最强帧群数")):
        t = np.array([r[key] for r in te_rows[best["bo"]]])
        accv = float(np.mean(t == nh))
        mae = float(np.mean(np.abs(t - nh)))
        print(f"\n  口径 {lab}:  acc = {100*accv:.1f}%   MAE = {mae:.2f}")
        lim = max(t.max(), nh.max()) + 1
        M = np.zeros((lim, lim), int)
        for x, y in zip(t, nh):
            M[x, y] += 1
        print("        " + "".join(f"{j:>6}" for j in range(lim)))
        for i in range(lim):
            print(f"  真值{i} " + "".join(f"{M[i,j]:>6}" for j in range(lim)))
        for k in range(lim):
            m = t == k
            if m.any():
                print(f"    真值 N={k}: {m.sum():>3} 窗, 准确率 "
                      f"{100*np.mean(nh[m]==k):>5.1f}%")
    print(f"\n  预测分布：{dict(sorted(collections.Counter(nh.tolist()).items()))}")


if __name__ == "__main__":
    main()
