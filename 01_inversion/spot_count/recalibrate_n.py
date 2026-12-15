# -*- coding: utf-8 -*-
"""
recalibrate_n.py —— 经度口径改为 Stonyhurst + Φ 遮挡后，重新标定 N 判定
====================================================================
背景
----
本次做了两处**物理修正**（用户要求，且物理上必须）：

1. **Φ 遮挡**：背面（μ<0）黑子完全不可见，贡献为 0。
   修正前 Φ(μ<0) 为负值（μ=−0.87 → Φ=−2.33），等价于「黑子照亮日面」，
   让优化器用假的负光源吸掉基线漂移 —— 实测 32.7% 的窗因此解到背面。
2. **经度改用 Stonyhurst（CMD）**，并限制 |CMD@t0| ≤ LON_CMD_MAX（可见半球）。
   16 帧窗口仅 0.63 个自转周期，背面源本就不可检出。

这两处改变了 χ² 的地形，旧的判定阈值（base_ord=3 + AIC）不再是最优点。
本脚本**只在 train(165 窗) 上选配置，再在 test(279 窗) 上报一次**，
严格遵守不在测试集上调参。

用法：
    python spot_count/recalibrate_n.py
    python spot_count/recalibrate_n.py --rebuild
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

CACHE = os.path.join(_HERE, "_recal_cache.json")
NMAX = 3
BASE_ORDS = (2, 3)
RULES = ("aic", "bic")


def truth_of(w):
    ng = np.asarray(w["n_groups"], float)
    at = np.asarray(w["a_total"], float)
    has = ng > 0
    nmax = int(w["n_groups_max"])
    if not has.any() or at.size == 0:
        return nmax, 0
    return nmax, int(ng[int(np.argmax(at))])


def build(split, bo, phi, prof):
    key = f"{split}_bo{bo}"
    allc = {}
    if os.path.exists(CACHE):
        try:
            allc = json.load(open(CACHE, encoding="utf-8"))
        except Exception:
            allc = {}
    if key in allc:
        return allc, {int(k): float(v) for k, v in allc[key]["chi2"].items()} \
            if False else allc
    import splits
    ws = splits.d1_windows(split)
    print(f"  计算 {split}/base_ord={bo} …", flush=True)
    rows = []
    for i, w in enumerate(ws):
        y = np.asarray(w["dF_rel"], float)
        B0 = np.asarray(w["B0"], float)
        L0 = np.asarray(w["L0"], float)
        r = counter.estimate(
            y, B0, L0, phi, n_max=NMAX,
            use_phi=prof["use_phi_default"], base_ord=bo,
            amp_ord=prof["amp_ord"],
            area_bounds=prof["area_bounds"],
            sigma_floor=prof["sigma_floor"],
            base_bound=prof["base_bound"])
        tn, tp = truth_of(w)
        rows.append(dict(sid=w["sample_id"], T=int(y.size),
                         n_max=tn, n_peak=tp,
                         chi2={int(k): float(v)
                               for k, v in r["chi2"].items()}))
        if (i + 1) % 60 == 0:
            print(f"    {i+1}/{len(ws)}", flush=True)
    allc[key] = dict(n=len(ws), rows=rows, bo=bo)
    json.dump(allc, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)
    return allc, allc


def decide(rows, bo, rule, min_n=1, ao=1):
    cand = tuple(range(min_n, NMAX + 1))
    nh = []
    for r in rows:
        c = {int(k): float(v) for k, v in r["chi2"].items()}
        T = r["T"]
        vals = {}
        for n in cand:
            if n not in c:
                continue
            k = counter.n_params(n, bo, ao)
            vals[n] = c[n] + (k * math.log(T) if rule == "bic" else 2.0 * k)
        nh.append(min(vals, key=vals.get) if vals else min_n)
    return np.array(nh)


def acc(rows, nh, key):
    t = np.array([r[key] for r in rows])
    return float(np.mean(t == nh))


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
    print(f"Φ.OCCLUDE={phi_mod.OCCLUDE}  LON_CMD_MAX={config.LON_CMD_MAX}"
          f"  GRID_CMD={len(config.GRID_CMD)} 点")

    cache = {}
    for sp in ("train", "validate"):
        for bo in BASE_ORDS:
            cache, _ = build(sp, bo, phi, prof)
    tr = {bo: cache[f"train_bo{bo}"]["rows"] for bo in BASE_ORDS}
    te = {bo: cache[f"validate_bo{bo}"]["rows"] for bo in BASE_ORDS}

    print()
    print("=" * 92)
    print("阶段 1：只在 train（165 窗）上选配置")
    print("=" * 92)
    grid = []
    for bo in BASE_ORDS:
        for rule in RULES:
            nh = decide(tr[bo], bo, rule)
            am = acc(tr[bo], nh, "n_max")
            ap = acc(tr[bo], nh, "n_peak")
            grid.append(dict(bo=bo, rule=rule, a_max=am, a_pk=ap,
                             obj=0.5 * (am + ap)))
    grid.sort(key=lambda z: -z["obj"])
    print(f"  {'base_ord':>8} {'rule':>6} {'train acc(n_max)':>18} {'train acc(最强帧)':>18} {'目标值':>8}")
    for g in grid:
        print(f"  {g['bo']:>8} {g['rule']:>6} {100*g['a_max']:>17.1f}% "
              f"{100*g['a_pk']:>17.1f}% {100*g['obj']:>7.1f}%")
    best = grid[0]
    print(f"\n  ★ train 选出：base_ord={best['bo']}  rule={best['rule']}")

    print()
    print("=" * 92)
    print("阶段 2：在 test（279 窗）上评估一次")
    print("=" * 92)
    for key, lab in (("n_max", "n_groups_max"), ("n_peak", "最强帧群数")):
        t = np.array([r[key] for r in te[2]])
        d = collections.Counter(t.tolist())
        bc = max(d, key=d.get)
        print(f"  基线「恒判 N={bc}」 acc({lab}) = {100*np.mean(t==bc):.1f}%  "
              f"分布 {dict(sorted(d.items()))}")
    print()
    print(f"  {'base_ord':>8} {'rule':>6} {'test acc(n_max)':>17} {'test acc(最强帧)':>17}")
    for bo in BASE_ORDS:
        for rule in RULES:
            nh = decide(te[bo], bo, rule)
            mark = " ★" if (bo == best["bo"] and rule == best["rule"]) else ""
            print(f"  {bo:>8} {rule:>6} {100*acc(te[bo], nh, 'n_max'):>16.1f}% "
                  f"{100*acc(te[bo], nh, 'n_peak'):>16.1f}%{mark}")

    print()
    print("=" * 92)
    print("★ 选定配置在 test 上的混淆矩阵")
    print("=" * 92)
    nh = decide(te[best["bo"]], best["bo"], best["rule"])
    t = np.array([r["n_max"] for r in te[best["bo"]]])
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
            print(f"    真值 N={k}: {m.sum():>3} 窗, 准确率 {100*np.mean(nh[m]==k):>5.1f}%")
    print(f"  预测分布：{dict(sorted(collections.Counter(nh.tolist()).items()))}")

    print()
    print("=" * 92)
    print("对照：本次物理修正前后的 test 成绩")
    print("=" * 92)
    print(f"  修正前（Φ 无遮挡 + Λ∈[0,360)，base_ord=3+AIC）：50.9%")
    print(f"  修正后（Φ 遮挡   + CMD∈[−{config.LON_CMD_MAX:.0f},{config.LON_CMD_MAX:.0f}]，"
          f"base_ord={best['bo']}+{best['rule'].upper()}）："
          f"{100*acc(te[best['bo']], nh, 'n_max'):.1f}%")
    print("  ⚠️ 修正前的 50.9% 是在**本测试集**上比较后选出的（乐观），")
    print("     且依赖 Φ<0 这一非物理自由度。两者不可直接比较。")


if __name__ == "__main__":
    main()
