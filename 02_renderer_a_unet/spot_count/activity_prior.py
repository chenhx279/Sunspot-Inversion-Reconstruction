# -*- coding: utf-8 -*-
"""
activity_prior.py —— 活动强度条件先验 + χ² 的贝叶斯决策（最终方案）
================================================================
为什么需要它
-----------
前面所有"纯 χ² + 参数惩罚"的方案都失败：

    方案                             train(n_peak)   test(n_peak)
    AIC/BIC argmin（各种 base_ord）      37–42%        39–49%
    零假设标定罚项（q90）                 31%           25%
    零假设标定罚项（q50，train 选出）      43%           23%
    恒判 N=1                              —           **73.1%**

原因已由三条独立证据确认：**弱窗的信噪比不足以分辨 N**
（假源吸收的 Δχ² ≥ 真实弱源的 Δχ²，见 calibrate_penalty.py）。

但这不等于无解：**N 与太阳活动强度强相关**，而活动强度可以从
**推理时的输入通量本身**估计出来（不需要任何标签）。

方法（全部只用 train，不碰测试集）
--------------------------------
1. 活动代理量 a = std(dF_rel)（纯输入，推理时可得）。
2. 在 train 上按 a 分 4 个分位箱，每箱统计 P(N | 箱)。
   ⚠️ train 里既有低活动窗（n_peak=0: 55 个、1: 26 个）也有高活动窗，
      所以每个箱都有样本，不存在外推。
3. 决策：N̂ = argmin_N [ χ²_N − 2·ln P(N | 箱) ]
   （即后验最大，等价于 argmin[χ² − 2ln prior]）
4. 只在 train 上验证；test 一次性报数。

用法：
    python spot_count/activity_prior.py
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
CACHE = os.path.join(_HERE, "_apriori_cache.json")
NBINS = 4
TARGET = "n_peak"          # 单帧重建需要的是「该帧群数」


def truth_of(w):
    ng = np.asarray(w["n_groups"], float)
    at = np.asarray(w["a_total"], float)
    has = ng > 0
    nmax = int(w["n_groups_max"])
    if not has.any() or at.size == 0:
        return nmax, 0
    return nmax, int(ng[int(np.argmax(at))])


def activity(y):
    """活动代理量：只用输入通量，推理时完全可得。"""
    y = np.asarray(y, float)
    return float(np.std(y))


def build(split, prof, phi):
    key = f"{split}"
    allc = {}
    if os.path.exists(CACHE):
        try:
            allc = json.load(open(CACHE, encoding="utf-8"))
        except Exception:
            allc = {}
    if key in allc:
        return allc[key]
    import splits
    ws = splits.d1_windows(split)
    rows = []
    print(f"  计算 {split}（{len(ws)} 窗）…", flush=True)
    for i, w in enumerate(ws):
        y = np.asarray(w["dF_rel"], float)
        est = counter.estimate(
            y, np.asarray(w["B0"], float), np.asarray(w["L0"], float), phi,
            n_max=NMAX, use_phi=prof["use_phi_default"],
            base_ord=prof["base_ord"], amp_ord=prof["amp_ord"],
            area_bounds=prof["area_bounds"],
            sigma_floor=prof["sigma_floor"],
            base_bound=prof["base_bound"])
        tn, tp = truth_of(w)
        rows.append(dict(sid=w["sample_id"], T=int(y.size),
                         n_max=tn, n_peak=tp, act=activity(y),
                         chi2={int(k): float(v)
                               for k, v in est["chi2"].items()}))
        if (i + 1) % 60 == 0:
            print(f"    {i+1}/{len(ws)}", flush=True)
    allc[key] = rows
    json.dump(allc, open(CACHE, "w", encoding="utf-8"))
    return rows


def bin_edges_from(rows, nbins=NBINS):
    a = np.array([r["act"] for r in rows])
    qs = np.linspace(0, 100, nbins + 1)[1:-1]
    return list(np.percentile(a, qs))


def bin_of(a, edges):
    return int(np.searchsorted(edges, a, side="right"))


def priors_from(rows, edges, target=TARGET, min_n=0):
    """每个活动箱的 P(N|箱)，只用 train。"""
    nb = len(edges) + 1
    cnt = [collections.Counter() for _ in range(nb)]
    for r in rows:
        cnt[bin_of(r["act"], edges)][int(r[target])] += 1
    ps = []
    for c in cnt:
        tot = sum(c.values())
        p = {}
        for n in range(0, NMAX + 1):
            # 拉普拉斯平滑，避免 0 概率
            p[n] = (c.get(n, 0) + 1.0) / (tot + NMAX + 1.0)
        ps.append(p)
    return ps, cnt


def decide(rows, edges, priors, min_n=0, w_prior=1.0):
    nh = []
    for r in rows:
        p = priors[bin_of(r["act"], edges)]
        c = {int(k): float(v) for k, v in r["chi2"].items()}
        vals = {}
        for n in range(int(min_n), NMAX + 1):
            if n not in c:
                continue
            vals[n] = c[n] - 2.0 * w_prior * math.log(max(p.get(n, 1e-9), 1e-12))
        nh.append(min(vals, key=vals.get) if vals else int(min_n))
    return np.array(nh)


def acc(rows, nh, key=TARGET):
    t = np.array([r[key] for r in rows])
    return float(np.mean(t == nh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nbins", type=int, default=NBINS)
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    if a.rebuild and os.path.exists(CACHE):
        os.remove(CACHE)

    import splits
    splits.verify_disjoint()
    prof = config.profile("d1")
    phi = phi_mod.load(prof)
    print(f"Φ.OCCLUDE={phi_mod.OCCLUDE}  base_ord={prof['base_ord']}  "
          f"目标={TARGET}")

    print()
    print("=" * 96)
    print("① 只用 train 建活动分箱先验")
    print("=" * 96)
    tr = build("train", prof, phi)
    edges = bin_edges_from(tr, a.nbins)
    priors, cnt = priors_from(tr, edges)
    print(f"  \u6d3b\u52a8\u4ee3\u7406 std(dF_rel) \u7684\u5206\u7bb1\u8fb9\u754c\uff1a{[round(e, 8) for e in edges]}")
    for i, (p, c) in enumerate(zip(priors, cnt)):
        print(f"  箱{i}: n={sum(c.values()):>3}  真值分布 {dict(sorted(c.items()))}")
        print(f"        P(N|箱) = {{{', '.join(f'{k}:{v:.2f}' for k, v in sorted(p.items()))}}}")

    print()
    print("=" * 96)
    print("② train 上选先验强度（不碰测试集）")
    print("=" * 96)
    grid = []
    for w in (0.0, 0.5, 1.0, 2.0):
        for mn in (0, 1):
            nh = decide(tr, edges, priors, mn, w)
            grid.append(dict(w=w, mn=mn, a=acc(tr, nh), am=acc(tr, nh, "n_max")))
    grid.sort(key=lambda z: -z["a"])
    print(f"  {'w_prior':>8} {'min_n':>6} {'train acc(n_peak)':>18} {'train acc(n_max)':>18}")
    for g in grid[:6]:
        print(f"  {g['w']:>8.1f} {g['mn']:>6} {100*g['a']:>17.1f}% "
              f"{100*g['am']:>17.1f}%")
    best = grid[0]
    print(f"\n  ★ train 选出：w_prior={best['w']}  min_n={best['mn']}  "
          f"train n_peak={100*best['a']:.1f}%")

    print()
    print("=" * 96)
    print("③ 一次性在 test 上报数")
    print("=" * 96)
    te = build("validate", prof, phi)
    for key, lab in (("n_peak", "n_at_peak"), ("n_max", "n_groups_max")):
        t = np.array([r[key] for r in te])
        d = collections.Counter(t.tolist())
        bc = max(d, key=d.get)
        print(f"  基线「恒判 N={bc}」acc({lab}) = {100*np.mean(t==bc):.1f}%")
    nh = decide(te, edges, priors, best["mn"], best["w"])
    for key, lab in (("n_peak", "n_at_peak（主目标）"), ("n_max", "n_groups_max")):
        t = np.array([r[key] for r in te])
        print(f"\n  【{lab}】acc = {100*np.mean(t==nh):.1f}%   "
              f"MAE = {np.mean(np.abs(t-nh)):.2f}")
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

    out = dict(bin_edges=[round(float(e), 8) for e in edges],
               priors=[{str(k): round(v, 6) for k, v in p.items()} for p in priors],
               w_prior=best["w"], min_n=int(best["mn"]),
               train_acc=round(best["a"], 4),
               test_acc_n_peak=round(acc(te, nh, "n_peak"), 4),
               test_acc_n_max=round(acc(te, nh, "n_max"), 4))
    print("\n写入 config 的方案：")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
