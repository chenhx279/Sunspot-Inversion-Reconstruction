# -*- coding: utf-8 -*-
"""
calibrate_penalty.py —— 用零假设标定模型比较的惩罚项（不碰标签、不碰测试集）
======================================================================
问题
----
`choose_n.py` 暴露了一个根本矛盾：

    train（活动期）最优 = AIC（2k）    → test 只有 39~49%
    test（极小期）最优 = BIC（k·lnT）  → test 60~62%
    而「恒判 N=1」在 test 上 73.1%

**没有任何配置能跨期泛化**。这说明不是选型问题，而是**惩罚项量纲不对**：
BIC/AIC 的罚项来自「残差是独立白噪声」的假设。实测不成立——
χ²/dof 中位仅 0.28，且弱信号窗里 Δχ² 远超白噪声理论值
（多余的源在吸收**相关残差**，即基线漂移/系统误差）。

正确做法：**实测**一个「假源」在纯噪声上能吸收多少 Δχ²，把这个值作为罚项。
这叫零假设标定（null calibration），完全不使用任何真值标签，也不碰测试集。

方法
----
1. 对每个 train 窗，拟合 N=0 基线，取残差 r（含真实的相关结构）。
2. 用**块自举**（block bootstrap，块长 = 相关时间）重排残差，
   得到与原序列相关结构相同、但**没有任何真实黑子信号**的替代序列
    ỹ = 基线 + r*。
3. 在 ỹ 上跑 `count.estimate`，记录
       Δχ²_k = χ²_{k-1} − χ²_k      （k = 1..3）
   这就是「加入第 k 个**假源**所吸收的 χ²」的零分布。
4. 取 Δχ²_k 的高分位（如 p90）作为第 k 个源的单位罚项 λ_k，
   判定改为  N̂ = argmin_N [ χ²_N + Σ_{k≤N} λ_k ]。
5. 只在 train 上检查该标定是否合理，然后**一次性**在 test 上报数。

用法：
    python spot_count/calibrate_penalty.py
    python spot_count/calibrate_penalty.py --rebuild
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
CACHE = os.path.join(_HERE, "_penalty_cache.json")


def truth_of(w):
    ng = np.asarray(w["n_groups"], float)
    at = np.asarray(w["a_total"], float)
    has = ng > 0
    nmax = int(w["n_groups_max"])
    if not has.any() or at.size == 0:
        return nmax, 0
    return nmax, int(ng[int(np.argmax(at))])


def block_bootstrap(r, rng, block=None):
    """
    块自举：按块长抽取原残差并拼接，保持短程相关结构。
    块长默认 sqrt(T)（经验值，兼顾相关结构与随机性）。
    """
    T = r.size
    block = block or max(2, int(round(math.sqrt(T))))
    n_blk = int(np.ceil(T / block))
    starts = rng.integers(0, max(T - block + 1, 1), size=n_blk)
    out = np.concatenate([r[s:s + block] for s in starts])
    return out[:T]


def baseline_fit(y, deg=2):
    tau = np.linspace(0.0, 1.0, y.size)
    X = np.vander(tau, deg + 1)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return X @ b


def run_null(split, prof, phi, n_surr=4, seed=0, quiet_only=True):
    """
    对 train 的每个窗生成 n_surr 个零假设替代序列，统计 Δχ² 的零分布。

    ⚠️ quiet_only 必须为 True：残差池只能取**无黑子帧**的残差。
       若从整窗残差做块自举，真实黑子的凹陷会被当作"假源"重放，
       零分布的尾部会被污染到几百甚至上千（实测 p90=238、p99=2700），
       据此标定出的罚项会把所有解压成 N=0。
    """
    key = f"null_{split}_{n_surr}_{'q' if quiet_only else 'all'}"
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

    # ---- 先累积"无黑子帧残差"池 ----
    pool = []
    geoms = []
    for w in ws:
        y = np.asarray(w["dF_rel"], float)
        ng = np.asarray(w["n_groups"], float)
        base = baseline_fit(y, prof["base_ord"])
        r = y - base
        quiet = np.isfinite(ng) & (ng == 0)
        if quiet_only and quiet.any():
            pool.append(r[quiet])
        elif not quiet_only:
            pool.append(r)
        geoms.append((w["sample_id"], y, np.asarray(w["B0"], float),
                      np.asarray(w["L0"], float), base,
                      bool((ng > 0).any())))
    pool = np.concatenate(pool) if pool else np.zeros(1)
    print(f"  残差池：{pool.size} 个无黑子帧残差"
          f"（{sum(1 for g in geoms if not g[5])}/{len(geoms)} 个窗完全无黑子）",
          flush=True)

    rng = np.random.default_rng(seed)
    d1l, d2l, d3l = [], [], []
    print(f"  生成零假设替代序列（{len(geoms)} 窗 × {n_surr}）…", flush=True)
    for i, (sid, y, B0, L0, base, has_spot) in enumerate(geoms):
        # 替代序列的基线取**静帧中位**（常数），避免多项式去追真实黑子凹陷；
        # 噪声从静帧残差池重采样 ⇒ 该序列既无离散源、又保留真实的相关噪声结构。
        y0 = y[np.isfinite(y)]
        quiet = y0[np.abs(y0 - np.median(y0)) < 3 * np.std(y0)]
        const = float(np.median(quiet if quiet.size else y0))
        for _ in range(n_surr):
            r_s = block_bootstrap(pool, rng)          # 从静帧池重采样
            ynull = const + r_s[:y.size]
            est = counter.estimate(
                ynull, B0, L0, phi, n_max=NMAX,
                use_phi=prof["use_phi_default"],
                base_ord=prof["base_ord"], amp_ord=prof["amp_ord"],
                area_bounds=prof["area_bounds"],
                sigma_floor=prof["sigma_floor"],
                base_bound=prof["base_bound"])
            c = est["chi2"]
            d1l.append(c.get(0, 0.0) - c.get(1, 0.0))
            d2l.append(c.get(1, 0.0) - c.get(2, c.get(1, 0.0)))
            d3l.append(c.get(2, c.get(1, 0.0)) - c.get(3, c.get(2, c.get(1, 0.0))))
        if (i + 1) % 40 == 0:
            print(f"    {i+1}/{len(geoms)}", flush=True)
    out = dict(d1=d1l, d2=d2l, d3=d3l)
    allc[key] = out
    json.dump(allc, open(CACHE, "w", encoding="utf-8"))
    return out


def decide_lambda(rows, lam, min_n=0):
    """N̂ = argmin_N [ χ²_N + Σ_{k≤N} λ_k ]，候选 min_n..NMAX。"""
    cum = [0.0]
    for v in lam:
        cum.append(cum[-1] + float(v))
    nh = []
    for r in rows:
        c = {int(k): float(v) for k, v in r["chi2"].items()}
        vals = {}
        for n in range(int(min_n), NMAX + 1):
            if n not in c:
                continue
            vals[n] = c[n] + cum[min(n, len(cum) - 1)]
        nh.append(min(vals, key=vals.get) if vals else int(min_n))
    return np.array(nh)


def load_chi2(split, prof, phi):
    """跑（或读缓存）该 split 的真实 χ²。"""
    key = f"chi2_{split}"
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
    print(f"  计算 {split} 的真实 χ²（{len(ws)} 窗）…", flush=True)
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
                         n_max=tn, n_peak=tp,
                         chi2={int(k): float(v)
                               for k, v in est["chi2"].items()}))
        if (i + 1) % 60 == 0:
            print(f"    {i+1}/{len(ws)}", flush=True)
    allc[key] = rows
    json.dump(allc, open(CACHE, "w", encoding="utf-8"))
    return rows


def acc(rows, nh, key):
    t = np.array([r[key] for r in rows])
    return float(np.mean(t == nh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-surr", type=int, default=4)
    ap.add_argument("--quantile", type=float, default=90.0,
                    help="零分布取第几分位作罚项（越高越保守）")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    if a.rebuild and os.path.exists(CACHE):
        os.remove(CACHE)

    import splits
    splits.verify_disjoint()
    prof = config.profile("d1")
    phi = phi_mod.load(prof)
    print(f"Φ.OCCLUDE={phi_mod.OCCLUDE}  base_ord={prof['base_ord']}")

    print()
    print("=" * 96)
    print("① 零假设标定：块自举残差 → 「假源」吸收的 Δχ² 分布")
    print("=" * 96)
    nul = run_null("train", prof, phi, n_surr=a.n_surr)
    lam = []
    for name, key in (("第1个假源", "d1"), ("第2个假源", "d2"), ("第3个假源", "d3")):
        v = np.asarray(nul[key], float)
        v = v[np.isfinite(v)]
        q = float(np.percentile(v, a.quantile))
        lam.append(q)
        print(f"  {name}: 中位 {np.median(v):7.2f}  p{a.quantile:.0f} {q:7.2f}  "
              f"p99 {np.percentile(v,99):7.2f}  max {v.max():7.2f}  (n={v.size})")
    print()
    print(f"  白噪声理论值：k·lnT = {math.log(56):.2f} 每源；AIC = 2 每源")
    print(f"  → 实测假源吸收量高出理论值 {lam[0]/math.log(56):.1f}×（第1个源）")
    print(f"  取值 λ = {[round(v,2) for v in lam]}")

    print()
    print("=" * 96)
    print("② 在 train 上选分位点与 min_n（不碰测试集）")
    print("=" * 96)
    tr = load_chi2("train", prof, phi)
    grid = []
    for q in (50, 60, 70, 80, 90):
        lamq = [float(np.percentile(np.asarray(nul[k], float), q))
                for k in ("d1", "d2", "d3")]
        for mn in (0, 1):
            nh = decide_lambda(tr, lamq, mn)
            grid.append(dict(q=q, mn=mn, lam=lamq,
                             a_pk=acc(tr, nh, "n_peak"),
                             a_max=acc(tr, nh, "n_max")))
    grid.sort(key=lambda z: -z["a_pk"])
    print(f"  {'quantile':>9} {'min_n':>6} {'λ1':>7} {'train acc(n_peak)':>18} "
          f"{'train acc(n_max)':>18}")
    for g in grid[:6]:
        print(f"  {g['q']:>9} {g['mn']:>6} {g['lam'][0]:>7.2f} "
              f"{100*g['a_pk']:>17.1f}% {100*g['a_max']:>17.1f}%")
    best = grid[0]
    lam = best["lam"]
    print(f"\n  ★ train 选出：quantile={best['q']}  min_n={best['mn']}  "
          f"λ={[round(v,2) for v in lam]}  train n_peak={100*best['a_pk']:.1f}%")

    print()
    print("=" * 96)
    print("③ 一次性在 test 上报数")
    print("=" * 96)
    te = load_chi2("validate", prof, phi)
    for key, lab in (("n_peak", "n_at_peak"), ("n_max", "n_groups_max")):
        t = np.array([r[key] for r in te])
        d = collections.Counter(t.tolist())
        bc = max(d, key=d.get)
        print(f"  基线「恒判 N={bc}」acc({lab}) = {100*np.mean(t==bc):.1f}%")
    nh = decide_lambda(te, lam, best["mn"])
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
    print("\n写入 config 的罚项：")
    print(json.dumps(dict(penalty_lambda=[round(v, 3) for v in lam],
                          quantile=int(best["q"]), min_n=int(best["mn"]),
                          n_surr=a.n_surr,
                          train_acc_n_peak=round(best["a_pk"], 4),
                          test_acc_n_peak=round(acc(te, nh, "n_peak"), 4),
                          test_acc_n_max=round(acc(te, nh, "n_max"), 4)),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
