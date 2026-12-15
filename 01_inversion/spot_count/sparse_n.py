# -*- coding: utf-8 -*-
"""
sparse_n.py —— 「让黑子数尽可能少」的显式惩罚扫描
==============================================
动机
----
白光一维光变曲线对 N 的辨识力很弱（见 report §11：零假设标定下
「假源」吸收的 Δχ² 与真实弱源同量级）。既然无法可靠判定 N，
更稳妥的策略是**显式偏向稀疏**：宁可少画一个源，也不要多画。

做法
----
在模型比较准则上加一个额外的 N 惩罚：

    N̂ = argmin_N [ χ²_N + k_N · lnT（BIC）或 2·k_N（AIC） + λ_N · N ]

λ_N = `--n-penalty`（对应 `config.N_PENALTY`）。λ_N 越大 → N 越小。

本脚本
------
在 train(165 窗) 上扫 λ_N，报告每个取值下的：
  · 平均 N̂（稀疏性，越小越少）
  · n_at_peak 准确率（**单帧重建真正需要的目标**）
  · n_groups_max 准确率（56 天极值，仅参考）
  · 过检率 / 漏检率
  · 「要不要画黑子」二分类准确率
然后在 **train 上选**一个 λ_N，test 只报一次。

用法：
    python spot_count/sparse_n.py
    python spot_count/sparse_n.py --rebuild
    python spot_count/sparse_n.py --target acc      # 按准确率选（默认）
    python spot_count/sparse_n.py --target sparse   # 按最稀疏（在准确率不降的前提下）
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

NMAX = 3
CACHE = os.path.join(_HERE, "_sparse_cache.json")
LAMBDAS = (0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0, 1e9)


def truth_of(w):
    ng = np.asarray(w["n_groups"], float)
    at = np.asarray(w["a_total"], float)
    has = ng > 0
    nmax = int(w["n_groups_max"])
    if not has.any() or at.size == 0:
        return nmax, 0
    return nmax, int(ng[int(np.argmax(at))])


def build(split, prof, phi):
    allc = {}
    if os.path.exists(CACHE):
        try:
            allc = json.load(open(CACHE, encoding="utf-8"))
        except Exception:
            allc = {}
    if split in allc:
        return allc[split]
    import splits
    ws = splits.d1_windows(split)
    rows = []
    print(f"  计算 {split}（{len(ws)} 窗）…", flush=True)
    for i, w in enumerate(ws):
        y = np.asarray(w["dF_rel"], float)
        r = counter.estimate(
            y, np.asarray(w["B0"], float), np.asarray(w["L0"], float), phi,
            n_max=NMAX, use_phi=prof["use_phi_default"],
            base_ord=prof["base_ord"], amp_ord=prof["amp_ord"],
            area_bounds=prof["area_bounds"],
            sigma_floor=prof["sigma_floor"],
            base_bound=prof["base_bound"],
            criterion=prof["criterion"], min_n=prof["min_n"],
            n_starts=config.N_STARTS)
        tn, tp = truth_of(w)
        rows.append(dict(sid=w["sample_id"], T=int(y.size),
                         n_max=tn, n_peak=tp,
                         chi2={int(k): float(v)
                               for k, v in r["chi2"].items()}))
        if (i + 1) % 60 == 0:
            print(f"    {i+1}/{len(ws)}", flush=True)
    allc[split] = rows
    json.dump(allc, open(CACHE, "w", encoding="utf-8"))
    return rows


def decide(rows, lam, criterion="aic", min_n=1, base_ord=2, amp_ord=1):
    """N̂ = argmin_N [ χ²_N + pen(k_N) + lam·N ]，候选 min_n..NMAX。"""
    nh = []
    for r in rows:
        c = {int(k): float(v) for k, v in r["chi2"].items()}
        T = r["T"]
        vals = {}
        for n in range(int(min_n), NMAX + 1):
            if n not in c:
                continue
            k = counter.n_params(n, base_ord, amp_ord)
            pen = k * math.log(T) if criterion == "bic" else 2.0 * k
            # N=min_n 那一档不加额外罚（只有"多出来的源"才罚）
            extra = float(lam) * max(0, n - int(min_n))
            vals[n] = c[n] + pen + extra
        nh.append(min(vals, key=vals.get) if vals else int(min_n))
    return np.array(nh)


def metrics(rows, nh):
    tmax = np.array([r["n_max"] for r in rows])
    tpk = np.array([r["n_peak"] for r in rows])
    return dict(
        mean_n=float(nh.mean()),
        acc_peak=float(np.mean(nh == tpk)),
        mae_peak=float(np.mean(np.abs(nh - tpk))),
        acc_max=float(np.mean(nh == tmax)),
        over=float(np.mean(nh > tmax)),
        under=float(np.mean(nh < tmax)),
        has_spot=float(np.mean((nh > 0) == (tpk > 0))),
        dist={int(k): int(v) for k, v in zip(*np.unique(nh, return_counts=True))},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--target", default="acc", choices=["acc", "sparse"])
    a = ap.parse_args()
    if a.rebuild and os.path.exists(CACHE):
        os.remove(CACHE)

    import splits
    splits.verify_disjoint()
    prof = config.profile("d1")
    import phi as phi_mod
    phi = phi_mod.load(prof)
    print(f"准则={prof['criterion']}  base_ord={prof['base_ord']}  "
          f"min_n={prof['min_n']}  N_STARTS={config.N_STARTS}")

    tr = build("train", prof, phi)
    te = build("validate", prof, phi)
    print(f"train {len(tr)} 窗 / test {len(te)} 窗")

    kw = dict(criterion=prof["criterion"], min_n=prof["min_n"],
              base_ord=prof["base_ord"], amp_ord=prof["amp_ord"])

    print()
    print("=" * 104)
    print("① 只在 train 上扫 λ_N")
    print("=" * 104)
    print(f"  {'λ_N':>8} {'平均N':>7} {'acc(n_peak)':>12} {'MAE':>6} "
          f"{'acc(n_max)':>11} {'过检':>7} {'漏检':>7} {'有无黑子':>9}")
    trm = {}
    for lam in LAMBDAS:
        nh = decide(tr, lam, **kw)
        m = metrics(tr, nh)
        trm[lam] = m
        print(f"  {lam:>8.0f} {m['mean_n']:>7.2f} {100*m['acc_peak']:>11.1f}% "
              f"{m['mae_peak']:>6.2f} {100*m['acc_max']:>10.1f}% "
              f"{100*m['over']:>6.1f}% {100*m['under']:>6.1f}% "
              f"{100*m['has_spot']:>8.1f}%")
    print()
    print(f"  train 真值 n_peak 分布："
          f"{dict(sorted(collections.Counter([r['n_peak'] for r in tr]).items()))}")

    if a.target == "acc":
        best = max(LAMBDAS, key=lambda l: trm[l]["acc_peak"])
        why = "train acc(n_peak) 最大"
    else:
        # 最稀疏：在 acc_peak 不差于最优 1pp 的候选里，取平均 N 最小
        bestacc = max(trm[l]["acc_peak"] for l in LAMBDAS)
        cand = [l for l in LAMBDAS if trm[l]["acc_peak"] >= bestacc - 0.01]
        best = min(cand, key=lambda l: trm[l]["mean_n"])
        why = "准确率不降 1pp 前提下最稀疏"
    print(f"\n  ★ train 选出 λ_N = {best:g}（{why}）")

    print()
    print("=" * 104)
    print("② test 上一次评估")
    print("=" * 104)
    for key, lab in (("n_peak", "n_at_peak"), ("n_max", "n_groups_max")):
        t = np.array([r[key] for r in te])
        d = collections.Counter(t.tolist())
        bc = max(d, key=d.get)
        print(f"  基线「恒判 N={bc}」acc({lab}) = {100*np.mean(t==bc):.1f}%  "
              f"分布 {dict(sorted(d.items()))}")
    print()
    print(f"  {'λ_N':>8} {'平均N':>7} {'acc(n_peak)':>12} {'MAE':>6} "
          f"{'acc(n_max)':>11} {'过检':>7} {'漏检':>7} {'有无黑子':>9}")
    tem = {}
    for lam in LAMBDAS:
        nh = decide(te, lam, **kw)
        m = metrics(te, nh)
        tem[lam] = (m, nh)
        mark = " ★" if lam == best else ("  ← 当前(无约束)" if lam == 0 else "")
        print(f"  {lam:>8.0f} {m['mean_n']:>7.2f} {100*m['acc_peak']:>11.1f}% "
              f"{m['mae_peak']:>6.2f} {100*m['acc_max']:>10.1f}% "
              f"{100*m['over']:>6.1f}% {100*m['under']:>6.1f}% "
              f"{100*m['has_spot']:>8.1f}%{mark}")

    m0, _ = tem[0.0]
    mb, nhb = tem[best]
    print()
    print("=" * 104)
    print(f"③ λ_N = {best:g} 的详细结果（test）")
    print("=" * 104)
    print(f"  对比无约束（λ_N=0）：")
    print(f"    平均 N̂          {m0['mean_n']:.2f} → {mb['mean_n']:.2f}"
          f"  （{(mb['mean_n']/max(m0['mean_n'],1e-9)-1)*100:+.0f}%）")
    print(f"    acc(n_at_peak)  {100*m0['acc_peak']:.1f}% → {100*mb['acc_peak']:.1f}%"
          f"  （{100*(mb['acc_peak']-m0['acc_peak']):+.1f}pp）")
    print(f"    acc(n_max)      {100*m0['acc_max']:.1f}% → {100*mb['acc_max']:.1f}%")
    print(f"    过检率          {100*m0['over']:.1f}% → {100*mb['over']:.1f}%")
    print(f"    漏检率          {100*m0['under']:.1f}% → {100*mb['under']:.1f}%")
    print(f"    有无黑子准确率   {100*m0['has_spot']:.1f}% → {100*mb['has_spot']:.1f}%")
    print(f"  预测分布：{mb['dist']}")
    print()
    t = np.array([r["n_peak"] for r in te])
    lim = max(t.max(), nhb.max()) + 1
    M = np.zeros((lim, lim), int)
    for x, y in zip(t, nhb):
        M[x, y] += 1
    print("  n_at_peak 混淆矩阵（行=真值）:")
    print("        " + "".join(f"{j:>6}" for j in range(lim)))
    for i in range(lim):
        print(f"  真值{i} " + "".join(f"{M[i,j]:>6}" for j in range(lim)))

    print()
    print("写入 config 的取值：")
    print(json.dumps(dict(n_penalty=float(best),
                          mean_n_test=round(mb["mean_n"], 3),
                          acc_n_peak_test=round(mb["acc_peak"], 4),
                          acc_n_max_test=round(mb["acc_max"], 4),
                          has_spot_acc_test=round(mb["has_spot"], 4),
                          target=a.target),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
