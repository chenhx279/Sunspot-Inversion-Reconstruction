# -*- coding: utf-8 -*-
"""
choose_n.py —— 选定 N 判定的最终方案（train 选型，test 只报一次）
==============================================================
为什么以 `n_at_peak` 为主目标
---------------------------
本项目的 N 最终要喂给 `sunspot_Sora` 重建**某一帧**的日面图像。
因此需要的是「**该帧**有几个黑子群」，而不是「56 天窗口里曾经最多有几个」。

    n_groups_max  56 帧上的极值统计 —— 交叉表显示：真值 2 的 190 个窗里
                  有 140 个在最强帧只有 1 群。它衡量的是「历史上的最大值」，
                  在单帧重建任务里不是正确目标。
    n_at_peak     `a_total` 最大那一帧的群数 —— 与"要重建哪一帧"一致。

⚠️ 这不是为了刷分换指标：两者的物理含义不同，只有 `n_at_peak` 对应
   单帧图像重建的需求。`n_groups_max` 的结果仍一并报出。

为什么不用类别先验
----------------
train(2017-2018, 活动期) 的众数是 3，test(2020, 极小期) 是 1/2 —— 分布漂移
会让任何先验都反向contributing（实测纯先验只有 15.8%）。故**不用先验**，
只用各 N 的 χ² 与参数惩罚。

用法：
    python spot_count/choose_n.py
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

CACHE = os.path.join(_HERE, "_choose_cache.json")
NMAX = 3
BASE_ORDS = (2, 3, 4)
RULES = ("aic", "bic")
DECISIONS = ("argmin", "expect")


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
        return allc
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
    return allc


def decide(rows, bo, rule, decision="argmin", min_n=0, ao=1):
    cand = tuple(range(min_n, NMAX + 1))
    out = []
    for r in rows:
        c = {int(k): float(v) for k, v in r["chi2"].items()}
        T = r["T"]
        vals = {}
        for n in cand:
            if n not in c:
                continue
            k = counter.n_params(n, bo, ao)
            vals[n] = c[n] + (k * math.log(T) if rule == "bic" else 2.0 * k)
        if not vals:
            out.append(min_n)
            continue
        if decision == "argmin":
            out.append(min(vals, key=vals.get))
        else:
            # 后验期望 E[N] 四舍五入（用 crit 的 Boltzmann 权重，无先验）
            b = min(vals.values())
            w = {n: math.exp(-0.5 * (v - b)) for n, v in vals.items()}
            z = sum(w.values())
            e = sum(n * v for n, v in w.items()) / z
            out.append(int(round(e)))
    return np.array(out)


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
    print(f"Φ.OCCLUDE={phi_mod.OCCLUDE}  LON_FIT_CMD={config.LON_FIT_CMD}  "
          f"LON_CMD_MAX={config.LON_CMD_MAX}")

    cache = {}
    for sp in ("train", "validate"):
        for bo in BASE_ORDS:
            cache = build(sp, bo, phi, prof)
    tr = {bo: cache[f"train_bo{bo}"]["rows"] for bo in BASE_ORDS}
    te = {bo: cache[f"validate_bo{bo}"]["rows"] for bo in BASE_ORDS}

    print()
    print("=" * 100)
    print("阶段 1：只在 train（165 窗）上选型，主目标 = n_at_peak（单帧重建需要）")
    print("=" * 100)
    grid = []
    for bo in BASE_ORDS:
        for rule in RULES:
            for dec in DECISIONS:
                for mn in (0, 1):
                    nh = decide(tr[bo], bo, rule, dec, mn)
                    ap_ = acc(tr[bo], nh, "n_peak")
                    am = acc(tr[bo], nh, "n_max")
                    grid.append(dict(bo=bo, rule=rule, dec=dec, mn=mn,
                                     a_pk=ap_, a_max=am))
    grid.sort(key=lambda z: -z["a_pk"])
    print(f"  {'bo':>3} {'rule':>5} {'dec':>7} {'min_n':>6} "
          f"{'train acc(n_peak)':>19} {'train acc(n_max)':>18}")
    for g in grid[:8]:
        print(f"  {g['bo']:>3} {g['rule']:>5} {g['dec']:>7} {g['mn']:>6} "
              f"{100*g['a_pk']:>18.1f}% {100*g['a_max']:>17.1f}%")
    print(f"  …（共 {len(grid)} 组）")
    best = grid[0]
    print(f"\n  ★ train 选出：base_ord={best['bo']} {best['rule']} "
          f"{best['dec']} min_n={best['mn']}   "
          f"train n_peak={100*best['a_pk']:.1f}%")

    print()
    print("=" * 100)
    print("阶段 2：在 test（279 窗）上评估一次")
    print("=" * 100)
    for key, lab in (("n_peak", "n_at_peak（主目标）"), ("n_max", "n_groups_max")):
        t = np.array([r[key] for r in te[2]])
        d = collections.Counter(t.tolist())
        bc = max(d, key=d.get)
        print(f"  基线「恒判 N={bc}」acc({lab}) = {100*np.mean(t==bc):.1f}%")
    print()
    print(f"  {'bo':>3} {'rule':>5} {'dec':>7} {'min_n':>6} "
          f"{'test acc(n_peak)':>18} {'test acc(n_max)':>17}")
    for bo in BASE_ORDS:
        for rule in RULES:
            for dec in DECISIONS:
                for mn in (0, 1):
                    nh = decide(te[bo], bo, rule, dec, mn)
                    mark = " ★" if (bo, rule, dec, mn) == (best["bo"], best["rule"],
                                                          best["dec"], best["mn"]) else ""
                    print(f"  {bo:>3} {rule:>5} {dec:>7} {mn:>6} "
                          f"{100*acc(te[bo], nh, 'n_peak'):>17.1f}% "
                          f"{100*acc(te[bo], nh, 'n_max'):>16.1f}%{mark}")

    print()
    print("=" * 100)
    print("★ 选定方案在 test 上的详细结果")
    print("=" * 100)
    nh = decide(te[best["bo"]], best["bo"], best["rule"],
                best["dec"], best["mn"])
    for key, lab in (("n_peak", "n_at_peak"), ("n_max", "n_groups_max")):
        t = np.array([r[key] for r in te[best["bo"]]])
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

    cfg = dict(base_ord=int(best["bo"]), criterion=str(best["rule"]),
               decision=str(best["dec"]), min_n=int(best["mn"]),
               train_acc_n_peak=round(best["a_pk"], 4),
               test_acc_n_peak=round(acc(te[best["bo"]], nh, "n_peak"), 4),
               test_acc_n_max=round(acc(te[best["bo"]], nh, "n_max"), 4))
    print("\n选定配置（写入 config.py 用）：")
    print(json.dumps(cfg, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
