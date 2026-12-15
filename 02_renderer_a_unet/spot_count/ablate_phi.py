# -*- coding: utf-8 -*-
"""
ablate_phi.py —— Φ 形式 × 基线阶数 对经度精度的影响（train 选型，test 报数）
=======================================================================
动机
----
`report §9.4` 已证伪「陷在局部极小」（多起点只改善 1°）。剩下的候选解释里，
两条最有可能：

  A. **Φ(μ) 形状误差**：Φ 是从「已知真值参数」的窗口标定的
     （各形式 test R² 都在 0.74 左右，区分度很低）。但经度的杠杆是
     ∂s/∂CMD = −A·cosφ·cosB0·sin(CMD)，对 Φ 的**形状**敏感 ——
     标定 R² 相同不代表对经度的影响相同。

  B. **基线阶数吸收调制**：`base_ord=2` 的多项式可以部分吸收
     cos(CMD(t)) 的低频调制，等于把经度信号当背景扣掉了。

本脚本对两者做网格消融，**只在 train(165 窗) 上选型，test(279 窗) 报一次**。

评估指标
-------
主指标用 **ΔΛ**（共转经度，与时刻无关）。
⚠️ 不用 ΔCMD：t0 时刻的 CMD 会把「物理正常的背面位置」算成误差（见 report §9.3）。

用法：
    python spot_count/ablate_phi.py
    python spot_count/ablate_phi.py --rebuild
    python spot_count/ablate_phi.py --split-halves   # 额外：停在真值稳定的窗上
"""
import argparse
import collections
import itertools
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
CACHE = os.path.join(_HERE, "_ablate_phi_cache.json")

PHI_FORMS = (
    ("sat", (1.9151772235443452,), 0.32505528127739214),
    ("linear", (0.6392,), 0.3466),
    ("power", (0.5197,), 0.3416),
    ("quad", (3.162, -1.7631), 0.3146),
)
BASE_ORDS = (1, 2, 3)


def truth_lambda(w):
    """真值共转经度 Λ 的圆周中位（历史口径修正 Λ = 2·L0 − lon_code）。"""
    has = np.asarray(w["dom_has"], bool)
    if not has.any():
        return None, 0.0
    L0 = np.asarray(w["L0"], float)
    lonc = np.asarray(w["dom_lon"], float)
    LAM = (2.0 * L0[has] - lonc[has]) % 360.0
    a = np.radians(LAM)
    lam = float(np.degrees(np.arctan2(np.median(np.sin(a)),
                                      np.median(np.cos(a))))) % 360.0
    # 圆周离散度（越小说明窗内确实是同一个黑子）
    R = abs(np.mean(np.exp(1j * a)))
    spread = float(np.degrees(np.sqrt(-2 * np.log(max(R, 1e-9))))) if R > 0 else 180.0
    return lam, spread


def dlon(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def run_cfg(split, phi_form, shape, alpha, base_ord):
    key = f"{split}|{phi_form}|{alpha:.4f}|{base_ord}"
    allc = {}
    if os.path.exists(CACHE):
        try:
            allc = json.load(open(CACHE, encoding="utf-8"))
        except Exception:
            allc = {}
    if key in allc:
        return allc, allc[key]

    import splits
    ws = splits.d1_windows(split)
    prof = config.profile("d1")
    phi = phi_mod.Phi(phi_form, list(shape), alpha, source="ablate")
    rows = []
    for w in ws:
        lam_t, spread = truth_lambda(w)
        if lam_t is None:
            continue
        y = np.asarray(w["dF_rel"], float)
        try:
            r = counter.estimate(
                y, np.asarray(w["B0"], float), np.asarray(w["L0"], float),
                phi, n_max=NMAX, use_phi=True,
                base_ord=base_ord, amp_ord=prof["amp_ord"],
                area_bounds=prof["area_bounds"],
                sigma_floor=prof["sigma_floor"],
                base_bound=prof["base_bound"],
                criterion=prof["criterion"], min_n=prof["min_n"],
                n_starts=config.N_STARTS)
        except Exception:
            continue
        if not r["sources"]:
            continue
        s0 = max(r["sources"], key=lambda s: s["area"])
        rows.append(dict(sid=w["sample_id"],
                         dlam=dlon(lam_t, float(s0["lon"])),
                         spread=spread,
                         n_true=int(w["n_groups_max"]),
                         area=float(s0["area"]),
                         r2=float(1.0 - r["chi2"][r["N_hat"]]
                                  * r["sigma_hat"] ** 2
                                  / max(np.sum((y - y.mean()) ** 2), 1e-30))))
    allc[key] = rows
    json.dump(allc, open(CACHE, "w", encoding="utf-8"))
    return allc, rows


def med(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    return float(np.median(v)) if v.size else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    if a.rebuild and os.path.exists(CACHE):
        os.remove(CACHE)

    import splits
    splits.verify_disjoint()
    print(f"消融网格：Φ {len(PHI_FORMS)} 种 × base_ord {len(BASE_ORDS)} 种 "
          f"= {len(PHI_FORMS)*len(BASE_ORDS)} 组")
    print(f"N_STARTS={config.N_STARTS}  目标=N 判定的 AIC/min_n={config.profile('d1')['min_n']}")

    results = {}
    for split in ("train", "validate"):
        print(f"\n[{split}]", flush=True)
        for (pf, sh, al) in PHI_FORMS:
            for bo in BASE_ORDS:
                _, rows = run_cfg(split, pf, sh, al, bo)
                m = med([r["dlam"] for r in rows])
                r2 = med([r["r2"] for r in rows])
                results[(split, pf, bo)] = (m, r2, len(rows))
                print(f"  Φ={pf:<7} base_ord={bo}  ΔΛ={m:6.1f}°  "
                      f"R²={r2:.3f}  n={len(rows)}", flush=True)

    print()
    print("=" * 96)
    print("阶段 1：只在 train 上选（按 ΔΛ 最小）")
    print("=" * 96)
    tr = [(v[0], pf, bo) for (sp, pf, bo), v in results.items() if sp == "train"]
    tr.sort()
    print(f"  {'Φ':<9} {'base_ord':>8} {'train ΔΛ':>10} {'train R²':>10}")
    for m, pf, bo in tr:
        _, r2, n = results[("train", pf, bo)]
        print(f"  {pf:<9} {bo:>8} {m:>9.1f}° {r2:>10.3f}")
    best_m, best_pf, best_bo = tr[0]
    print(f"\n  ★ train 选出：Φ={best_pf}  base_ord={best_bo}  "
          f"train ΔΛ={best_m:.1f}°")

    print()
    print("=" * 96)
    print("阶段 2：test 上评估一次")
    print("=" * 96)
    print(f"  {'Φ':<9} {'base_ord':>8} {'test ΔΛ':>10} {'test R²':>10}  {'':<3}")
    cur_m = None
    for (m, pf, bo) in sorted(
            [(v[0], pf, bo) for (sp, pf, bo), v in results.items() if sp == "validate"]):
        _, r2, n = results[("validate", pf, bo)]
        mark = " ★" if (pf == best_pf and bo == best_bo) else ""
        if pf == "sat" and bo == 2:
            mark += "  ← 当前配置"
            cur_m = m
        print(f"  {pf:<9} {bo:>8} {m:>9.1f}° {r2:>10.3f}{mark}")
    print()
    tm = results[("validate", best_pf, best_bo)][0]
    print(f"  当前配置 (Φ=sat, base_ord=2)：test ΔΛ = {cur_m:.1f}°")
    print(f"  train 选出 (Φ={best_pf}, base_ord={best_bo})：test ΔΛ = {tm:.1f}°")
    print(f"  改善：{cur_m - tm:+.1f}°")

    print()
    print("=" * 96)
    print("阶段 3：只在「真值主导群稳定」的窗上看（spread<30°）")
    print("=" * 96)
    print("（不稳定窗的真值是多个黑子的混合中位，任何模型都对不上，见 report §9.5）")
    for split in ("validate",):
        print(f"\n  [{split}]")
        print(f"  {'Φ':<9} {'base_ord':>8} {'稳定窗 ΔΛ':>11} {'窗数':>6}")
        for (pf, sh, al) in PHI_FORMS:
            for bo in BASE_ORDS:
                _, rows = run_cfg(split, pf, sh, al, bo)
                sub = [r["dlam"] for r in rows if r["spread"] < 30.0]
                print(f"  {pf:<9} {bo:>8} {med(sub):>10.1f}° {len(sub):>6}")
        break


if __name__ == "__main__":
    main()
