# -*- coding: utf-8 -*-
"""
diag_oracle.py —— N 判定的信息量上限（oracle）与「二次基线吃信号」检验
====================================================================
不训练、不优化，只用真值参数构造信号，回答三个问题：

Q1  信号本身有多少可检出的 χ² 增益？
    χ²_oracle = χ²(仅基线) − χ²(基线 + 真值信号)
    与 BIC 惩罚项 4·ln(T)=16.1 比较。
      · oracle Δχ² >> 16  → 信息足够，问题在拟合/模型
      · oracle Δχ² << 16  → 物理信息量不足，换模型也没用

Q2  二次基线吃掉了多少信号？
    把真值信号投影到 {1, τ, τ²} 上，算残余能量占比。
    若接近 0，说明单源的平滑调制被多项式完全吸收 → 必须降 base_ord
    或换正交基线（否则 N=1 永远检不出）。

Q3  base_ord 消融：0 / 1 / 2 三档下 Δχ²_oracle 如何变化？

用法：
    python spot_count/diag_oracle.py
    python spot_count/diag_oracle.py --limit 50
"""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "solar_dataset", "pinn_lc"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config          # noqa: E402
import phi as phi_mod  # noqa: E402
import count as counter  # noqa: E402


def pct(a, q):
    a = np.asarray([v for v in a if v is not None and np.isfinite(v)], float)
    return float(np.percentile(a, q)) if a.size else float("nan")


def fix_lon(lon_code, L0):
    """真值经度口径修正：Λ = 2·L0 − lon_code（见 report/geomfix.py）。"""
    return (2.0 * np.asarray(L0, float) - np.asarray(lon_code, float)) % 360.0


def oracle_signal(w, phi, prof):
    """
    用真值逐帧 (lon, lat, au+ap) 直接合成信号：
        s(t) = α_eff · A(t) · Φ(μ(t)),   μ 逐帧计算
    只取有黑子的帧（其余帧无亏损）；返回 (T,) 信号。

    ⚠️ 不能用 phi_mod.template：它把 lon/lat 当**源维度**、B0/L0 当**时间维度**，
       传逐帧真值会得到 (n_has, n_has) 矩阵。真值是逐帧单源，须按帧直算 μ。
    """
    T = len(w["dF_rel"])
    s = np.zeros(T, float)
    has = np.asarray(w["n_groups"], float) > 0
    if not has.any():
        return s
    d2r = np.pi / 180.0
    B0 = np.asarray(w["B0"], float)[has]
    L0 = np.asarray(w["L0"], float)[has]
    lon = fix_lon(np.asarray(w["dom_lon"], float)[has], L0)
    lat = np.asarray(w["dom_lat"], float)[has]
    area = (np.asarray(w["dom_au"], float) + np.asarray(w["dom_ap"], float))[has]

    b = lat * d2r
    mu = (np.sin(b) * np.sin(B0 * d2r)
          + np.cos(b) * np.cos(B0 * d2r)
          * np.cos(lon * d2r - L0 * d2r))
    s[has] = area * phi.alpha_eff * phi(mu, use_phi=prof["use_phi_default"])
    return s


def proj_energy(v, deg):
    """v 投影到 {1,τ,…,τ^deg} 后的残余能量占比。"""
    T = len(v)
    tau = np.linspace(0.0, 1.0, T)
    X = np.vander(tau, deg + 1)
    beta = np.linalg.lstsq(X, v, rcond=None)[0]
    r = v - X @ beta
    e = float(np.sum(v ** 2))
    return float(np.sum(r ** 2) / e) if e > 0 else 0.0


def base_fit(y, deg):
    tau = np.linspace(0.0, 1.0, len(y))
    X = np.vander(tau, deg + 1)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return X @ b


def run(limit=0):
    import splits

    wins = splits.d1_windows(splits.TEST)
    if limit:
        wins = wins[:limit]
    prof = config.profile("d1")
    phi = phi_mod.load(prof)

    rows = []
    for w in wins:
        y = np.asarray(w["dF_rel"], float)
        sig = counter.estimate_sigma(y, prof["sigma_floor"])
        s = oracle_signal(w, phi, prof)
        if not s.any():
            continue
        nt = int(w["n_groups_max"])
        row = dict(sid=w["sample_id"], n_true=nt, sigma=sig,
                   sig_ptp=float(np.ptp(s) / max(sig, 1e-30)),
                   amp=float(np.ptp(s)),
                   n_frames_spot=int((np.asarray(w["n_groups"], float) > 0).sum()))
        # 各 base_ord 下的 oracle Δχ²
        for deg in (0, 1, 2):
            b_y = base_fit(y, deg)
            b_s = base_fit(s, deg)
            # 模型 A：仅基线；模型 B：基线 + 真值信号（信号不作为参数拟合，
            # 只用它自己的基线部分扣除，相当于"完美知道形状"的上限）
            chi_a = float(np.sum(((y - b_y) / sig) ** 2))
            chi_b = float(np.sum(((y - b_y - (s - b_s)) / sig) ** 2))
            row[f"dchi2_{deg}"] = chi_a - chi_b
            row[f"keep_{deg}"] = proj_energy(s, deg)   # 信号残余占比
        rows.append(row)

    n = len(rows)
    nt = np.array([r["n_true"] for r in rows])
    print(f"有真值且真值 N>0 的测试窗：{n}（d1/validate）")
    print("=" * 84)

    print("Q1  oracle Δχ²（用真值参数合成的信号），与 BIC 惩罚项比较")
    print("    惩罚项：N=1 → 4·ln(56)=16.1   N=2 → 8·ln(56)=32.2   N=3 → 48.3")
    print(f"  {'base_ord':>9} {'Δχ²中位':>9} {'p25':>7} {'p75':>7} "
          f"{'Δχ²>16 比例':>12} {'Δχ²>48 比例':>12}")
    for deg in (0, 1, 2):
        v = [r[f"dchi2_{deg}"] for r in rows]
        print(f"  {deg:>9} {pct(v,50):>9.1f} {pct(v,25):>7.1f} "
              f"{pct(v,75):>7.1f} {100*np.mean(np.array(v)>16):>11.1f}% "
              f"{100*np.mean(np.array(v)>48):>11.1f}%")

    print("\nQ2  真值信号被多项式基线吸收的程度（残余能量占比，越小越糟）")
    print(f"  {'base_ord':>9} {'残余占比中位':>13} {'被吃掉比例中位':>15} "
          f"{'残余<10% 的窗占比':>18}")
    for deg in (0, 1, 2):
        v = [r[f"keep_{deg}"] for r in rows]
        print(f"  {deg:>9} {pct(v,50):>13.3f} "
              f"{100*(1-pct(v,50)):>14.1f}% "
              f"{100*np.mean(np.array(v)<0.10):>17.1f}%")

    print("\nQ3  按真值 N 分层（base_ord=2，当前默认）")
    print(f"  {'真值N':>6} {'窗数':>5} {'Δχ²中位':>9} {'残余占比中位':>13} "
          f"{'信号/σ中位':>11} {'可见帧中位':>10}")
    for k in sorted(set(nt.tolist())):
        m = nt == k
        sub = [r for r in rows if r["n_true"] == k]
        print(f"  {k:>6} {m.sum():>5} {pct([r['dchi2_2'] for r in sub],50):>9.1f} "
              f"{pct([r['keep_2'] for r in sub],50):>13.3f} "
              f"{pct([r['sig_ptp'] for r in sub],50):>11.2f} "
              f"{np.median([r['n_frames_spot'] for r in sub]):>10.0f}")

    print("\n" + "=" * 84)
    print("结论提示")
    print("=" * 84)
    d2 = np.array([r["dchi2_2"] for r in rows])
    k2 = np.array([r["keep_2"] for r in rows])
    d0 = np.array([r["dchi2_0"] for r in rows])
    print(f"  base_ord=2 → base_ord=0 时 Δχ² 提升倍数中位："
          f"{np.median(d0/np.maximum(d2,1e-9)):.1f}×")
    print(f"  base_ord=2 时 Δχ²>16 的窗：{100*np.mean(d2>16):.1f}%")
    print(f"  base_ord=0 时 Δχ²>16 的窗：{100*np.mean(d0>16):.1f}%")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    run(a.limit)


if __name__ == "__main__":
    main()
