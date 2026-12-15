# -*- coding: utf-8 -*-
"""
diag_improve.py —— N 判定改进方案的量化消融
==========================================
在同一批 303 个 held-out 测试窗上，比较若干候选改进，回答"能提升多少"：

  S0  现状：base_ord=2, amp_ord=1, BIC, 候选由 count 后验生成
  S1  候选集放开：强制评估 N=0..3 全部（现状可能只试 N=1）
  S2  AIC 代替 BIC：惩罚 2k（更激进地选源）
  S3  amp_ord=0：面积不随时间变（每源省 1 参数 → 惩罚变小）
  S4  base_ord=1：更平滑的基线（现状二次）
  S5  S2 + S3 组合

另给两条参照线：
  · oracle 上限：用真值参数合成信号算出的 Δχ²（信息量天花板）
  · 「信号足够」子集上的准确率（Δχ²_oracle > 惩罚）—— 模型能力上限

⚠️ 本脚本只在 count 层（BIC 判定）比较，不含 PINN 精修；
   目的是判断"该改模型还是该改预期"。

用法：
    python spot_count/diag_improve.py
"""
import argparse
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


def run_cfg(wins, phi, prof, base_ord, amp_ord, n_max=3):
    """按给定 base_ord/amp_ord 跑 count 层，返回逐窗 chi2/bic。"""
    recs = []
    for w in wins:
        y = np.asarray(w["dF_rel"], float)
        B0 = np.asarray(w["B0"], float)
        L0 = np.asarray(w["L0"], float)
        r = counter.estimate(
            y, B0, L0, phi, n_max=n_max,
            use_phi=prof["use_phi_default"],
            base_ord=base_ord, amp_ord=amp_ord,
            area_bounds=prof["area_bounds"],
            sigma_floor=prof["sigma_floor"],
            base_bound=prof["base_bound"])
        recs.append(dict(
            n_true=int(w["n_groups_max"]),
            n_frames_spot=int((np.asarray(w["n_groups"], float) > 0).sum()),
            chi2={int(k): float(v) for k, v in r["chi2"].items()},
            bic={int(k): float(v) for k, v in r["bic"].items()},
            P={int(k): float(v) for k, v in r["P"].items()},
            bo=base_ord, ao=amp_ord, T=int(y.size)))
    return recs


def decide(recs, crit="bic", cand=(0, 1, 2, 3)):
    """按准则在候选集上取 argmin。crit ∈ {bic, aic}。"""
    nh = []
    for r in recs:
        vals = {}
        for n in cand:
            if n not in r["chi2"]:
                continue
            k = counter.n_params(n, r["bo"], r["ao"])
            vals[n] = (r["bic"][n] if crit == "bic"
                       else r["chi2"][n] + 2.0 * k)
        nh.append(min(vals, key=vals.get))
    return np.array(nh)


def score(name, recs, nh, extra=""):
    nt = np.array([r["n_true"] for r in recs])
    acc = float(np.mean(nt == nh))
    det = float(np.mean(nh > 0))            # 判 N>0 的比例
    tp = float(np.mean((nt > 0) & (nh > 0)))
    mae = float(np.mean(np.abs(nt - nh)))
    # 条件准确率（仅在出源窗上）
    m = nh > 0
    cacc = float(np.mean(nt[m] == nh[m])) if m.any() else float("nan")
    print(f"  {name:<34} 准确率 {100*acc:>5.1f}%  N>0 {100*det:>5.1f}%  "
          f"MAE {mae:>4.2f}  出源窗准确率 {100*cacc:>5.1f}% {extra}")
    return dict(name=name, acc=acc, det=det, mae=mae, cacc=cacc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import splits

    wins = splits.d1_windows(splits.TEST)
    if a.limit:
        wins = wins[:a.limit]
    prof = config.profile("d1")
    phi = phi_mod.load(prof)
    nt = np.array([int(w["n_groups_max"]) for w in wins])
    n = len(wins)
    print(f"测试集 {n} 窗   真值 N 分布："
          f"{ {k: int((nt == k).sum()) for k in sorted(set(nt.tolist()))} }")
    print("=" * 100)

    # ---- 三种参数配置 ----
    print("跑 count 层（base_ord=2/amp_ord=1）…", flush=True)
    c21 = run_cfg(wins, phi, prof, 2, 1)
    print("跑 count 层（base_ord=2/amp_ord=0）…", flush=True)
    c20 = run_cfg(wins, phi, prof, 2, 0)
    print("跑 count 层（base_ord=1/amp_ord=0）…", flush=True)
    c10 = run_cfg(wins, phi, prof, 1, 0)
    print("=" * 100)

    rows = []
    print("S0 现状（base_ord=2, amp_ord=1, BIC）")
    rows.append(score("S0 现状 BIC", c21, decide(c21, "bic")))
    print("\nS1 候选集放开 / 换准则（同一拟合，只改判定规则）")
    rows.append(score("S1a 现状拟合 + 强制评估 0..3",
                      c21, decide(c21, "bic", (0, 1, 2, 3))))
    rows.append(score("S1b 现状拟合 + AIC", c21, decide(c21, "aic")))
    print("\nS2/S3 削减参数（重拟合）")
    rows.append(score("S2  amp_ord=0 + BIC", c20, decide(c20, "bic")))
    rows.append(score("S3  base_ord=1 + amp_ord=0 + BIC",
                      c10, decide(c10, "bic")))
    rows.append(score("S4  amp_ord=0 + AIC", c20, decide(c20, "aic")))
    rows.append(score("S5  base_ord=1 + amp_ord=0 + AIC",
                      c10, decide(c10, "aic")))

    # ---- 参照线 ----
    print("\n" + "=" * 100)
    print("参照线：信息量天花板")
    print("=" * 100)
    # 用 S0 拟合的 Δχ²（chi2[0]-chi2[nt]）作为实际可达增益
    dchi = np.array([r["chi2"][0] - r["chi2"].get(r["n_true"], r["chi2"][0])
                     for r in c21])
    pen = np.array([(counter.n_params(r["n_true"], 2, 1)
                     - counter.n_params(0, 2, 1)) * math.log(r["T"])
                    if r["n_true"] > 0 else 0.0 for r in c21])
    enough = dchi > pen
    print(f"  真值 N>0 且 Δχ² > BIC 惩罚（信号足够）的窗：{enough.sum()}/{n} "
          f"= {100*enough.mean():.1f}%")
    nh0 = decide(c21, "bic")
    if enough.any():
        print(f"  在这些窗上现状准确率："
              f"{100*np.mean(nt[enough] == nh0[enough]):.1f}%"
              "  ⟹ 这就是「模型还能改的」部分")
    not_enough = (~enough) & (nt > 0)
    print(f"  真值 N>0 但信号不足的窗：{not_enough.sum()} "
          f"= {100*not_enough.mean():.1f}%  ⟹ 物理上无法判定")

    print("\n  按真值 N 看「信号足够」比例：")
    for k in (1, 2, 3):
        m = (nt == k)
        if not m.any():
            continue
        print(f"    真值 N={k}：{m.sum():>3} 窗，信号足够 {enough[m].sum():>3} "
              f"({100*enough[m].mean():>5.1f}%)，"
              f"现状判对 {100*np.mean(nh0[m] == k):>5.1f}%")

    print("\n" + "=" * 100)
    print("排名（按总体准确率）")
    print("=" * 100)
    for r in sorted(rows, key=lambda z: -z["acc"]):
        print(f"  {r['name']:<34} {100*r['acc']:>5.1f}%   "
              f"(N>0 {100*r['det']:>5.1f}%, 出源窗 {100*r['cacc']:>5.1f}%)")


if __name__ == "__main__":
    main()
