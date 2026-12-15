# -*- coding: utf-8 -*-
"""
diag_n.py —— 黑子数判定（N_eff）的失败模式诊断
==============================================
只做诊断，不改任何模型。输出几件事：

1) 候选集覆盖率：真值 N 是否进到候选集（进不去 = 生成逻辑问题）
2) 每窗 count 侧各 N 的 chi2 / BIC / P(N)，算
       ΔBIC = bic[N_true] - bic[0]        （>0 表示 BIC 偏好 N=0）
       Δχ²  = chi2[0] - chi2[N_true]      （BIC 要翻盘需要 > 惩罚项）
3) 惩罚项与 Δχ² 的对比 —— 判断是"信号不够"还是"惩罚太重"
4) base_ord 消融（0/1/2）：直接检验"二次基线吃掉单源平滑调制"的假设
5) 真值 N 与可见帧数/幅值的交叉表 —— 看 N=0 误判是否集中在低信噪比窗

用法：
    python spot_count/diag_n.py                 # 全部 303 测试窗
    python spot_count/diag_n.py --limit 60      # 冒烟
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "solar_dataset", "pinn_lc"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import api as spot_api          # noqa: E402
import config                   # noqa: E402
import count as counter         # noqa: E402
import phi as phi_mod           # noqa: E402


def pct(a, q):
    a = np.asarray([v for v in a if v is not None and np.isfinite(v)], float)
    return float(np.percentile(a, q)) if a.size else float("nan")


def run(limit=0, n_max=3):
    import splits

    wins = splits.d1_windows(splits.TEST)
    if limit:
        wins = wins[:limit]
    phi = phi_mod.load(config.profile("d1"))

    print(f"测试集 d1/validate：{len(wins)} 窗  n_max={n_max}")
    print("=" * 78)

    recs = []
    t0 = time.time()
    for i, w in enumerate(wins):
        y = np.asarray(w["dF_rel"], float)
        B0 = np.asarray(w["B0"], float)
        L0 = np.asarray(w["L0"], float)
        ng = np.asarray(w["n_groups"], float)
        has = ng > 0
        n_true = int(w["n_groups_max"])

        # ---- count 侧完整输出（各 N 的 chi2/BIC/P）----
        ne = spot_api.estimate_n(y, B0, L0, profile="d1", n_max=n_max)
        r = counter.estimate(
            y, B0, L0, phi, n_max=n_max,
            use_phi=config.profile("d1")["use_phi_default"],
            base_ord=config.BASE_ORD, amp_ord=config.AMP_ORD,
            area_bounds=config.profile("d1")["area_bounds"],
            sigma_floor=config.profile("d1")["sigma_floor"],
            base_bound=config.profile("d1")["base_bound"])

        bic, chi2 = r["bic"], r["chi2"]
        # 真值 N 若超出 n_max，用 n_max 代替并在下面单独统计
        nt = min(n_true, n_max)
        pen = counter.n_params(nt, r["base_ord"], r["amp_ord"]) \
            - counter.n_params(0, r["base_ord"], r["amp_ord"])
        recs.append(dict(
            sid=w["sample_id"], n_true=n_true, n_true_clip=nt,
            n_hat=int(r["N_hat"]), n_cand=ne.n_candidates,
            in_cand=bool(nt in ne.n_candidates or nt == 0),
            bic={int(k): float(v) for k, v in bic.items()},
            chi2={int(k): float(v) for k, v in chi2.items()},
            P={int(k): float(v) for k, v in r["P"].items()},
            dbic_true=float(bic[nt] - bic[0]),
            dchi2_true=float(chi2[0] - chi2[nt]),
            pen=float(pen * math.log(y.size)),
            sigma=float(r["sigma_hat"]),
            n_frames_spot=int(has.sum()), T=int(y.size),
            y_ptp=float(np.ptp(y)),
            amp_snr=float(np.ptp(y) / max(r["sigma_hat"], 1e-30)),
        ))
        if (i + 1) % 40 == 0:
            print(f"  {i+1}/{len(wins)}  [{time.time()-t0:.0f}s]", flush=True)

    print(f"  完成 [{time.time()-t0:.0f}s]")
    return recs


def report(recs):
    n = len(recs)
    nt = np.array([r["n_true"] for r in recs])
    nh = np.array([r["n_hat"] for r in recs])

    print("\n" + "=" * 78)
    print("① 候选集覆盖率（真值 N 是否被纳入候选）")
    print("=" * 78)
    inc = np.array([r["in_cand"] for r in recs])
    print(f"  总体：{inc.sum()}/{n} = {100*inc.mean():.1f}%")
    for k in sorted(set(nt.tolist())):
        m = nt == k
        print(f"  真值 N={k}: {inc[m].sum():>3}/{m.sum():>3} = "
              f"{100*inc[m].mean():5.1f}%")
    print("  ⟹ 若覆盖率低 → 问题在 n_candidates 生成；"
          "若高但判错 → 问题在 BIC/模型")

    print("\n" + "=" * 78)
    print("② count 侧 N_hat 与真值")
    print("=" * 78)
    print(f"  总体准确率 = {100*(nt == nh).mean():.1f}%")
    print(f"  {'真值N':>6} {'窗数':>5} {'N_hat 分布':>28} {'准确率':>7}")
    for k in sorted(set(nt.tolist())):
        m = nt == k
        d = {}
        for v in nh[m]:
            d[int(v)] = d.get(int(v), 0) + 1
        ds = " ".join(f"{kk}:{vv}" for kk, vv in sorted(d.items()))
        print(f"  {k:>6} {m.sum():>5} {ds:>28} {100*(nh[m] == k).mean():>6.1f}%")

    print("\n" + "=" * 78)
    print("③ 真值 N 的 ΔBIC 与 Δχ²（BIC 要翻盘需 Δχ² > 惩罚项）")
    print("=" * 78)
    print(f"  {'真值N':>6} {'窗数':>5} {'Δχ²中位':>9} {'Δχ²p75':>9} "
          f"{'ΔBIC中位':>10} {'惩罚项':>7} {'Δχ²>惩罚 比例':>14}")
    for k in sorted(set(nt.tolist())):
        if k == 0:
            continue
        m = np.array([r["n_true_clip"] == k for r in recs])
        if not m.any():
            continue
        dz = [r["dchi2_true"] for r in recs if r["n_true_clip"] == k]
        db = [r["dbic_true"] for r in recs if r["n_true_clip"] == k]
        pn = [r["pen"] for r in recs if r["n_true_clip"] == k]
        win = np.mean([r["dchi2_true"] > r["pen"]
                       for r in recs if r["n_true_clip"] == k])
        print(f"  {k:>6} {m.sum():>5} {pct(dz,50):>9.1f} {pct(dz,75):>9.1f} "
              f"{pct(db,50):>10.1f} {pct(pn,50):>7.1f} {100*win:>13.1f}%")
    print("  ⟹ ΔBIC 中位 >0 且 Δχ² 远小于惩罚项 = 信号幅度不足；"
          "\n     Δχ² 远大于惩罚项却仍判错 = 选峰/初值/优化问题")

    print("\n" + "=" * 78)
    print("④ 按「真值可见帧数」交叉（N=0 误判是否集中在短暂可见窗）")
    print("=" * 78)
    bins = [(1, 5), (6, 20), (21, 40), (41, 10 ** 6)]
    print(f"  {'可见帧数':>12} {'窗数':>5} {'真值N中位':>9} {'判0率':>7} "
          f"{'准确率':>7} {'幅值/σ中位':>11}")
    for lo, hi in bins:
        m = np.array([lo <= r["n_frames_spot"] <= hi for r in recs])
        if not m.any():
            continue
        sub = [r for r in recs if lo <= r["n_frames_spot"] <= hi]
        lbl = f"{lo}-{hi if hi < 10**6 else '∞'}"
        print(f"  {lbl:>12} {m.sum():>5} "
              f"{np.median([r['n_true'] for r in sub]):>9.0f} "
              f"{100*np.mean([r['n_hat'] == 0 for r in sub]):>6.1f}% "
              f"{100*np.mean([r['n_true'] == r['n_hat'] for r in sub]):>6.1f}% "
              f"{np.median([r['amp_snr'] for r in sub]):>11.2f}")

    print("\n" + "=" * 78)
    print("⑤ 诊断摘要")
    print("=" * 78)
    big = [r for r in recs if r["n_true"] > 0
           and r["dchi2_true"] > 3.0 * r["pen"]]
    print(f"  真值 N>0 且 Δχ² > 3×惩罚项（信号本该足够）的窗：{len(big)}")
    if big:
        wrong = [r for r in big if r["n_hat"] != r["n_true"]]
        print(f"    其中仍判错：{len(wrong)} → 属于**模型/优化**问题，非幅度不足")
        for r in wrong[:8]:
            print(f"      {r['sid']}  真值{r['n_true']}→判{r['n_hat']}  "
                  f"Δχ²={r['dchi2_true']:.1f} 惩罚={r['pen']:.1f}  "
                  f"候选={r['n_cand']}")
    weak = [r for r in recs if r["n_true"] > 0
            and r["dchi2_true"] < r["pen"]]
    print(f"  真值 N>0 且 Δχ² < 惩罚项（信息量不足）：{len(weak)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n_max", type=int, default=3)
    ap.add_argument("--json", default=None, help="把逐窗明细存成 JSON")
    a = ap.parse_args()
    recs = run(a.limit, a.n_max)
    report(recs)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(recs, f, ensure_ascii=False, indent=1)
        print(f"\n逐窗明细 -> {a.json}")


if __name__ == "__main__":
    main()
