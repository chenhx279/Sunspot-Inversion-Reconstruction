# -*- coding: utf-8 -*-
"""
inject.py —— 数目判定的注入—回收标定
=====================================
在**真实几何（B0/L0）+ 真实噪声**的合成光变曲线上注入已知数目的亏损源，
回收 `count.estimate` 给出的 N_hat，得到：

    ① 虚警率   : N_true=0（纯噪声）时 N_hat>0 的比例
    ② 单源正确率: N_true=1 时 N_hat=1 的比例（含面积演化）
    ③ 分辨率   : N_true=2 时 N_hat=2 的比例 vs 经度间隔 / 面积比 / 幅度
    ④ 三源     : N_true=3

这三条曲线定义"本方法有效域"；任何真实数据结论都必须先落在这个域内。

用法
----
    python inject.py                     # d1 几何与噪声
    python inject.py --profile d2        # d2 几何，噪声由数据估计
    python inject.py --reps 3            # 每配置 3 个噪声实现
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
import count as counter
import data
import phi as phi_mod

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ------------------------------------------------------------------ 合成
def synth_curve(sources, B0, L0, phi, sigma, rng, beta=0.0, base_slope=0.0,
                use_phi=True):
    """
    sources : [(lon, lat, A, amp_ratio), ...]，amp_ratio = 末帧/首帧幅度比。
    """
    T = len(B0)
    tau = np.linspace(0.0, 1.0, T)
    y = beta * np.ones(T) + base_slope * (tau - 0.5)
    B0r = np.deg2rad(B0)
    for lon, lat, A, ratio in sources:
        g = phi_mod.template(lon, lat, B0r, L0, phi, use_phi)[0]
        y = y + A * np.exp(np.log(max(ratio, 1e-6)) * tau) * g
    if sigma > 0:
        y = y + rng.normal(0.0, sigma, T)
    return y


def _amps_from_data(prof, verbose=True):
    """从真实数据取三档幅度（d2 幅度无物理标定，只能用观测分位）。"""
    if prof["name"] == "d1":
        return [2e-5, 5e-5, 1e-4], 1.05e-5
    samples = data.load(prof, limit=200)
    p95 = np.array([np.percentile(s["y"], 95) for s in samples])
    sig = np.median([counter.estimate_sigma(s["y"], prof["sigma_floor"])
                     for s in samples])
    # 幅度下限取 3σ：部分窗的 dF_p95 近零甚至为负（宁静段），
    # 直接当注入幅度会出现"负面积"，无物理意义。
    floor = 3.0 * sig
    amps = [max(float(np.percentile(p95, q)), floor) for q in (25, 50, 90)]
    if verbose:
        print(f"  [d2] 幅度分位 p25/p50/p90 = {amps[0]:.3f} / {amps[1]:.3f} / "
              f"{amps[2]:.3f}（dF_p95，无物理标定单位）")
        print(f"  [d2] 噪声 σ（MAD 中位）= {sig:.4g}")
    return amps, float(sig)


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser(description="注入—回收标定")
    ap.add_argument("--profile", default="d1", choices=sorted(config.PROFILES))
    ap.add_argument("--reps", type=int, default=1, help="每配置噪声实现数")
    ap.add_argument("--n-max", type=int, default=config.N_MAX)
    ap.add_argument("--use-phi", type=int, default=-1)
    ap.add_argument("--plots", type=int, default=1)
    args = ap.parse_args()

    prof = config.profile(args.profile)
    phi = phi_mod.load(prof)
    use_phi = prof["use_phi_default"] if args.use_phi < 0 else bool(args.use_phi)
    amps, sigma = _amps_from_data(prof)

    samples = data.load(prof, limit=8)
    geoms = [(s["B0"], s["L0"]) for s in samples]
    rng = np.random.default_rng(0)
    t0 = time.time()

    def run_case(sources, i):
        B0, L0 = geoms[i % len(geoms)]
        y = synth_curve(sources, B0, L0, phi, sigma, rng, use_phi=use_phi)
        # ⚠️ 必须与线上判定用**同一套**模型选择配置，否则有效域图与实测脱节：
        #   d1 是 criterion="aic"、d2p 是 λ=0，而 count.estimate 的默认值是
        #   "bic" + 全局 N_PENALTY=10。早先此处不传这些参数，导致图里的
        #   三源正确率（0.067）与 eval 的口径不一致。
        return counter.estimate(
            y, B0, L0, phi, sigma=sigma, n_max=args.n_max, use_phi=use_phi,
            base_ord=prof.get("base_ord", config.BASE_ORD),
            amp_ord=prof.get("amp_ord", config.AMP_ORD),
            criterion=prof.get("criterion", "bic"),
            min_n=prof.get("min_n", 0),
            n_penalty=prof.get("n_penalty"),
            base_bound=prof.get("base_bound"),
            area_bounds=prof["area_bounds"], sigma_floor=prof["sigma_floor"])

    print(f"[{prof['name']}] {phi.summary()}  use_phi={use_phi}  "
          f"σ={sigma:.4g}  幅度档={['%.3g' % a for a in amps]}")
    rows = []

    # ① 纯噪声
    for i in range(40 * args.reps):
        r = run_case([], i)
        rows.append(dict(case="noise", n_true=0, n_hat=r["N_hat"]))
    print(f"[1/4] 纯噪声 {40*args.reps} 例  [{time.time()-t0:.0f}s]", flush=True)

    # ② 单源（含面积演化）
    for A in amps:
        for ratio in (1.0, 3.0):
            for i in range(10 * args.reps):
                lon = float(rng.uniform(0, 360))
                lat = float(rng.uniform(8, 30)) * rng.choice([-1, 1])
                r = run_case([(lon, lat, A, ratio)], i)
                err = area_err = np.nan
                if r["sources"]:
                    s = r["sources"][0]
                    err = float(min(abs(((s["lon"] - lon + 180) % 360) - 180),
                                    abs(((s["lon"] - lon - 180) % 360) + 180)))
                    area_err = abs(s["area"] - A) / A
                rows.append(dict(case="single", n_true=1, n_hat=r["N_hat"],
                                 A=A, amp_ratio=ratio, lon_err=err,
                                 area_rel_err=float(area_err)))
    print(f"[2/4] 单源  [{time.time()-t0:.0f}s]", flush=True)

    # ③ 双源
    for A1 in amps:
        for ratio in (1.0, 0.5, 0.2):
            for dlon in (40, 60, 90, 120, 150, 180):
                for i in range(3 * args.reps):
                    lon1 = float(rng.uniform(0, 360))
                    lat1 = float(rng.uniform(8, 30)) * rng.choice([-1, 1])
                    lat2 = float(rng.uniform(8, 30)) * rng.choice([-1, 1])
                    src = [(lon1, lat1, A1, 1.0),
                           (lon1 + dlon, lat2, A1 * ratio, 1.0)]
                    r = run_case(src, i)
                    rows.append(dict(case="double", n_true=2,
                                     n_hat=r["N_hat"], A1=A1,
                                     A2=A1 * ratio, ratio=ratio, dlon=dlon))
    print(f"[3/4] 双源  [{time.time()-t0:.0f}s]", flush=True)

    # ④ 三源（用最大幅度档）
    A3 = amps[-1]
    for dlon in (80, 120, 160):
        for i in range(5 * args.reps):
            lon1 = float(rng.uniform(0, 360))
            lats = [float(rng.uniform(8, 30)) * rng.choice([-1, 1])
                    for _ in range(3)]
            src = [(lon1, lats[0], A3, 1.0),
                   (lon1 + dlon, lats[1], A3, 1.0),
                   (lon1 + 2 * dlon, lats[2], A3, 1.0)]
            r = run_case(src, i)
            rows.append(dict(case="triple", n_true=3, n_hat=r["N_hat"],
                             dlon=dlon))
    print(f"[4/4] 三源  [{time.time()-t0:.0f}s]", flush=True)

    out_dir = config.ensure_out()
    name = f"inject_{prof['name']}"
    path = os.path.join(out_dir, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)
    s = analyze(rows)
    print("\n" + report(s))
    with open(os.path.join(out_dir, f"{name}_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2, default=float)

    if args.plots:
        try:
            plot(rows, amps,
                 os.path.join(out_dir, f"fig_{prof['name']}_effective_domain.png"))
            print(f"✓ 图 -> out/fig_{prof['name']}_effective_domain.png")
        except Exception as e:      # 绘图失败不影响数值结论
            print(f"⚠️ 绘图失败: {e}")
    print(f"✓ -> {path}  ({time.time()-t0:.0f}s)")


# ------------------------------------------------------------------ 汇总
def _rates(rows, key, values):
    out = {}
    for v in values:
        sel = [r for r in rows if r.get(key) == v]
        if sel:
            out[v] = dict(n=len(sel),
                          acc=float(np.mean([r["n_hat"] == r["n_true"]
                                             for r in sel])),
                          over=float(np.mean([r["n_hat"] > r["n_true"]
                                              for r in sel])),
                          under=float(np.mean([r["n_hat"] < r["n_true"]
                                               for r in sel])))
    return out


def analyze(rows):
    s = dict(n=len(rows))
    noise = [r for r in rows if r["case"] == "noise"]
    s["false_alarm"] = dict(
        n=len(noise),
        rate_gt0=float(np.mean([r["n_hat"] > 0 for r in noise])),
        dist={int(k): int(v) for k, v in
              zip(*np.unique([r["n_hat"] for r in noise], return_counts=True))})

    single = [r for r in rows if r["case"] == "single"]
    s["single"] = dict(
        n=len(single),
        acc=float(np.mean([r["n_hat"] == 1 for r in single])),
        by_A=_rates(single, "A", sorted({r["A"] for r in single})),
        lon_err_med=float(np.nanmedian([r["lon_err"] for r in single])),
        area_err_med=float(np.nanmedian([r["area_rel_err"] for r in single])))

    double = [r for r in rows if r["case"] == "double"]
    s["double"] = dict(
        n=len(double),
        acc=float(np.mean([r["n_hat"] == 2 for r in double])),
        by_dlon=_rates(double, "dlon", [40, 60, 90, 120, 150, 180]),
        by_ratio=_rates(double, "ratio", [1.0, 0.5, 0.2]),
        by_A1=_rates(double, "A1", sorted({r["A1"] for r in double})))
    grid = {}
    for r in double:
        if r["A1"] < sorted({x["A1"] for x in double})[-1]:
            continue
        grid.setdefault((r["dlon"], r["ratio"]), []).append(r["n_hat"] == 2)
    s["double_grid_maxA"] = {f"{a}/{b}": float(np.mean(v))
                             for (a, b), v in sorted(grid.items())}

    triple = [r for r in rows if r["case"] == "triple"]
    s["triple"] = dict(
        n=len(triple),
        acc=float(np.mean([r["n_hat"] == 3 for r in triple])),
        by_dlon=_rates(triple, "dlon", [80, 120, 160]))
    return s


def report(s):
    L = ["=" * 78, "注入—回收：有效域", "=" * 78]
    fa = s["false_alarm"]
    L.append(f"① 纯噪声虚警率 (N_hat>0): {fa['rate_gt0']:.3f}   n={fa['n']}  "
             f"N_hat 分布 {fa['dist']}")
    sg = s["single"]
    L.append(f"② 单源正确率 (N_hat=1): {sg['acc']:.3f}   n={sg['n']}   "
             f"位置误差中位 {sg['lon_err_med']:.2f}   "
             f"幅度相对误差中位 {sg['area_err_med']:.2f}")
    for A, v in sg["by_A"].items():
        L.append(f"     A={A:.3g}: acc={v['acc']:.2f}  over={v['over']:.2f}  "
                 f"n={v['n']}")
    db = s["double"]
    L.append(f"\n③ 双源正确率 (N_hat=2): {db['acc']:.3f}   n={db['n']}")
    L.append("     Δℓ(°)   acc   over  under   n")
    for d, v in db["by_dlon"].items():
        L.append(f"     {d:>5}  {v['acc']:.2f}  {v['over']:.2f}  "
                 f"{v['under']:.2f}  {v['n']:>4}")
    L.append("     A2/A1   acc   over  under   n")
    for r, v in db["by_ratio"].items():
        L.append(f"     {r:>5}  {v['acc']:.2f}  {v['over']:.2f}  "
                 f"{v['under']:.2f}  {v['n']:>4}")
    L.append("     A1      acc   over  under   n")
    for a, v in db["by_A1"].items():
        L.append(f"     {a:.3g}  {v['acc']:.2f}  {v['over']:.2f}  "
                 f"{v['under']:.2f}  {v['n']:>4}")
    tr = s["triple"]
    L.append(f"\n④ 三源正确率 (N_hat=3): {tr['acc']:.3f}   n={tr['n']}")
    for d, v in tr["by_dlon"].items():
        L.append(f"     Δℓ={d:>3}°: acc={v['acc']:.2f}  "
                 f"under={v['under']:.2f}  n={v['n']}")
    return "\n".join(L)


def plot(rows, amps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    double = [r for r in rows if r["case"] == "double"]
    top = amps[-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, A1 in zip(axes, amps[1:]):
        for ratio, style in ((1.0, "-o"), (0.5, "-s"), (0.2, "-^")):
            xs, ys = [], []
            for d in (40, 60, 90, 120, 150, 180):
                sel = [r for r in double
                       if r["A1"] == A1 and r["ratio"] == ratio
                       and r["dlon"] == d]
                if not sel:
                    continue
                xs.append(d)
                ys.append(np.mean([r["n_hat"] == 2 for r in sel]))
            ax.plot(xs, ys, style, label=f"A2/A1={ratio}")
        ax.axhline(0.8, color="grey", ls=":", lw=1)
        ax.set_title(f"A1={A1:.3g}")
        ax.set_xlabel("longitude separation Δℓ (deg)")
        ax.set_ylabel("P(N_hat=2 | N_true=2)")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Two-source resolvability (top amp {top:.3g}, real B0/L0)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
