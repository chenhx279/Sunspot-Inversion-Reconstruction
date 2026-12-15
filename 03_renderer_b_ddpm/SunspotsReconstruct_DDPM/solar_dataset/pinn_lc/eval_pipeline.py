# -*- coding: utf-8 -*-
"""
eval_pipeline.py —— 端到端注入—回收：光变曲线 → (N, 各源参数)
==============================================================
合成窗口（真实 B0/L0 + 真实噪声 σ），注入已知 N 个源，走完整 pipeline，
用匈牙利匹配后统计：

    · N 是否正确（含 N=0 虚警）
    · 匹配源的球面角距误差（度）
    · 面积相对误差
    · flux R²

并对比三种初值策略，回答"摊销网络到底有没有用"：
    amortized  : 摊销网络 + 匹配滤波融合
    peaks      : 只用数目判定的匹配滤波峰
    none       : 均匀撒点

用法
----
    python eval_pipeline.py --n-per 15 --profile d1
    python eval_pipeline.py --variants amortized,peaks   # 只比两种
"""
import argparse
import json
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import config_lc as C
import data_lc as D
from phi_lc import PhiCalib
from pipeline import SolarSpotInverter, _min_pair_sep


# ------------------------------------------------------------------ 合成
def synth(spots, B0, L0, alpha, q, sigma, rng, drift=True):
    T = len(B0)
    tau = np.linspace(0, 1, T)
    y = np.polyval(rng.normal(0, 0.5, 3), tau) * sigma if drift else np.zeros(T)
    B0r = np.deg2rad(B0)
    for lon, lat, A, ar in spots:
        b = np.deg2rad(lat)
        mu = (np.sin(b) * np.sin(B0r)
              + np.cos(b) * np.cos(B0r)
              * np.cos(np.deg2rad(lon - L0)))
        Phi = 1.0 - np.clip(1.0 - mu, 0, None) ** q
        y = y + alpha * A * np.exp(np.log(ar) * tau) * Phi
    return y + rng.normal(0, sigma, T)


def make_case(n, geoms, alpha, q, sigma, rng, min_sep=60.0, a_scale=1.0):
    B0, L0 = geoms[rng.integers(len(geoms))]
    if n == 0:
        return [], B0, L0
    while True:
        lons = rng.uniform(0, 360, n)
        if n == 1:
            break
        ds = [abs(((lons[i] - lons[j] + 180) % 360) - 180)
              for i in range(n) for j in range(i + 1, n)]
        if min(ds) >= min_sep:
            break
    lats = rng.uniform(8, 30, n) * rng.choice([-1, 1], n)
    areas = np.exp(rng.uniform(np.log(5e-5), np.log(2e-4), n)) * a_scale
    ars = np.exp(rng.uniform(np.log(0.5), np.log(2.0), n))
    spots = [(lons[k], lats[k], areas[k], ars[k]) for k in range(n)]
    return spots, B0, L0


# ------------------------------------------------------------------ 匹配
def match(pred_src, true_src):
    """匈牙利匹配（球面角距）→ 每个真源的 (角距, 面积相对误差)。

    ⚠️ 用**共转经度** lon_carr 比较（`lon` 是补偿 2L0 的内部量，不可直接解释）。
    """
    from scipy.optimize import linear_sum_assignment
    n = min(len(pred_src), len(true_src))
    if n == 0:
        return []

    def plon(p):
        return p.get("lon_carr", p["lon"])

    Cm = np.zeros((len(true_src), len(pred_src)))
    for i, t in enumerate(true_src):
        for j, p in enumerate(pred_src):
            Cm[i, j] = ang(t["lon"], t["lat"], plon(p), p["lat"])
    ri, ci = linear_sum_assignment(Cm)
    out = []
    for i, j in zip(ri, ci):
        a = ang(true_src[i]["lon"], true_src[i]["lat"],
                plon(pred_src[j]), pred_src[j]["lat"])
        dlon = abs((true_src[i]["lon"] - plon(pred_src[j]) + 180) % 360 - 180)
        dlat = abs(true_src[i]["lat"] - pred_src[j]["lat"])
        ae = abs(pred_src[j]["area"] - true_src[i]["area"]) / max(true_src[i]["area"], 1e-12)
        out.append(dict(ang=float(a), dlon=float(dlon), dlat=float(dlat),
                        area_rel=float(ae),
                        true=true_src[i], pred=pred_src[j]))
    return out


def ang(lon1, lat1, lon2, lat2):
    a1, b1, a2, b2 = map(math.radians, (lat1, lat2, lon1, lon2))
    c = (math.sin(a1) * math.sin(a2)
         + math.cos(a1) * math.cos(a2) * math.cos(b1 - b2))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def truth_carr(spots, L0):
    """（保留给旧口径）真值已经是共转经度 Λ，无需换算。"""
    return [dict(lon=s[0], lat=s[1], area=s[2]) for s in spots]


# ------------------------------------------------------------------ 主流程
def run(variant, cases, profile, epochs, seed=0):
    use_am = (variant == "amortized")
    inv = SolarSpotInverter(profile=profile, use_amortized=use_am,
                            refine_epochs=epochs)
    if variant == "none":
        # 强制不用任何初值
        inv._seeds_for = lambda y, B0, L0, n, sigma, ne: None

    rows = []
    for (spots, B0, L0, y) in cases:
        out = inv.predict(y, B0, L0)
        true_src = [dict(lon=s[0], lat=s[1], area=s[2]) for s in spots]
        m = match(out["sources"], true_src)
        rows.append(dict(
            n_true=len(spots), n_pred=out["n"],
            model=out.get("source_model"),
            r2=out["flux_r2"],
            collapsed=out["collapsed"],
            sep=_min_pair_sep(out["sources"]),
            ang=[x["ang"] for x in m],
            dlon=[x["dlon"] for x in m],
            dlat=[x["dlat"] for x in m],
            area_rel=[x["area_rel"] for x in m],
            n_matched=len(m),
        ))
    return rows


def summarize(rows, label):
    n_t = np.array([r["n_true"] for r in rows])
    n_p = np.array([r["n_pred"] for r in rows])
    acc = float((n_t == n_p).mean())
    a = [x for r in rows for x in r["ang"]]
    dlo = [x for r in rows for x in r["dlon"]]
    dla = [x for r in rows for x in r["dlat"]]
    ae = [x for r in rows for x in r["area_rel"]]
    mods = {}
    for r in rows:
        mods[r.get("model")] = mods.get(r.get("model"), 0) + 1
    print(f"\n[{label}] n={len(rows)}   选中模型 {mods}")
    print(f"  N 精确率 {acc:.3f}   平均|ΔN| {np.abs(n_t-n_p).mean():.2f}")
    for k in sorted(set(n_t)):
        s = [r for r in rows if r["n_true"] == k]
        if not any(r["ang"] for r in s):
            print(f"    N_true={k}: n={len(s):3d}  N正确 "
                  f"{np.mean([r['n_pred']==k for r in s]):.2f}  （无源，不评位置）")
            continue
        print(f"    N_true={k}: n={len(s):3d}  N正确 "
              f"{np.mean([r['n_pred']==k for r in s]):.2f}  "
              f"Δlon 中位 {np.median([x for r in s for x in r['dlon']]):5.1f}°  "
              f"Δlat 中位 {np.median([x for r in s for x in r['dlat']]):5.1f}°  "
              f"面积误差 {np.median([x for r in s for x in r['area_rel']]):.2f}")
    print(f"  总: Δlon 中位 {np.median(dlo):.1f}°   Δlat 中位 {np.median(dla):.1f}°   "
          f"角距 {np.median(a):.1f}°   面积误差 {np.median(ae):.2f}   "
          f"flux R² 中位 {np.median([r['r2'] for r in rows]):.3f}")
    print("  ⚠️ 纬度在 1-D 光变曲线上不可辨识（调制深度 cos(lat) 与面积简并），"
          "Δlat 大属预期；经度/面积才有信息。")
    return dict(n=len(rows), n_acc=acc,
                lon_med=float(np.median(dlo)), lat_med=float(np.median(dla)),
                ang_med=float(np.median(a)),
                area_med=float(np.median(ae)),
                r2=float(np.median([r['r2'] for r in rows])), models=mods)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="d1", choices=["d1", "d2"])
    ap.add_argument("--n-per", type=int, default=12, help="每个 N 的样本数")
    ap.add_argument("--ns", default="0,1,2,3")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--variants", default="amortized,peaks,none")
    ap.add_argument("--geom-limit", type=int, default=60,
                    help="held-out 几何数量上限（0=全部）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(_HERE, "out", "eval_pipeline.json"))
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace") \
        if hasattr(sys.stdout, "reconfigure") else None

    cal = PhiCalib()
    alpha, q = float(cal.alpha_eff), float(cal.shape[0])
    sigma = 1.05e-5
    rng = np.random.default_rng(a.seed)
    # ⚠️ 几何必须来自 **held-out** split（splits.py 唯一真源）。
    #    历史 bug：这里用 load_windows()[:60]，恰好是训练池的前 60 个 ⇒ 泄漏。
    import splits
    geoms = splits.geoms(source="d1", split=splits.TEST, limit=a.geom_limit)
    # 数值断言：测试几何不得出现在训练池中（按 B0/L0 首帧值比对）
    train_pool = splits.geoms(source="d1", split=splits.TRAIN)
    train_sig = {(round(float(b[0]), 6), round(float(l[0]), 6))
                 for b, l in train_pool}
    clash = sum(1 for b, l in geoms
                if (round(float(b[0]), 6), round(float(l[0]), 6)) in train_sig)
    assert clash == 0, f"检测到 {clash} 个测试几何出现在训练池中（数据泄漏）"
    print(f"几何来源：d1/held-out（validate），{len(geoms)} 个；"
          f"与训练池重叠 = {clash}")

    ns = [int(x) for x in a.ns.split(",")]
    cases = []
    for n in ns:
        for _ in range(a.n_per):
            spots, B0, L0 = make_case(n, geoms, alpha, q, sigma, rng)
            y = synth(spots, B0, L0, alpha, q, sigma, rng) if spots else \
                synth([], B0, L0, alpha, q, sigma, rng)
            cases.append((spots, B0, L0, y))
    print(f"合成用例 {len(cases)}（N∈{ns}，每类 {a.n_per}，σ={sigma:.2e}）")

    all_res = {}
    for v in [s.strip() for s in a.variants.split(",") if s.strip()]:
        rows = run(v, cases, a.profile, a.epochs)
        all_res[v] = dict(summary=summarize(rows, v), rows=rows)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(all_res, f, ensure_ascii=False)
    print(f"\n✓ -> {a.out}")


if __name__ == "__main__":
    main()
