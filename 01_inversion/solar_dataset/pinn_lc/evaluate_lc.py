# -*- coding: utf-8 -*-
"""
evaluate_lc.py —— 光变曲线 PINN 评估
======================================
指标
----
① 光变曲线拟合   : R² 与 残差/噪声
② 面积            : (A_u+A_p) 相对误差（对**主导群**与**全群 a_total** 两种口径）
③ 位置            : 球面角距（度）—— ⚠️ 必须与**可辨识性**一起读
④ 消融对比        : 用 Φ(μ) vs Φ≡1

用法
----
    & "E:\\Anaconda\\envs\\opensora12\\python.exe" evaluate_lc.py
"""
import os
import sys
import json
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config_lc as C


def _nan_arr(x):
    return np.array([np.nan if v is None else float(v) for v in x], dtype=float)


def angular_distance(lon1, lat1, lon2, lat2):
    a1, b1 = np.deg2rad(lat1), np.deg2rad(lat2)
    dl = np.deg2rad(lon1 - lon2)
    cosd = np.sin(a1) * np.sin(b1) + np.cos(a1) * np.cos(b1) * np.cos(dl)
    return np.rad2deg(np.arccos(np.clip(cosd, -1, 1)))


def load_records(tag):
    p = os.path.join(C.OUT_DIR, f"pred_{tag}.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def per_window(rec):
    """单窗指标。"""
    obs = _nan_arr(rec["dF_obs"])
    hat = _nan_arr(rec["dF_hat"])
    has = np.array(rec["has_true"], dtype=bool)

    # ① 拟合 R²
    ss_res = np.nansum((hat - obs) ** 2)
    ss_tot = np.nansum((obs - np.nanmean(obs)) ** 2)
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)

    # ② 面积
    ap_pred = (_nan_arr(rec["au_pred"][0]) + _nan_arr(rec["ap_pred"][0]))
    ap_true_dom = _nan_arr(rec["au_true"]) + _nan_arr(rec["ap_true"])
    a_tot = _nan_arr(rec["a_total_true"])
    m = has & np.isfinite(ap_true_dom) & (ap_true_dom > 0)
    area_err_dom = (np.median(np.abs(ap_pred[m] - ap_true_dom[m])
                              / ap_true_dom[m]) if m.any() else np.nan)
    m2 = has & np.isfinite(a_tot) & (a_tot > 0)
    area_err_tot = (np.median(np.abs(ap_pred[m2] - a_tot[m2]) / a_tot[m2])
                    if m2.any() else np.nan)
    area_pred_med = float(np.median(ap_pred[m])) if m.any() else np.nan
    area_true_med = float(np.median(ap_true_dom[m])) if m.any() else np.nan

    # ③ 位置（只在含黑子帧上）
    pos = np.nan
    if m.any():
        lon_p = _nan_arr(rec["lon_pred"][0])[m]
        lat_p = _nan_arr(rec["lat_pred"][0])[m]
        lon_t = _nan_arr(rec["lon_true"])[m]
        lat_t = _nan_arr(rec["lat_true"])[m]
        ok = np.isfinite(lon_t) & np.isfinite(lat_t)
        if ok.any():
            pos = float(np.median(angular_distance(lon_p[ok], lat_p[ok],
                                                   lon_t[ok], lat_t[ok])))
    return dict(r2=r2, area_err_dom=area_err_dom, area_err_tot=area_err_tot,
                area_pred_med=area_pred_med, area_true_med=area_true_med,
                pos_med=pos, n_spot_frames=int(m.sum()))


def summarize(recs, name):
    rows = [dict(sample_id=r["sample_id"], split=r["split"], **per_window(r))
            for r in recs]
    tr = [x for x in rows if x["split"] == C.SPLIT_TRAIN]
    te = [x for x in rows if x["split"] == C.SPLIT_VALID]

    def agg(rs):
        if not rs:
            return {}
        f = lambda k: float(np.nanmedian([x[k] for x in rs]))      # noqa: E731
        return dict(n=len(rs), r2=f("r2"),
                    area_err_dom=f("area_err_dom"), area_err_tot=f("area_err_tot"),
                    pos_med=f("pos_med"))

    return rows, agg(tr), agg(te)


def main():
    print("=" * 78)
    print("光变曲线 PINN · 评估")
    print("=" * 78)

    out = {}
    for tag, label in (("phi", "Φ(μ)"), ("nophi", "Φ≡1")):
        recs = load_records(tag)
        if recs is None:
            print(f"\n[{label}] 无产物 pred_{tag}.json（跳过）")
            continue
        rows, a_tr, a_te = summarize(recs, tag)
        out[tag] = dict(train=a_tr, test=a_te)
        print(f"\n{'='*78}\n[{label}]  窗口 {len(recs)}\n{'='*78}")
        print(f"  {'集合':10s} {'n':>4s} {'拟合R²':>8s} {'面积误差(对主导群)':>18s} "
              f"{'面积误差(对全群)':>16s} {'位置中位(°)':>12s}")
        for nm, a in (("train", a_tr), ("test", a_te)):
            if not a:
                continue
            print(f"  {nm:10s} {a['n']:4d} {a['r2']:8.4f} "
                  f"{a['area_err_dom']:18.3f} {a['area_err_tot']:16.3f} "
                  f"{a['pos_med']:12.2f}")

    # ---- 消融对比 ----
    if "phi" in out and "nophi" in out:
        print(f"\n{'='*78}\n消融：Φ(μ) 是否带来增益\n{'='*78}")
        for nm in ("train", "test"):
            a, b = out["nophi"].get(nm), out["phi"].get(nm)
            if not a or not b:
                continue
            print(f"  [{nm}] 拟合R² {b['r2']:.4f} vs {a['r2']:.4f} "
                  f"(Δ={b['r2']-a['r2']:+.4f})   "
                  f"位置 {b['pos_med']:.2f}° vs {a['pos_med']:.2f}° "
                  f"(Δ={b['pos_med']-a['pos_med']:+.2f}°)")

    with open(os.path.join(C.OUT_DIR, "eval_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n✓ -> {C.OUT_DIR}/eval_summary.json")


if __name__ == "__main__":
    main()
