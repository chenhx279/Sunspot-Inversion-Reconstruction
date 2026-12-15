# -*- coding: utf-8 -*-
"""
make_report.py —— 在 held-out 测试集上跑推理，产出统计结果与 markdown 报告
==========================================================================
测试集：d1 由 `splits.py` 的 `CUT_DATE = 2020-01-01` 唯一确定
        （train 165 窗 2017.06 .. 2019.12，test 279 窗 2020.01 .. 2020.10），
        训练/选模全程未使用测试窗口与几何。

产物（默认写到 report/）：
    inference_results.json     逐窗完整结果（含每个源的参数与 1σ）
    table_truth_vs_pred.csv    与真值对比的明细表
    stats.json                 汇总指标
    report.md                  完整统计与分析报告

⚠️ 真值口径（重要）
   `recognition/coordinate.pix_to_helio` 的经度符号有误（纬度正确），
   已用官方 FITS WCS 独立验证：Λ_true = 2·L0 − lon_code（误差 0.01°）。
   详见 geomfix.py 与报告「真值口径核查」一节。
⚠️ 真值只有**主导群**（dom_*），多群窗的其余群没有真值。
   因此 N 的对比对多群窗天然偏悲观，报告中按 n_groups_max 分层并明确说明。
"""
import argparse
import collections
import json
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PINN = os.path.join(os.path.dirname(_HERE), "solar_dataset", "pinn_lc")
sys.path.insert(0, _HERE)
sys.path.insert(0, _PINN)

import geomfix as G  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ------------------------------------------------------------------ 真值整理
def truth_of_window(w):
    """
    窗口真值：主导群参数（仅 has_spot 帧的圆周中位）+ 群数统计。

    经度统一为 **Stonyhurst / 中央子午距 CMD**（与模型输出同口径）。

    ⚠️ 口径说明（这里比原来更干净）：历史上 `recognition.coordinate.pix_to_helio`
       的经度符号有误，评估侧曾用 `Λ_true = 2·L0 − lon_code` 修正、再与模型的
       共转经度 Λ 比较。改到 Stonyhurst 后该修正**自动抵消**：

           CMD = Λ − L0 = (2·L0 − lon_code) − L0 = L0 − lon_code

       即 `cmd_true = wrap180(L0 − lon_code)`，不再出现 2·L0 项。
    """
    has = np.asarray(w["dom_has"], bool)
    lon_code = np.asarray(w["dom_lon"], float)
    lat = np.asarray(w["dom_lat"], float)
    au = np.asarray(w["dom_au"], float)
    ap = np.asarray(w["dom_ap"], float)
    L0 = np.asarray(w["L0"], float)
    ng = np.asarray(w["n_groups"], float)

    out = dict(n_groups_max=int(w["n_groups_max"]),
               n_med_pos=float(np.median(ng[ng > 0])) if (ng > 0).any() else 0.0,
              n_frames_spot=int(has.sum()), T=len(has),
              n_at_peak=0, dom=None)
    if has.sum() == 0:
        return out

    # 目标帧（a_total 最大帧）的群数 —— 单帧图像重建真正需要的量
    at_all = np.asarray([v if v is not None else 0.0 for v in w["a_total"]],
                       float)
    if at_all.size and np.isfinite(at_all).any():
        out["n_at_peak"] = int(ng[int(np.argmax(at_all))])

    # CMD_true = wrap180(L0 − lon_code)（逐帧算，再取圆周中位）
    cmd_fix = (L0[has] - lon_code[has] + 180.0) % 360.0 - 180.0
    ang = np.radians(cmd_fix)
    cmd_med = float(np.degrees(np.arctan2(np.median(np.sin(ang)),
                                          np.median(np.cos(ang)))))
    lon_fix = G.fix_lon(lon_code[has], L0[has])          # 共转经度（保留供参考）
    ang2 = np.radians(lon_fix)
    lon_med = float(np.degrees(np.arctan2(np.median(np.sin(ang2)),
                                          np.median(np.cos(ang2))))) % 360.0
    out["dom"] = dict(
        cmd=cmd_med,                                     # Stonyhurst —— 主口径
        lon=lon_med,                                     # 共转经度（兼容）
        lon_code=float(np.median(lon_code[has])),
        lat=float(np.median(lat[has])),
        area=float(np.median(au[has] + ap[has])),
        area_umbra=float(np.median(au[has])),
        area_penumbra=float(np.median(ap[has])),
        n_visible=int(has.sum()),
    )
    at = [v for v in w["a_total"] if v is not None]
    out["a_total_med"] = float(np.median(at)) if at else 0.0
    return out


def match_sources(pred, truth_dom):
    """
    预测源 vs 主导群真值：按**球面角距**取最近的预测源，误差在 CMD 上度量。

    角度差用 CMD（Stonyhurst），且逐源用该源的 CMD 直接相减 —— 因为 CMD 的
    差值就是真实的角度差（Λ 与 CMD 相差一个随时间变化的 L0，但同一时刻两者的
    差值相同，故对同一帧的比较无影响；这里统一用 CMD 是为了与输出口径一致）。
    """
    if truth_dom is None or not pred:
        return None
    t_cmd = float(truth_dom.get("cmd", truth_dom.get("lon", 0.0)))
    d = [G.ang_sep(truth_dom["lon"], truth_dom["lat"], s["lon"], s["lat"])
        for s in pred]
    k = int(np.argmin(d))
    s = pred[k]
    s_cmd = float(s.get("cmd", s["lon"]))
    return dict(ang=float(d[k]), src=s,
                dlon=float(abs((t_cmd - s_cmd + 180) % 360 - 180)),
               dlat=float(abs(truth_dom["lat"] - s["lat"])),
               area_rel=float(abs(s["area"] - truth_dom["area"])
                              / max(truth_dom["area"], 1e-30)),
               src_index=k + 1)


# ------------------------------------------------------------------ 主流程
def run(limit=0, epochs=200, seed=0, device=None,
        n_max=3, ckpt=None):
    import splits
    from pipeline import SolarSpotInverter

    # 先断言划分无泄漏（窗口不重叠、几何不共享），任何泄漏都直接失败
    splits.verify_disjoint()

    wins = splits.d1_windows(splits.TEST)
    if limit:
        wins = wins[:limit]
    print(f"测试集：d1/{splits.TEST}  {len(wins)} 窗  "
          f"({splits.d1_dates(splits.TEST)[0]} .. {splits.d1_dates(splits.TEST)[1]})")

    inv = SolarSpotInverter(profile="d1", use_amortized=True,
                            n_max=n_max,
                            refine_epochs=epochs, device=device, ckpt=ckpt)
    print(f"摊销权重：{os.path.basename(inv.amort.ckpt) if inv.amort else '未使用'}")
    print(f"N 判定：count 层 BIC（0..{n_max}）；PINN 仅在选定 N 上精修位置")

    rng = np.random.default_rng(seed)
    del rng
    recs, t0 = [], time.time()
    for i, w in enumerate(wins):
        y = np.asarray(w["dF_rel"], float)
        B0 = np.asarray(w["B0"], float)
        L0 = np.asarray(w["L0"], float)
        ts = time.time()
        out = inv.predict(y, B0, L0)
        dt = time.time() - ts

        tr = truth_of_window(w)
        m = match_sources(out["sources"], tr.get("dom"))
        # ---- 逐帧可见性加权的经度误差（比窗级中位更公允）----
        vis_dlon, vis_n = [], 0
        if out["sources"]:
            B0a = np.asarray(w["B0"], float)
            L0a = np.asarray(w["L0"], float)
            hasF = np.asarray(w["dom_has"], bool)
            lonF = np.asarray(w["dom_lon"], float)
            src0 = max(out["sources"], key=lambda s: s.get("mu") or -9.0)
            lam_p = float(src0.get("lon", 0.0))
            lat_p = float(src0.get("lat", 0.0))
            for i in np.where(hasF)[0]:
                mu_i = (np.sin(np.radians(lat_p)) * np.sin(np.radians(B0a[i]))
                        + np.cos(np.radians(lat_p))
                        * np.cos(np.radians(B0a[i]))
                        * np.cos(np.radians(lam_p - L0a[i])))
                if mu_i <= 0.2:
                    continue
                cmd_t = (L0a[i] - lonF[i] + 180.0) % 360.0 - 180.0
                cmd_p = (lam_p - L0a[i] + 180.0) % 360.0 - 180.0
                vis_dlon.append(abs((cmd_t - cmd_p + 180.0) % 360.0 - 180.0))
            vis_n = len(vis_dlon)
        recs.append(dict(
            sample_id=w["sample_id"], date=w["end_T_REC"][:10],
            start=w["start_T_REC"][:10], end=w["end_T_REC"][:10],
            n_true_max=tr["n_groups_max"], n_true_med=tr["n_med_pos"],
            n_true_peak=tr.get("n_at_peak", 0),
            n_frames_spot=tr["n_frames_spot"], T=tr["T"],
            truth=tr.get("dom"), a_total_med=tr.get("a_total_med"),
            n_pred=out["n"], model=out["source_model"],
            n_model_bic=out.get("n_model_bic"),
            n_count_hat=out["n_count_hat"], n_conf=out["n_conf"],
            n_band=out["n_band"], n_ambiguous=out["n_ambiguous"],
            n_candidates=out.get("n_candidates"),
            sources=out["sources"],
            flux_r2=out["flux_r2"], chi2_dof=out["chi2_per_dof"],
            collapsed=out["collapsed"], sigma=out["sigma"],
            vis_dlon=vis_dlon, vis_n=vis_n,
            family_alt=out.get("family_alt"),
            match=m, sec=dt,
        ))
        if (i + 1) % 25 == 0 or i == len(wins) - 1:
            el = time.time() - t0
            print(f"  {i+1}/{len(wins)}  [{el:.0f}s，"
                  f"{el/(i+1):.2f}s/窗]", flush=True)
    return recs


# ------------------------------------------------------------------ 汇总
def pct(a, q):
    a = np.asarray([v for v in a if np.isfinite(v)], float)
    return float(np.percentile(a, q)) if a.size else float("nan")


def summarize(recs):
    n = len(recs)
    n_t = np.array([r["n_true_max"] for r in recs])
    n_p = np.array([r["n_pred"] for r in recs])
    n_med = np.array([round(r["n_true_med"]) for r in recs])

    s = dict(n=n, sec_per_window=float(np.mean([r["sec"] for r in recs])),
             total_sec=float(np.sum([r["sec"] for r in recs])))

    # N
    s["n_pred_dist"] = {int(k): int(v) for k, v in
                        zip(*np.unique(n_p, return_counts=True))}
    s["n_true_max_dist"] = {int(k): int(v) for k, v in
                            zip(*np.unique(n_t, return_counts=True))}
    s["n_acc_vs_max"] = float((n_t == n_p).mean())
    s["n_acc_vs_med"] = float((n_med == n_p).mean())
    s["n_mae_vs_max"] = float(np.abs(n_t - n_p).mean())
    # ---- 任务相关指标：单帧图像重建需要「目标帧群数」与「是否要画黑子」----
    n_pk = np.array([r.get("n_true_peak", 0) for r in recs])
    s["n_acc_vs_peak"] = float((n_pk == n_p).mean())
    s["n_mae_vs_peak"] = float(np.abs(n_pk - n_p).mean())
    s["has_spot_acc"] = float(((n_pk > 0) == (n_p > 0)).mean())
    # ---- 可见帧加权的经度误差（比窗级中位更公允，见报告 §9.1）----
    vd = []
    for r in recs:
        vd.extend(r.get("vis_dlon") or [])
    s["dlon_vis"] = dict(n=len(vd), med=pct(vd, 50), p25=pct(vd, 25),
                         p75=pct(vd, 75))
    s["n_true_peak_dist"] = {int(k): int(v) for k, v in
                             zip(*np.unique(n_pk, return_counts=True))}
    s["n_peak_mode"] = int(collections.Counter(n_pk.tolist()).most_common(1)[0][0])
    s["n_peak_mode_acc"] = float(np.mean(n_pk == s["n_peak_mode"]))
    lim = max(int(n_t.max()), int(n_p.max()), 1) + 1
    M = np.zeros((lim, lim), int)
    for a, b in zip(n_t, n_p):
        M[int(a), int(b)] += 1
    s["confusion_vs_max"] = M.tolist()

    # 源数偏差方向
    s["over_detect"] = float((n_p > n_t).mean())
    s["under_detect"] = float((n_p < n_t).mean())

    # 模型族与诊断
    fam = {}
    for r in recs:
        fam[r["model"]] = fam.get(r["model"], 0) + 1
    s["model_family"] = fam
    s["collapsed_rate"] = float(np.mean([r["collapsed"] for r in recs]))
    s["ambiguous_rate"] = float(np.mean([r["n_ambiguous"] for r in recs]))
    s["mean_conf"] = float(np.mean([r["n_conf"] for r in recs]))

    # 拟合优度
    for k in ("flux_r2", "chi2_dof"):
        v = [r[k] for r in recs]
        s[k] = dict(med=pct(v, 50), p10=pct(v, 10), p90=pct(v, 90))

    # 参数误差（仅匹配成功）
    for k in ("dlon", "dlat", "area_rel", "ang"):
        v = [r["match"][k] for r in recs if r["match"]]
        s[k] = dict(n=len(v), med=pct(v, 50), p25=pct(v, 25),
                    p75=pct(v, 75), p90=pct(v, 90), mean=float(np.mean(v)) if v else float("nan"))

    # 按真实群数分层
    strata = {}
    for key in sorted(set(int(x) for x in n_t)):
        sub = [r for r in recs if r["n_true_max"] == key]
        sp = [r for r in sub if r["match"]]
        strata[key] = dict(
            n=len(sub),
            n_acc=float(np.mean([r["n_pred"] == key for r in sub])),
            n_pred_dist={int(k): int(v) for k, v in
                         zip(*np.unique([r["n_pred"] for r in sub],
                                        return_counts=True))},
            dlon_med=pct([r["match"]["dlon"] for r in sp], 50),
            dlat_med=pct([r["match"]["dlat"] for r in sp], 50),
            area_med=pct([r["match"]["area_rel"] for r in sp], 50),
            r2_med=pct([r["flux_r2"] for r in sub], 50),
        )
    s["strata"] = strata

    # 按活动强度（a_total 中位）分层
    act = [(r["a_total_med"] or 0.0, r) for r in recs]
    act.sort(key=lambda t: t[0])
    tert = [act[:n // 3], act[n // 3: 2 * n // 3], act[2 * n // 3:]]
    s["activity_strata"] = []
    for nm, chunk in zip(("低", "中", "高"), tert):
        sub = [r for _, r in chunk]
        if not sub:
            continue
        sp = [r for r in sub if r["match"]]
        s["activity_strata"].append(dict(
            label=nm, n=len(sub),
            a_lo=float(min(x["a_total_med"] or 0 for x in sub)),
            a_hi=float(max(x["a_total_med"] or 0 for x in sub)),
            n_acc=float(np.mean([r["n_pred"] == r["n_true_max"] for r in sub])),
            dlon_med=pct([r["match"]["dlon"] for r in sp], 50),
            r2_med=pct([r["flux_r2"] for r in sub], 50)))

    # 按真值可见帧数分层（关键：极小期很多窗只有 1~2/56 帧有黑子，
    # 这类窗"整窗判 N=0"在物理上可辩护，不应与持续可见的窗混在一起算准确率）
    bins = [(1, 5), (6, 20), (21, 40), (41, 10 ** 6)]
    s["persistence_strata"] = []
    for lo, hi in bins:
        sub = [r for r in recs if lo <= r["n_frames_spot"] <= hi]
        if not sub:
            continue
        sp = [r for r in sub if r["match"]]
        s["persistence_strata"].append(dict(
            label=f"{lo}-{hi if hi < 10 ** 6 else '∞'} 帧",
            n=len(sub),
            frac=float(len(sub) / n),
            n_acc=float(np.mean([r["n_pred"] == r["n_true_max"] for r in sub])),
            n_mae=float(np.mean([abs(r["n_pred"] - r["n_true_max"])
                                 for r in sub])),
            n0_rate=float(np.mean([r["n_pred"] == 0 for r in sub])),
            dlon_med=pct([r["match"]["dlon"] for r in sp], 50),
            area_med=pct([r["match"]["area_rel"] for r in sp], 50),
            r2_med=pct([r["flux_r2"] for r in sub], 50)))

    # 按源模型族分层 —— 两族的位置可信度差别极大，混在一起统计会掩盖问题
    s["family_strata"] = []
    for fam in sorted({r["model"] for r in recs}):
        sub = [r for r in recs if r["model"] == fam]
        sp = [r for r in sub if r["match"]]
        s["family_strata"].append(dict(
            label=fam, n=len(sub), n_matched=len(sp),
            frac=float(len(sub) / n),
            n_acc=float(np.mean([r["n_pred"] == r["n_true_max"] for r in sub])),
            dlon_med=pct([r["match"]["dlon"] for r in sp], 50),
            dlat_med=pct([r["match"]["dlat"] for r in sp], 50),
            area_med=pct([r["match"]["area_rel"] for r in sp], 50),
            r2_med=pct([r["flux_r2"] for r in sub], 50)))

    # 按「纬度是否贴边界」分层 —— 纬度贴边说明该源在盘面上没被定位住，
    # 经度随之失去意义；这几档必须分开看。
    def _latgrp(r, lo, hi):
        la = abs(r["match"]["src"].get("lat", 99.0))
        return lo <= la < hi
    s["latgrp_strata"] = []
    for label, lo, hi in (("|φ|<20°（自由）", 0.0, 20.0),
                          ("20°≤|φ|<29.5°（近边界）", 20.0, 29.5),
                          ("|φ|≥29.5°（贴边界）", 29.5, 91.0)):
        sub = [r for r in recs if r["match"] and _latgrp(r, lo, hi)]
        if not sub:
            continue
        s["latgrp_strata"].append(dict(
            label=label, n=len(sub),
            frac=float(len(sub) / max(s["dlon"]["n"], 1)),
            dlon_med=pct([r["match"]["dlon"] for r in sub], 50),
            dlon_p75=pct([r["match"]["dlon"] for r in sub], 75),
            ang_med=pct([r["match"]["ang"] for r in sub], 50),
            r2_med=pct([r["flux_r2"] for r in sub], 50),
            pinn_frac=float(np.mean([r["model"] == "pinn" for r in sub]))))
    return s


def dump_csv(recs, path):
    import csv
    cols = ["sample_id", "date", "T", "n_frames_spot",
            "n_true_max", "n_true_med", "n_pred", "model", "n_count_hat",
            "n_conf", "tr_lon", "tr_lat", "tr_area",
            "pr_lon", "pr_lat", "pr_area", "dlon", "dlat", "area_rel",
            "flux_r2", "chi2_dof", "collapsed"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        for r in recs:
            t = r["truth"] or {}
            m = r["match"]
            s = m["src"] if m else {}
            wr.writerow([
                r["sample_id"], r["date"], r["T"], r["n_frames_spot"],
                r["n_true_max"], round(r["n_true_med"], 1), r["n_pred"],
                r["model"], r["n_count_hat"], round(r["n_conf"], 3),
                _r(t.get("lon"), 2), _r(t.get("lat"), 2), _e(t.get("area")),
                _r(s.get("lon"), 2), _r(s.get("lat"), 2), _e(s.get("area")),
                _r(m["dlon"] if m else None, 2),
                _r(m["dlat"] if m else None, 2),
                _r(m["area_rel"] if m else None, 3),
                _r(r["flux_r2"], 4), _r(r["chi2_dof"], 2),
                int(bool(r["collapsed"]))])


def _r(v, n=2):
    return "" if v is None or not np.isfinite(v) else round(float(v), n)


def _e(v):
    return "" if v is None or not np.isfinite(v) else f"{float(v):.3e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-max", type=int, default=3)
    ap.add_argument("--ckpt", default=None,
                    help="摊销网络权重路径（默认用 amortized.py 的 CKPT_V3）")
    ap.add_argument("--outdir", default=_HERE)
    a = ap.parse_args()

    recs = run(limit=a.limit, epochs=a.epochs, seed=a.seed,
               n_max=a.n_max, ckpt=a.ckpt)
    s = summarize(recs)

    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "inference_results.json"), "w",
              encoding="utf-8") as f:
        json.dump(recs, f, ensure_ascii=False)
    with open(os.path.join(a.outdir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)
    dump_csv(recs, os.path.join(a.outdir, "table_truth_vs_pred.csv"))

    print("\n" + "=" * 70)
    print(f"测试集 {s['n']} 窗   推理 {s['sec_per_window']:.2f} s/窗")
    print(f"【任务相关】N 精确率(对 n_at_peak) = {s['n_acc_vs_peak']:.3f}   "
          f"MAE = {s['n_mae_vs_peak']:.2f}")
    print(f"【任务相关】「要不要画黑子」二分类准确率 = {s['has_spot_acc']:.3f}")
    print(f"参考: N 精确率(对 n_groups_max) = {s['n_acc_vs_max']:.3f}   "
          f"MAE = {s['n_mae_vs_max']:.2f}")
    print(f"参考: 恒判 n_at_peak 众数 {s['n_peak_mode']} 的基线 = "
          f"{s['n_peak_mode_acc']:.3f}")
    print(f"Δlon 中位 {s['dlon']['med']:.1f}°（窗级，含背面源）   "
          f"可见帧 Δlon 中位 {s['dlon_vis']['med']:.1f}°（n={s['dlon_vis']['n']} 帧）")
    print(f"Δlat 中位 {s['dlat']['med']:.1f}°   "
          f"面积误差中位 {s['area_rel']['med']:.2f}")
    print(f"flux R² 中位 {s['flux_r2']['med']:.3f}")
    if s.get("persistence_strata"):
        print("-" * 70)
        print("按真值可见帧数分层（持久可见才是可判定的对象）：")
        for d in s["persistence_strata"]:
            print(f"  {d['label']:>10s}  n={d['n']:3d} ({d['frac']*100:4.0f}%)  "
                  f"N准确率={d['n_acc']:.3f}  判0率={d['n0_rate']:.2f}  "
                  f"Δlon={d['dlon_med']:.1f}°  R²={d['r2_med']:.3f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
