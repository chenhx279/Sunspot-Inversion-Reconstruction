# -*- coding: utf-8 -*-
"""
recognition 黑子参数  vs  外部官方真值  对比脚本

用法
----
    python run_compare.py                 # 默认每段抽样 10 帧
    python run_compare.py --per-seg 5
    python run_compare.py --reuse         # 复用已缓存的 recognition 结果

两个真值来源（详见 truth_sources.py 模块文档）
---------------------------------------------
A. **NOAA / USAF-MWL 逐日黑子群报告**（目视观测，1981-2016）
   可对比：群数、经纬度、总面积(MSH)、黑子数 NN。
   覆盖本项目 01_data(2013-2015) 与 02_data 的 2016 年部分。

B. **SDO/HMI SHARP**（``hmi.sharp_720s``，JSOC，2010-）
   与本项目图像同源。``LON_FWT/LAT_FWT`` 是磁通量加权质心的 Stonyhurst 经纬度，
   与 recognition 同约定，**只用于位置验证**（覆盖全部 5 段）。
   其 ``AREA``/``AREA_ACR`` 是全活动区强场面积（含无半影的谱斑），
   与"黑子面积"口径不同，因此不参与面积对比。

输出（均在本目录）
------------------
    recognition_sample.csv   重跑 recognition 得到的逐群参数
    truth_usaf_mwl.csv       USAF-MWL 目视真值
    truth_sharp.csv          HMI SHARP 真值
    matched_pairs_usaf.csv   与目视真值的逐对匹配
    matched_pairs_sharp.csv  与 SHARP 的逐群位置匹配
    compare_per_day_usaf.csv 逐日计数/面积
    compare_summary.json     汇总统计
"""

import os
import sys
import json
import argparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RECOG_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, RECOG_ROOT)

import config as rec_config                       # noqa: E402
import sunspot_detect                             # noqa: E402
import sunspot_group                              # noqa: E402
from config import resolve_config                 # noqa: E402
import truth_sources as TS                        # noqa: E402

MATCH_RADIUS_DEG = 15.0      # 群心角距匹配半径
AREA_FLOOR_MSH = 20.0        # 与 MIN_GROUP_AREA_MSH 一致

OUT_REC = os.path.join(HERE, "recognition_sample.csv")
OUT_USAF = os.path.join(HERE, "truth_usaf_mwl.csv")
OUT_SHARP = os.path.join(HERE, "truth_sharp.csv")
OUT_PAIRS_U = os.path.join(HERE, "matched_pairs_usaf.csv")
OUT_PAIRS_S = os.path.join(HERE, "matched_pairs_sharp.csv")
OUT_DAY_U = os.path.join(HERE, "compare_per_day_usaf.csv")
OUT_SUM = os.path.join(HERE, "compare_summary.json")


# --------------------------------------------------------------------------
def sample_frames(per_seg):
    picks = []
    for seg_id, seg in rec_config.SEGMENTS.items():
        d = os.path.join(rec_config.FITS_ROOT, seg["dir"])
        if not os.path.isdir(d):
            continue
        files = sorted(f for f in os.listdir(d) if f.endswith(".fits"))
        if not files:
            continue
        for i in np.unique(np.linspace(0, len(files) - 1, per_seg).round().astype(int)):
            picks.append((seg_id, os.path.join(d, files[i])))
    return picks


def frame_date_from_path(path):
    tok = os.path.basename(path).split(".")[2]          # 20130101_000000_TAI
    ymd = tok.split("_")[0]
    iso = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
    return iso, f"{ymd[:4]}.{ymd[4:6]}.{ymd[6:8]}_00:00:00_TAI"


def run_recognition(picks):
    from astropy.io import fits
    import gc
    cfg = resolve_config(rec_config.DetectionConfig())
    rows = []
    for k, (seg_id, path) in enumerate(picks, 1):
        iso, _ = frame_date_from_path(path)
        try:
            with fits.open(path) as hd:
                hdr = hd[1].header.copy()
                data = hd[1].data.astype(np.float32)
            seg = sunspot_detect.detect(hdr, data, cfg)
            recs, _, n = sunspot_group.analyze(hdr, data, seg, cfg)
            for r in recs:
                r = dict(r)
                r["seg"] = seg_id
                r["iso_date"] = iso
                rows.append(r)
            print(f"  [{k}/{len(picks)}] {iso} seg{seg_id}: {n} 群")
        except Exception as e:
            print(f"  [{k}/{len(picks)}] {iso} seg{seg_id}: 失败 {type(e).__name__}: {e}")
        finally:
            gc.collect()
    return pd.DataFrame(rows)


def angular_sep(lon1, lat1, lon2, lat2):
    l1, b1, l2, b2 = map(np.radians, (lon1, lat1, lon2, lat2))
    x1 = np.cos(b1) * np.cos(l1); y1 = np.cos(b1) * np.sin(l1); z1 = np.sin(b1)
    x2 = np.cos(b2) * np.cos(l2); y2 = np.cos(b2) * np.sin(l2); z2 = np.sin(b2)
    return np.degrees(np.arccos(np.clip(x1 * x2 + y1 * y2 + z1 * z2, -1.0, 1.0)))


def greedy_match(rec_df, tru_df, radius=MATCH_RADIUS_DEG):
    """一对一贪心匹配（按角距升序）。"""
    cands = []
    for i, r in rec_df.iterrows():
        for j, t in tru_df.iterrows():
            if not np.isfinite(r["lon"]) or not np.isfinite(t["lon"]):
                continue
            d = angular_sep(r["lon"], r["lat"], t["lon"], t["lat"])
            if d <= radius:
                cands.append((d, i, j))
    cands.sort(key=lambda x: x[0])
    used_r, used_t, pairs = set(), set(), []
    for d, i, j in cands:
        if i in used_r or j in used_t:
            continue
        used_r.add(i); used_t.add(j)
        pairs.append({"dsep": d, "rec_idx": i, "tru_idx": j})
    return (pairs,
            [i for i in rec_df.index if i not in used_r],
            [j for j in tru_df.index if j not in used_t])


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-seg", type=int, default=10)
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()

    picks = sample_frames(args.per_seg)
    print(f"抽样 {len(picks)} 帧")

    if args.reuse and os.path.exists(OUT_REC):
        rec = pd.read_csv(OUT_REC)
        print(f"复用 {OUT_REC} ({len(rec)} 群)")
    else:
        print("重跑 recognition …")
        rec = run_recognition(picks)
        rec.to_csv(OUT_REC, index=False, na_rep="NULL")
        print(f"写入 {OUT_REC} ({len(rec)} 群)")
    rec = rec[rec["area_spot_msh"] >= AREA_FLOOR_MSH].reset_index(drop=True)
    print(f"按 {AREA_FLOOR_MSH:.0f} MSH 下限过滤后 {len(rec)} 群")

    date_seg = {frame_date_from_path(p)[0]: s for s, p in picks}
    dates = sorted(date_seg)
    stats = {}

    # ---------------- 真值 A：NOAA/USAF-MWL ----------------
    years = sorted({int(d[:4]) for d in dates})
    print("读取 NOAA/USAF-MWL 逐日报告 …")
    usaf = TS.load_usaf_mwl([y for y in years if y <= 2016])
    rows = []
    for d in dates:
        if int(d[:4]) > 2016:
            continue
        for e in TS.select_nearest_time(usaf, d):
            rows.append({"iso_date": d, **e})
    df_usaf = pd.DataFrame(rows)

    if len(df_usaf):
        df_usaf = df_usaf[df_usaf["area"] >= AREA_FLOOR_MSH].reset_index(drop=True)
        df_usaf.to_csv(OUT_USAF, index=False, na_rep="NULL")
        print(f"写入 {OUT_USAF} ({len(df_usaf)} 活动区, {df_usaf['iso_date'].nunique()} 天)")

        pairs, day_rows = [], []
        for d in sorted(set(df_usaf["iso_date"])):
            r_day = rec[rec["iso_date"] == d].reset_index(drop=True)
            t_day = df_usaf[df_usaf["iso_date"] == d].reset_index(drop=True)
            pr, ur, ut = greedy_match(r_day, t_day)
            for p in pr:
                rr, tt = r_day.loc[p["rec_idx"]], t_day.loc[p["tru_idx"]]
                pairs.append({
                    "iso_date": d, "seg": date_seg.get(d), "dsep_deg": p["dsep"],
                    "rec_lon": rr["lon"], "rec_lat": rr["lat"],
                    "rec_area_msh": rr["area_spot_msh"],
                    "rec_umbra_msh": rr["area_umbra_msh"],
                    "rec_penumbra_msh": rr["area_penumbra_msh"],
                    "rec_n_components": rr.get("n_components"),
                    "tru_lon": tt["lon"], "tru_lat": tt["lat"],
                    "tru_area": tt["area"], "tru_nn": tt["nn"],
                    "tru_noaa": tt["noaa"], "tru_zurich": tt["zurich"],
                    "dlon": rr["lon"] - tt["lon"],
                    "dlat": rr["lat"] - tt["lat"],
                    "area_ratio": rr["area_spot_msh"] / tt["area"] if tt["area"] else np.nan,
                })
            day_rows.append({
                "iso_date": d, "seg": date_seg.get(d),
                "n_rec": len(r_day), "n_tru": len(t_day),
                "n_matched": len(pr), "n_missed": len(ut), "n_extra": len(ur),
                "area_rec_sum": float(r_day["area_spot_msh"].sum()),
                "area_tru_sum": float(t_day["area"].sum()),
            })
        df_pairs = pd.DataFrame(pairs)
        df_pairs.to_csv(OUT_PAIRS_U, index=False, na_rep="NULL")
        df_day = pd.DataFrame(day_rows)
        df_day["area_sum_ratio"] = (df_day["area_rec_sum"] /
                                    df_day["area_tru_sum"].replace(0, np.nan))
        df_day.to_csv(OUT_DAY_U, index=False, na_rep="NULL")
        stats["usaf_mwl"] = {
            "n_days": int(len(df_day)),
            "n_rec": int(df_day["n_rec"].sum()),
            "n_tru": int(df_day["n_tru"].sum()),
            "n_matched": int(df_day["n_matched"].sum()),
            "n_missed": int(df_day["n_missed"].sum()),
            "n_extra": int(df_day["n_extra"].sum()),
            "count_ratio": float(df_day["n_rec"].sum() / max(1, df_day["n_tru"].sum())),
            "dlon_median": float(np.median(np.abs(df_pairs["dlon"]))),
            "dlat_median": float(np.median(np.abs(df_pairs["dlat"]))),
            "dsep_median": float(np.median(df_pairs["dsep_deg"])),
            "area_ratio_median": float(np.nanmedian(df_pairs["area_ratio"])),
            "area_ratio_p16": float(np.nanpercentile(df_pairs["area_ratio"], 16)),
            "area_ratio_p84": float(np.nanpercentile(df_pairs["area_ratio"], 84)),
            "area_rel_err_median": float(np.nanmedian(np.abs(df_pairs["area_ratio"] - 1))),
            "day_area_ratio_median": float(np.nanmedian(df_day["area_sum_ratio"])),
            "per_seg": {int(k): {
                "n_days": int(v["iso_date"].nunique()),
                "n_rec": int(v["n_rec"].sum()), "n_tru": int(v["n_tru"].sum()),
                "n_matched": int(v["n_matched"].sum()),
            } for k, v in df_day.groupby("seg")},
        }

    # ---------------- 真值 B：HMI SHARP（位置） ----------------
    print("查询 JSOC hmi.sharp_720s …")
    rows = []
    for d in dates:
        try:
            for e in TS.fetch_sharp(f"{d[:4]}.{d[5:7]}.{d[8:10]}_00:00:00_TAI"):
                rows.append({"iso_date": d, **e})
        except Exception as e:
            print(f"  SHARP {d} 失败: {type(e).__name__}: {e}")
    df_sharp = pd.DataFrame(rows)

    if len(df_sharp):
        df_sharp.to_csv(OUT_SHARP, index=False, na_rep="NULL")
        print(f"写入 {OUT_SHARP} ({len(df_sharp)} HARP, {df_sharp['iso_date'].nunique()} 天)")
        rows = []
        for d in sorted(set(df_sharp["iso_date"])):
            r_day = rec[rec["iso_date"] == d]
            t_day = df_sharp[df_sharp["iso_date"] == d].dropna(subset=["lon", "lat"])
            if not len(t_day):
                continue
            for _, rr in r_day.iterrows():
                dd = angular_sep(rr["lon"], rr["lat"], t_day["lon"].to_numpy(),
                                 t_day["lat"].to_numpy())
                j = int(np.argmin(dd))
                tt = t_day.iloc[j]
                rows.append({
                    "iso_date": d, "seg": date_seg.get(d),
                    "rec_lon": rr["lon"], "rec_lat": rr["lat"],
                    "rec_area_msh": rr["area_spot_msh"],
                    "harpnum": tt["harpnum"], "noaa": tt["noaa"],
                    "sharp_lon": tt["lon"], "sharp_lat": tt["lat"],
                    "sharp_area": tt["area"], "sharp_area_acr": tt["area_acr"],
                    "dlon": rr["lon"] - tt["lon"],
                    "dlat": rr["lat"] - tt["lat"],
                    "dsep_deg": float(dd[j]),
                })
        df_ps = pd.DataFrame(rows)
        df_ps.to_csv(OUT_PAIRS_S, index=False, na_rep="NULL")
        stats["hmi_sharp"] = {
            "n_days": int(df_ps["iso_date"].nunique()),
            "n_groups": int(len(df_ps)),
            "dlon_median": float(np.median(np.abs(df_ps["dlon"]))),
            "dlat_median": float(np.median(np.abs(df_ps["dlat"]))),
            "dsep_median": float(np.median(df_ps["dsep_deg"])),
            "dsep_p90": float(np.percentile(df_ps["dsep_deg"], 90)),
            "frac_within_5deg": float((df_ps["dsep_deg"] <= 5).mean()),
            "per_seg": {int(k): {
                "n_groups": int(len(v)),
                "dlon_median": float(np.median(np.abs(v["dlon"]))),
                "dlat_median": float(np.median(np.abs(v["dlat"]))),
                "dsep_median": float(np.median(v["dsep_deg"])),
            } for k, v in df_ps.groupby("seg")},
        }

    summary = {
        "generated_by": "recognition/data_validation/compare/run_compare.py",
        "sources": {
            "usaf_mwl": {"desc": "NOAA/NCEI usaf_mwl 逐日黑子群报告（目视，1981-2016）",
                         "used_for": "群数 / 经纬度 / 总面积(MSH) / 黑子数"},
            "hmi_sharp": {"desc": "JSOC hmi.sharp_720s（SDO/HMI，2010-）",
                          "used_for": "仅位置（LON_FWT/LAT_FWT），覆盖全部 5 段"},
        },
        "params": {"match_radius_deg": MATCH_RADIUS_DEG,
                   "area_floor_msh": AREA_FLOOR_MSH,
                   "per_segment_samples": args.per_seg,
                   "n_frames": len(picks)},
        "stats": stats,
    }
    with open(OUT_SUM, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"写入 {OUT_SUM}")

    print("\n===== 汇总 =====")
    for tag, s in stats.items():
        print(f"[{tag}]")
        for k, v in s.items():
            if k != "per_seg":
                print(f"    {k} = {v}")


if __name__ == "__main__":
    main()
