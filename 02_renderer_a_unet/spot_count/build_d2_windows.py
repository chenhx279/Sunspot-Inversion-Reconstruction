"""
把 `build_d2_truth.py` 产出的**逐帧**黑子真值聚合到 d2 的 **32 帧窗口**上。

d2 索引 `06_dataset_index/dataset_index.jsonl` 的 `flux_T_REC` 是 32 个
`YYYY.MM.DD_00:00:00.000_TAI` 时间戳（24h 采样 = 32 天物理跨度），
本脚本据此逐帧查真值表，产出窗口级标签与逐群轨迹。

输出（spot_count/d2_truth/）
----
· `d2_windows.csv`       每行一个窗口：n_groups_max / n_peak / has_spot / 缺失帧数
· `d2_windows_groups.jsonl` 每行一个窗口的逐帧逐群轨迹（多源评估用）

口径
----
· `n_peak`（窗内 n_groups 的峰值）= 与 d1 报告里 `n_at_peak` 一致的主指标
· `n_groups_max` = 窗内某帧出现过的**最多群数**（d1 报告里 30.1% 的那个指标）
· `n_med_pos` = 只对 n_groups>0 的帧取中位数（反映「有黑子时几个群」）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IDX = ROOT / "solar_lightcurve_dataset_2" / "06_dataset_index" / "dataset_index.jsonl"
TRUTH = ROOT / "spot_count" / "d2_truth"


def norm_date(s: str) -> str:
    """'2013.01.01_00:00:00.000_TAI' / '20130203_2013-0' -> 'YYYY-MM-DD'。"""
    s = str(s).strip()
    digits = "".join(ch for ch in s[:11] if ch.isdigit())
    if len(digits) >= 8:
        return f"{digits[0:4]}-{digits[4:6]}-{digits[6:8]}"
    return s[:10]


def load_truth() -> tuple[pd.DataFrame, pd.DataFrame]:
    gf = sorted(TRUTH.glob("groups_*.csv"))
    ff = sorted(TRUTH.glob("frames_*.csv"))
    if not ff:
        sys.exit(f"找不到 {TRUTH}/frames_*.csv，请先跑 build_d2_truth.py")
    g = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in gf], ignore_index=True)
    f = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in ff], ignore_index=True)
    return g, f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-only", action="store_true",
                    help="只统计 target 帧有真值的窗（用于图像重建任务）")
    args = ap.parse_args()
    g, f = load_truth()
    print(f"逐帧真值: {len(f)} 帧 / {len(g)} 群")
    print("  日期范围:", f["date"].min(), "..", f["date"].max())

    by_date = {d: sub for d, sub in f.groupby("date")}
    g_by_date = {d: sub for d, sub in g.groupby("date")}

    rows, tracks = [], []
    with open(IDX, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            s = json.loads(line)
            dates = [norm_date(t) for t in s["flux_T_REC"]]
            ng, area, miss = [], [], 0
            per_frame = []
            tgt = norm_date(s["target_T_REC"])
            for t in dates:
                sub = by_date.get(t)
                if sub is None:
                    miss += 1
                    per_frame.append(dict(date=t, n_groups=None, groups=[]))
                    continue
                n = int(sub["n_groups"].iloc[0])
                a = float(sub["area_spot_msh_total"].iloc[0])
                ng.append(n)
                area.append(a)
                gg = g_by_date.get(t)
                srcs = []
                if gg is not None and len(gg):
                    for _, r in gg.iterrows():
                        srcs.append(dict(lon=float(r["lon_cmd"]), lat=float(r["lat"]),
                                         area=float(r["area_spot_msh"]),
                                         mu=float(r["mu"]), nc=int(r["n_components"])))
                per_frame.append(dict(date=t, n_groups=n, groups=srcs))

            pos = [x for x in ng if x > 0]
            # n_at_target：**重建目标帧**（target_T_REC，d2 的窗末帧）的群数。
            n_tgt = next((f["n_groups"] for f in per_frame if f["date"] == tgt), None)
            if n_tgt is None and pos:
                n_tgt = int(ng[int(np.argmax(area))])
            # n_at_area_max：**活动最强帧**（总面积最大）的群数 ——
            # 与 d1 报告的 `n_at_peak` 严格同义（d1 用 a_total 最大帧近似）。
            # 保留它才能与既有 d1 结果横向比较：d2 的 target_T_REC 是窗末帧，
            # 极小期常常正好落在无黑子的日子，与 d1 的"最强帧"不是同一类量。
            n_area = int(ng[int(np.argmax(area))]) if area else np.nan
            rows.append(dict(
                sample_id=s["sample_id"], segment_id=s["segment_id"], split=s["split"],
                target_date=tgt,
                win_start=dates[0], win_end=dates[-1],
                n_frames=len(dates), n_missing=miss, n_valid=len(ng),
                n_at_target=int(n_tgt) if n_tgt is not None else np.nan,
                n_at_area_max=n_area,
                n_peak=int(max(ng)) if ng else np.nan,
                n_groups_max=int(max(ng)) if ng else np.nan,
                n_groups_med=float(np.median(pos)) if pos else 0.0,
                n_groups_mean=float(np.mean(ng)) if ng else np.nan,
                has_spot=bool(ng and max(ng) > 0),
                target_has_spot=bool(n_tgt) if n_tgt else False,
                n_frames_with_spot=int(sum(1 for x in ng if x > 0)),
                area_max_msh=float(max(area)) if area else np.nan,
                area_mean_msh=float(np.mean(area)) if area else np.nan,
            ))
            tracks.append(dict(sample_id=s["sample_id"], segment_id=s["segment_id"],
                               split=s["split"], frames=per_frame))

    df = pd.DataFrame(rows)
    if args.target_only:
        n0 = len(df)
        df = df[df["n_at_target"].notna()].reset_index(drop=True)
        print(f"target-only: {n0} → {len(df)} 窗（剔除 target 帧无真值者）")
    out = TRUTH / "d2_windows.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    with open(TRUTH / "d2_windows_groups.jsonl", "w", encoding="utf-8") as fh:
        for t in tracks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(f"\n已写 {out.name}: {len(df)} 窗")
    print("  缺帧统计: " + str(dict(df["n_missing"].value_counts().sort_index().head(8))))
    print("  has_spot: " + str(dict(df["has_spot"].value_counts())))
    print("  target_has_spot: " + str(dict(df["target_has_spot"].value_counts())))
    print("\n按 segment（n_at_target = 重建目标帧/窗末帧；n_at_area_max = 活动最强帧，与 d1 的 n_at_peak 同义）:")
    for seg, sub in df.groupby("segment_id"):
        v = sub["n_at_target"].dropna()
        w = sub["n_at_area_max"].dropna()
        print(f"  {seg}: {len(sub):4d} 窗  {sub['win_start'].min()}..{sub['win_end'].max()}")
        print(f"      target 帧 : 众数={v.mode().iloc[0] if len(v.mode()) else '-'}"
              f"  均值={v.mean():.2f}  含黑子率={sub['target_has_spot'].mean():.1%}")
        print(f"      最强帧    : 众数={w.mode().iloc[0] if len(w.mode()) else '-'}"
              f"  均值={w.mean():.2f}")
    print("\nn_at_target 分布:", dict(df["n_at_target"].value_counts().sort_index()))
    print("n_at_area_max 分布:", dict(df["n_at_area_max"].value_counts().sort_index()))
    print("n_peak(窗内最大) 分布:", dict(df["n_peak"].value_counts().sort_index()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
