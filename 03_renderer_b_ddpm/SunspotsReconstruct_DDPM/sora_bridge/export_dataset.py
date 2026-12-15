# -*- coding: utf-8 -*-
"""
export_dataset.py —— 本项目帧级光变曲线 → sunspot_Sora 的 L16-S8 窗口数据集
=========================================================================
数据源：`solar_dataset/processed/08_lightcurve/lightcurve.csv`（帧级，逐日 24h）
        1410 帧，2017.01.02 .. 2020.12.31

输出（与 sunspot_Sora 的 dataset 布局一致）::

    <out>/{training,validation}/brightness/L16-S8/<ts0>.npz
        data          (16,) float32   全局 z-score 后的亮度
        timestamps    (16,) str       "YYYYMMDD_HHMMSS"
        window_idx    int
        window_size   int   = 16
        stride        int   = 8
    <out>/stats.json                  z-score 的 mean/std 与参数（可复现）

两个必须注意的对端约定（见 sora_bridge/format.py）
-------------------------------------------------
1. **符号**：`data` 是「亮度」，亮为正；本项目的 `dF_rel` 是「亏损」，亏损为正。
   故 brightness = −dF_rel（再 z-score）。
2. **z-score 是整条序列的全局 mean/std**，不是逐窗，也不是逐段。

用法
----
    python -m sora_bridge.export_dataset                       # 默认输出到 ./sora_export
    python -m sora_bridge.export_dataset --out D:\sora_ds
    python -m sora_bridge.export_dataset --split-mode sora     # 用对端的 2023-01-01 切
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from sora_bridge import format as F   # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LC_CSV = os.path.join(_ROOT, "solar_dataset", "processed", "08_lightcurve",
                      "lightcurve.csv")


def _parse_trec(s):
    """
    解析时间戳，同时支持两种格式：

      · '2017.01.02_00:00:00.000_TAI'  —— lightcurve.csv 的 T_REC
      · '20170102_000000'              —— sunspot_Sora 的 ts 格式

    TAI 与 UTC 差 ~37 s，本用途（判断 >1.5 天断裂）不需要该精度。
    """
    s = str(s).strip()
    if "_" in s and "." in s.split("_")[0]:
        d, t = s.split("_")[:2]
        y, mo, dd = d.split(".")
        parts = t.split(":")
        hh, mm = int(parts[0]), int(parts[1])
        ss = int(float(parts[2])) if len(parts) > 2 else 0
        return datetime(int(y), int(mo), int(dd), hh, mm, ss)
    if "_" in s:                        # 20170102_000000
        d, t = s.split("_")[:2]
        return datetime.strptime(d + t, "%Y%m%d%H%M%S")
    return datetime.strptime(s, "%Y%m%d")


def load_frames(path=LC_CSV):
    """→ [(ts_str, trec, dF_rel, row_dict)] 按时间升序。"""
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            trec = r["T_REC"]
            try:
                dF = float(r["dF_rel"])
            except (TypeError, ValueError):
                continue
            if not np.isfinite(dF):
                continue
            out.append((F.ts_from_trec(trec), trec, dF, r))
    out.sort(key=lambda z: z[0])
    return out


def split_segments(frame_ts, gap_days=F.SORA_GAP_BREAK_DAYS):
    """按时间间隔切连续段（>gap_days 断开），与对端 GAP_BREAK_DAYS 一致。"""
    segs, cur = [], []
    for ts in frame_ts:
        if cur:
            gap = _parse_trec(ts) - _parse_trec(cur[-1])
            if gap > timedelta(days=gap_days):
                segs.append(cur)
                cur = []
        cur.append(ts)
    if cur:
        segs.append(cur)
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=LC_CSV)
    ap.add_argument("--out", default=os.path.join(_ROOT, "sora_export"))
    ap.add_argument("--window", type=int, default=F.SORA_WINDOW)
    ap.add_argument("--stride", type=int, default=F.SORA_STRIDE)
    ap.add_argument("--split-mode", default="cut", choices=["cut", "sora"],
                    help="cut = 用本项目 splits.CUT_DATE 切；sora = 用对端 2023-01-01")
    ap.add_argument("--cut", default=None,
                    help="覆盖切分日期（YYYYMMDD_HHMMSS）")
    a = ap.parse_args()

    frames = load_frames(a.csv)
    if not frames:
        raise SystemExit(f"没有读到有效帧：{a.csv}")
    ts_all = [f[0] for f in frames]
    dF_all = np.array([f[2] for f in frames], float)

    # ---- 亮度序列 + 全局 z-score ----
    bright = -dF_all                               # 符号翻转：亮为正
    mean, std = float(bright.mean()), float(bright.std(ddof=0))
    if std <= 0:
        raise SystemExit("亮度序列 std=0，无法 z-score")
    z = (bright - mean) / std

    print(f"数据源 {os.path.basename(a.csv)}：{len(frames)} 帧  "
          f"{ts_all[0]} .. {ts_all[-1]}")
    print(f"全局 z-score：mean={mean:.6e}  std={std:.6e}")

    # ---- 切分日期 ----
    if a.cut:
        cut = a.cut
    elif a.split_mode == "sora":
        cut = F.SORA_SPLIT_DATE
    else:
        import importlib
        sp = importlib.import_module("solar_dataset.pinn_lc.splits") \
            if False else None
        # 直接读 splits.py 的 CUT_DATE，避免依赖包路径
        cut_path = os.path.join(_ROOT, "solar_dataset", "pinn_lc", "splits.py")
        cut = "20200101_000000"
        if os.path.exists(cut_path):
            for line in open(cut_path, encoding="utf-8"):
                s = line.strip()
                if s.startswith("CUT_DATE"):
                    val = s.split("=", 1)[1].strip().strip('"\'')
                    cut = val.replace("-", "") + "_000000"
                    break
    print(f"切分：train < {cut} <= validation")

    # ---- 分段 + 滑窗 ----
    zmap = dict(zip(ts_all, z))
    segs = split_segments(ts_all)
    print(f"连续段数（gap>{F.SORA_GAP_BREAK_DAYS}d 断开）：{len(segs)}  "
          f"段长 {[len(s) for s in segs]}")

    n_tr = n_va = 0
    per_split = {"training": [], "validation": []}
    for seg in segs:
        n_win = max(0, (len(seg) - a.window) // a.stride + 1)
        for i in range(n_win):
            s0 = i * a.stride
            win = seg[s0:s0 + a.window]
            if len(win) < a.window:
                continue
            ts0 = win[0]
            split = "training" if ts0 < cut else "validation"
            per_split[split].append((ts0, win, i))
            if split == "training":
                n_tr += 1
            else:
                n_va += 1

    print(f"窗口：training={n_tr}  validation={n_va}  "
          f"(L={a.window} S={a.stride})")

    # ---- 写出 ----
    written = 0
    for split, items in per_split.items():
        if not items:
            continue
        d = os.path.join(a.out, split, "brightness", f"L{a.window}-S{a.stride}")
        os.makedirs(d, exist_ok=True)
        for ts0, win, idx in items:
            data = np.array([zmap[t] for t in win], dtype=np.float32)
            np.savez(os.path.join(d, f"{ts0}.npz"),
                     data=data,
                     timestamps=np.array(win),
                     window_idx=int(idx),
                     window_size=int(a.window),
                     stride=int(a.stride))
            written += 1
    print(f"已写 {written} 个 npz → {a.out}")

    os.makedirs(a.out, exist_ok=True)
    stats = dict(
        source=os.path.relpath(a.csv, _ROOT),
        n_frames=len(frames),
        date_range=[ts_all[0], ts_all[-1]],
        brightness_sign="brightness = -dF_rel  (dF_rel 为亏损，取负变亮度)",
        z_score="global: (brightness - mean)/std, ddof=0",
        mean=mean, std=std,
        window=int(a.window), stride=int(a.stride),
        gap_break_days=F.SORA_GAP_BREAK_DAYS,
        split_cut=cut, split_mode=a.split_mode,
        n_windows=dict(training=n_tr, validation=n_va),
        npz_keys=["data", "timestamps", "window_idx", "window_size", "stride"],
        note=("与 sunspot_Sora 的 Fine_tune/datasets/construct_dataset.py 一致："
              "每窗一个 npz，key 'data' 为全局 z-score 后的亮度序列"))
    with open(os.path.join(a.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"统计 → {os.path.join(a.out, 'stats.json')}")

    # ---- 自检 ----
    chk = per_split["training"] or per_split["validation"]
    if chk:
        ts0, win, idx = chk[0]
        p = os.path.join(a.out,
                         "training" if per_split["training"] else "validation",
                         "brightness", f"L{a.window}-S{a.stride}",
                         f"{ts0}.npz")
        z0 = np.load(p)
        print("\n自检 %s" % os.path.basename(p))
        print("  keys:", sorted(z0.files))
        print("  data:", z0["data"].shape, z0["data"].dtype,
              "min %.2f max %.2f" % (z0["data"].min(), z0["data"].max()))
        print("  timestamps[0..2]:", list(z0["timestamps"][:3]))


if __name__ == "__main__":
    main()
