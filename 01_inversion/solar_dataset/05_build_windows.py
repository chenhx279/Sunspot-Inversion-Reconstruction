# -*- coding: utf-8 -*-
"""
步骤⑤：窗口化 & 划分（56 帧滑窗，train/validate 两段）
====================================================
对齐 ③ ΔI 序列、④ 主导群真值、③ TSI 序列的时间戳，
按 WINDOW_SIZE=56 帧、stride=1 滑窗，产出样本索引。
窗口内允许 ≤ MAX_WINDOW_GAP 个缺口（否则跳过）。
输出 dataset_index.jsonl + 统计 dataset_stats.json。
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime
from tqdm import tqdm

import config_dataset as C

# 避免 GBK 控制台编码错误
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_trec(t):
    """'2013.01.01_00:00:00.000_TAI' -> datetime。
    仅取日期 + 时分秒，忽略毫秒与 TAI 后缀。"""
    s = str(t).strip().replace("_TAI", "")
    # 形如 "2013.01.01_00:00:00.000"；拆成 日期 与 时间
    date_part, time_part = s.split("_", 1)
    # 日期 "2013.01.01" -> "-" 分隔；时间去掉毫秒 "00:00:00.000" -> "00:00:00"
    date_part = date_part.replace(".", "-")
    time_part = time_part.split(".")[0]
    return datetime.strptime(f"{date_part}_{time_part}", "%Y-%m-%d_%H:%M:%S")


def load_time_series():
    """返回 {split: {frame_time: metadata_row}}，按帧对齐。"""
    master = pd.read_csv(os.path.join(C.P6, "master_records.csv"))
    dI_meta = pd.read_csv(os.path.join(C.P5, "dI_metadata.csv"))
    tsi = np.load(os.path.join(C.P7, "tsi_sequences.npz"), allow_pickle=True)

    # 用 valid 的 filepath/split 作为主键，保证时间连续
    valid = pd.read_csv(os.path.join(C.P2, "valid_files.csv"))
    valid["t_dt"] = valid["T_REC"].apply(parse_trec)
    valid = valid.sort_values("t_dt").reset_index(drop=True)

    # 合并 master 真值（按 T_REC）
    master_map = master.set_index("T_REC").to_dict("index")
    dI_map = dI_meta.set_index("T_REC").to_dict("index")

    # 每帧汇总
    frames = []
    for _, row in valid.iterrows():
        t = row["t_dt"]
        trec = row["T_REC"]
        m = master_map.get(trec, {})
        stem = os.path.splitext(row["filename"])[0]
        frames.append({
            "t_dt": t,
            "T_REC": trec,
            "split": row["split"],
            "stem": stem,
            "I0": dI_map.get(trec, {}).get("I0", np.nan),
            "dI_min": dI_map.get(trec, {}).get("dI_min", np.nan),
            "dI_max": dI_map.get(trec, {}).get("dI_max", np.nan),
            "has_spot": m.get("has_spot", False),
            "lon": m.get("lon", np.nan),
            "lat": m.get("lat", np.nan),
            "area_umbra_frac": m.get("area_umbra_frac", 0.0),
            "area_penumbra_frac": m.get("area_penumbra_frac", 0.0),
            "area_spot_frac": m.get("area_spot_frac", 0.0),
            "tilt_deg": m.get("tilt_deg", np.nan),
            "n_groups": m.get("n_groups", 0),
        })
    return pd.DataFrame(frames)


def sample_id_for(trec, split):
    """生成 sample_id：{split}_{yyyymmdd}。"""
    s = str(trec).replace("_TAI", "").replace(".", "").split("_")[0]
    return f"{split}_{s}"


def main():
    print("=" * 80)
    print(f"步骤⑦：窗口化 & 划分  (窗口={C.WINDOW_SIZE}, stride={C.WINDOW_STRIDE})")
    print("=" * 80)
    os.makedirs(os.path.join(C.OUTPUT_ROOT), exist_ok=True)

    frames = load_time_series()
    print(f"总帧数: {len(frames)}")

    # 分 split 构建（train/validate 独立分组，互不跨越）
    all_records = []
    stats = {"window_size": C.WINDOW_SIZE, "stride": C.WINDOW_STRIDE, "splits": {}}

    for split in (C.SPLIT_TRAIN, C.SPLIT_VALID):
        sub = frames[frames["split"] == split].reset_index(drop=True)
        n = len(sub)
        n_win = 0
        print(f"【{split}】n={n}")
        for i in range(n - C.WINDOW_SIZE + 1):
            win = sub.iloc[i:i + C.WINDOW_SIZE]
            # 检查缺失帧：相邻时间差 >24h+容差 记为缺口
            dts = win["t_dt"].diff().dropna().dt.total_seconds() / 86400.0
            n_gap = int((dts > 1.5).sum())
            if n_gap > C.MAX_WINDOW_GAP:
                continue
            rec_times = win["T_REC"].tolist()
            sid = sample_id_for(win.iloc[-1]["T_REC"], split)
            all_records.append({
                "sample_id": sid,
                "split": split,
                "start_T_REC": win.iloc[0]["T_REC"],
                "end_T_REC": win.iloc[-1]["T_REC"],
                "window_size": C.WINDOW_SIZE,
                "n_gap_in_window": n_gap,
                "flux_T_REC": rec_times,
                "dI_paths": [f"{split}/{s}_dI.npy" for s in win["stem"].tolist()],
                "q_lon": win["lon"].tolist(),
                "q_lat": win["lat"].tolist(),
                "q_area_umbra": win["area_umbra_frac"].tolist(),
                "q_area_penumbra": win["area_penumbra_frac"].tolist(),
                "q_area_spot": win["area_spot_frac"].tolist(),
                "q_tilt_deg": win["tilt_deg"].tolist(),
                "q_has_spot": win["has_spot"].tolist(),
            })
            n_win += 1
        stats["splits"][split] = {"n_frames": n, "n_windows": n_win}

    # 写索引
    idx_path = os.path.join(C.OUTPUT_ROOT, "dataset_index.jsonl")
    with open(idx_path, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["total_windows"] = len(all_records)
    with open(os.path.join(C.OUTPUT_ROOT, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\n✓ dataset_index.jsonl -> {idx_path}  共 {len(all_records)} 窗口")
    print(f"  train 窗口: {stats['splits'][C.SPLIT_TRAIN]['n_windows']}, "
          f"validate 窗口: {stats['splits'][C.SPLIT_VALID]['n_windows']}")


if __name__ == "__main__":
    main()
