"""
数据集构建步骤 6：训练数据对构建
==============================================
将步骤 4 的光变曲线与步骤 5 的预处理图像按时间对齐，
构建 (光变曲线窗口, 图像) 数据对索引文件。
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# =====================================================================
# 路径配置
# =====================================================================
PROJECT_ROOT = r"f:\project_2026\solar_lightcurve_dataset_2"
NPZ_PATH = os.path.join(PROJECT_ROOT, "04_processed_data", "flux_sequences.npz")
META_PATH = os.path.join(PROJECT_ROOT, "05_preprocessed_image", "metadata.csv")
IMAGE_ROOT = os.path.join(PROJECT_ROOT, "05_preprocessed_image")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "06_dataset_index")

WINDOW_SIZE = 32  # 滑动窗口长度 N（帧间24h → 32天物理跨度）

# segment_id (int) → segment_name (str)
SEG_MAP = {1: "01_data", 2: "02_data", 3: "03_data", 4: "04_data", 5: "05_data"}
# segment_name → segment_id
SEG_REV = {v: k for k, v in SEG_MAP.items()}


def sanitize_trec(trec_str):
    """
    将 T_REC 转为简洁格式用于 sample_id 和 target_T_REC。
    输入: "2013.06.01_00:00:00.000_TAI"
    输出: "20130601_000000"
    """
    s = trec_str.replace("_TAI", "").replace(".", "-").replace("_", "-")
    parts = s.split("-")
    date_part = parts[0]  # 2013
    month = parts[1]
    day = parts[2]
    time_part = s.split("_")[-1] if "_" in trec_str else "000000"
    time_part = time_part.split(".")[0]  # 去掉毫秒
    return f"{parts[0]}{month}{day}_{time_part.replace(':', '')[:6]}"


def build_index():
    """主流程"""
    print("=" * 80)
    print("步骤 6：训练数据对构建")
    print(f"窗口长度 N = {WINDOW_SIZE}")
    print("=" * 80)
    print()

    # ---- 加载数据 ----
    npz = np.load(NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(META_PATH)
    print(f"loaded flux_sequences.npz: {len(npz)} keys")
    print(f"loaded metadata.csv: {len(meta)} rows")
    print()

    # ---- 创建输出目录 ----
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    records = []
    sample_id_counter = {}
    stats = {
        "window_size": WINDOW_SIZE,
        "segments": {},
        "train_total": 0,
        "val_total": 0,
    }

    all_train_f_norm = []  # 用于统计全局均值和标准差

    # ---- 按 segment 处理 ----
    for seg_name in ["01_data", "02_data", "03_data", "04_data", "05_data"]:
        sid = SEG_REV[seg_name]
        prefix = seg_name  # 例如 "01_data"

        # 从 npz 读取
        f_norm = npz[f"{prefix}_F_norm"]
        t_rec_npz = npz[f"{prefix}_T_REC"]

        # 从 metadata 读取该段
        sub_meta = meta[meta["segment_id"] == sid].reset_index(drop=True)
        n_meta = len(sub_meta)
        n_npz = len(f_norm)

        print(f"【{seg_name}】npz n={n_npz}, metadata n={n_meta}")

        # ---- 6.1 时间对齐校验 ----
        if n_meta != n_npz:
            print(f"  ✗ 数量不匹配: npz={n_npz}, metadata={n_meta}，终止")
            return

        for i in range(n_npz):
            t_npz = str(t_rec_npz[i]).strip()
            t_meta = str(sub_meta.iloc[i]["T_REC"]).strip()
            if t_npz != t_meta:
                print(f"  ✗ T_REC 不匹配 (idx={i}): npz={t_npz}, meta={t_meta}")
                print(f"  终止构建")
                return

        print(f"  ✓ 时间对齐校验通过 ({n_npz} 帧)")

        # ---- 滑动窗口（6.2 & 6.3） ----
        split = sub_meta.iloc[0]["split"]
        n_samples = n_npz - WINDOW_SIZE + 1
        skipped = max(0, WINDOW_SIZE - 1)

        sample_count = 0
        for i in range(WINDOW_SIZE - 1, n_npz):
            # 样本索引（从 0 开始计数）
            si = sample_count

            # 构建 sample_id: {segment_id}_{四位数帧序号}
            sample_id = f"{seg_name}_{si:04d}"

            # 光变曲线窗口
            flux_win = f_norm[i - WINDOW_SIZE + 1 : i + 1].tolist()
            flux_trec = [str(t_rec_npz[j]) for j in range(i - WINDOW_SIZE + 1, i + 1)]

            # 目标图像信息
            target_trec = str(t_rec_npz[i])
            target_trec_short = sanitize_trec(target_trec)
            row = sub_meta.iloc[i]
            img_path = os.path.join(IMAGE_ROOT, row["processed_path"])
            msk_path = os.path.join(IMAGE_ROOT, row["mask_path"])

            records.append({
                "sample_id": sample_id,
                "segment_id": seg_name,
                "split": split,
                "target_T_REC": target_trec_short,
                "image_path": row["processed_path"],
                "mask_path": row["mask_path"],
                "flux_window": flux_win,
                "flux_T_REC": flux_trec,
                "window_size": WINDOW_SIZE,
            })

            if split == "train":
                all_train_f_norm.extend(flux_win)

            sample_count += 1

        stats["segments"][seg_name] = {
            "split": split,
            "n_total_frames": n_npz,
            "n_samples": n_samples,
            "n_skipped": skipped,
        }
        if split == "train":
            stats["train_total"] += n_samples
        else:
            stats["val_total"] += n_samples

        print(f"  split={split}, 样本数={n_samples}, 跳过={skipped}")

    print()

    # ---- 统计 F_norm 全局均值和标准差（仅 train 段） ----
    if len(all_train_f_norm) > 0:
        all_train_arr = np.array(all_train_f_norm, dtype=np.float64)
        stats["F_norm_global_mean"] = float(np.mean(all_train_arr))
        stats["F_norm_global_std"] = float(np.std(all_train_arr, ddof=0))
    else:
        stats["F_norm_global_mean"] = 0.0
        stats["F_norm_global_std"] = 1.0

    # ---- 6.4 写出索引文件 ----
    jsonl_path = os.path.join(OUTPUT_DIR, "dataset_index.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"✓ dataset_index.jsonl -> {jsonl_path}")
    print(f"  总样本数: {len(records)}")

    # ---- 写出统计文件 ----
    stats_path = os.path.join(OUTPUT_DIR, "dataset_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"✓ dataset_stats.json -> {stats_path}")

    # ======================= 验证 =======================
    print()
    print("=" * 80)
    print("验证检查")
    print("=" * 80)
    all_ok = True
    import random

    # --- 验证 1: 总行数 = sum(帧数 - N + 1) ---
    print(f"\n[验证 1] 总行数一致性")
    expected = sum(max(0, len(npz[f"{s}_F_norm"]) - WINDOW_SIZE + 1)
                   for s in ["01_data","02_data","03_data","04_data","05_data"])
    actual = len(records)
    print(f"  期望: {expected}, 实际: {actual}")
    print(f"  {'✓' if expected==actual else '✗'}")
    all_ok &= expected == actual

    # --- 验证 2: 随机 5 条确认文件存在 ---
    print(f"\n[验证 2] 随机 5 条文件存在性")
    samples = random.sample(records, min(5, len(records)))
    for rec in samples:
        img_exist = os.path.exists(os.path.join(IMAGE_ROOT, rec["image_path"]))
        msk_exist = os.path.exists(os.path.join(IMAGE_ROOT, rec["mask_path"]))
        print(f"  {'✓' if img_exist and msk_exist else '✗'} "
              f"image={'✓' if img_exist else '✗'} mask={'✓' if msk_exist else '✗'}"
              f"  {rec['sample_id']}")
        all_ok &= img_exist and msk_exist

    # --- 验证 3: flux_window 长度和最后一个时间戳 ---
    print(f"\n[验证 3] flux_window 长度与 target_T_REC 一致性")
    for rec in samples:
        ok_len = len(rec["flux_window"]) == WINDOW_SIZE
        last_trec = sanitize_trec(str(rec["flux_T_REC"][-1]))
        ok_trec = last_trec == rec["target_T_REC"]
        print(f"  {'✓' if ok_len and ok_trec else '✗'} "
              f"len={len(rec['flux_window'])}, "
              f"last_T_REC_match={'✓' if ok_trec else '✗'}"
              f"  {rec['sample_id']}")
        all_ok &= ok_len and ok_trec

    # --- 验证 4: stats 样本总数与 jsonl 行数一致 ---
    print(f"\n[验证 4] stats 样本总数")
    stats_total = stats["train_total"] + stats["val_total"]
    print(f"  stats: train={stats['train_total']} + val={stats['val_total']} = {stats_total}")
    print(f"  jsonl: {len(records)}")
    print(f"  {'✓' if stats_total==len(records) else '✗'}")
    all_ok &= stats_total == len(records)

    # --- 验证 5: sample_id 唯一性 ---
    print(f"\n[验证 5] sample_id 唯一性")
    ids = [r["sample_id"] for r in records]
    n_dup = len(ids) - len(set(ids))
    print(f"  {'✓' if n_dup==0 else f'✗ 发现 {n_dup} 个重复'}")
    all_ok &= n_dup == 0

    print()
    print("=" * 80)
    print(f"{'所有验证通过 ✓' if all_ok else '部分验证未通过 ✗'}")
    print("=" * 80)


if __name__ == "__main__":
    build_index()
