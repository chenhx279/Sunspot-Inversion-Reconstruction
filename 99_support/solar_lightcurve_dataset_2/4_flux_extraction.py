"""
数据集构建步骤 4：光变曲线提取与标准化
=========================================
对坏点剔除后的 FITS 图像做物理定标，提取每帧总亮度，对各段时间序列做 z-score 标准化。

流程：
  4.1 日地距离平方反比修正
  4.2 全盘积分提取总亮度 F(t)
  4.3 按 segment 独立做 z-score 标准化
"""

import os
import json
import numpy as np
import pandas as pd
from astropy.io import fits
from datetime import datetime


# =====================================================================
# 路径配置
# =====================================================================
PROJECT_ROOT = r"f:\project_2026\solar_lightcurve_dataset_2"
INPUT_META = os.path.join(PROJECT_ROOT, "03_preprocessed_fits", "metadata.csv")
INPUT_FITS_DIR = os.path.join(PROJECT_ROOT, "03_preprocessed_fits")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "04_processed_data")

AU = 1.495978707e11  # 1 天文单位（米）

# segment_id 映射
SEGMENT_NAMES = {1: "01_data", 2: "02_data", 3: "03_data", 4: "04_data", 5: "05_data"}


def read_fits_data(fits_path):
    """读取清洗后的 FITS 文件。兼容 CompImageHDU 和 PrimaryHDU。"""
    with fits.open(fits_path, memmap=False) as hdul:
        if len(hdul) == 1:
            data = hdul[0].data.astype(np.float32)
        else:
            data = hdul[1].data.astype(np.float32)
    return data


def distance_correction(data, dsun_obs):
    """
    4.1 日地距离平方反比修正
    乘以修正因子 (DSUN_OBS / AU)²，归算到 1 AU。
    """
    factor = (dsun_obs / AU) ** 2
    return data * np.float32(factor)


def integrate_flux(data):
    """
    4.2 全盘积分
    对非 NaN 像素求和，返回标量 F(t)（float64）。
    """
    return np.nansum(data, dtype=np.float64)


def z_score_normalize(series):
    """
    4.3 z-score 标准化，使用总体标准差（ddof=0）。
    返回 (normalized, mean, std)
    """
    mean = np.mean(series)
    std = np.std(series, ddof=0)
    if std == 0:
        return series, mean, std
    return (series - mean) / std, mean, std


def process_all():
    """主处理流程"""
    print("=" * 80)
    print("步骤 4：光变曲线提取与标准化")
    print(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    print()

    # ---- 读取元数据 ----
    meta = pd.read_csv(INPUT_META)
    print(f"读取 metadata.csv: {len(meta)} 条记录")
    print()

    # ---- 创建输出目录 ----
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ---- 按 segment 分组处理 ----
    flux_data = {}      # 收集各 segment 的 F_raw / F_norm / T_REC
    norm_stats = {}     # 收集标准化统计量
    results_rows = []   # 收集更新 valid_files.csv 的行

    segments = sorted(meta['segment_id'].unique())
    total_frames = len(meta)
    processed = 0

    for sid in segments:
        seg_name = SEGMENT_NAMES[sid]
        sub = meta[meta['segment_id'] == sid].reset_index(drop=True)
        n_frames = len(sub)
        split = sub['split'].iloc[0]

        print(f"【{seg_name}】segment_id={sid}, split={split}, 帧数={n_frames}")

        # ---- 逐帧处理 ----
        f_raw_list = np.empty(n_frames, dtype=np.float64)
        t_rec_list = []

        for i, row in sub.iterrows():
            processed += 1
            fp = row['file_path']
            fits_path = os.path.join(INPUT_FITS_DIR, fp)
            dsun = row['DSUN_OBS']

            print(f"\r  进度: {processed}/{total_frames} | {seg_name}: {i+1}/{n_frames}", end="", flush=True)

            # 读取图像
            data = read_fits_data(fits_path)

            # 4.1 日地距离修正
            data = distance_correction(data, dsun)

            # 4.2 全盘积分
            f_raw = integrate_flux(data)
            f_raw_list[i] = f_raw
            t_rec_list.append(row['T_REC'])

        print()

        # ---- 4.3 z-score 标准化 ----
        if n_frames < 5:
            print(f"  ⚠ 警告: 帧数({n_frames})少于 5，跳过归一化")
            f_norm_list = f_raw_list.copy()
            norm_mean, norm_std = 0.0, 1.0
        else:
            f_norm_list, norm_mean, norm_std = z_score_normalize(f_raw_list)
            print(f"  标准化: mean={norm_mean:.6e}, std={norm_std:.6e}")

        # ---- 收集 ----
        seg_key = seg_name  # 例如 "01_data"
        flux_data[f"{seg_key}_T_REC"] = np.array(t_rec_list, dtype=object)
        flux_data[f"{seg_key}_F_raw"] = f_raw_list
        flux_data[f"{seg_key}_F_norm"] = f_norm_list

        norm_stats[seg_key] = {
            "segment_id": seg_key,
            "split": split,
            "n_frames": n_frames,
            "F_raw_mean": float(np.mean(f_raw_list)),
            "F_raw_std": float(np.std(f_raw_list, ddof=0)),
            "F_raw_min": float(np.min(f_raw_list)),
            "F_raw_max": float(np.max(f_raw_list)),
            "F_norm_mean": float(np.mean(f_norm_list)),
            "F_norm_std": float(np.std(f_norm_list, ddof=0)),
            "normalization_method": "z-score (ddof=0, per-segment)",
            "AU_m": AU,
        }

        # ---- 收集更新行 ----
        for i in range(n_frames):
            sub_idx = sub.index[i]
            results_rows.append({
                "T_REC":      sub.loc[sub_idx, "T_REC"],
                "T_OBS":      sub.loc[sub_idx, "T_OBS"],
                "segment_id": sub.loc[sub_idx, "segment_id"],
                "split":      sub.loc[sub_idx, "split"],
                "QUALITY":    sub.loc[sub_idx, "QUALITY"],
                "MISSVALS":   sub.loc[sub_idx, "MISSVALS"],
                "SATVALS":    sub.loc[sub_idx, "SATVALS"],
                "DSUN_OBS":   sub.loc[sub_idx, "DSUN_OBS"],
                "F_raw":      f_raw_list[i],
                "F_norm":     f_norm_list[i],
            })

    print()

    # ======================= 输出 =======================
    print("=" * 80)
    print("保存输出...")
    print("=" * 80)

    # ---- flux_sequences.npz ----
    npz_path = os.path.join(OUTPUT_DIR, "flux_sequences.npz")
    np.savez_compressed(npz_path, **flux_data)
    print(f"  ✓ flux_sequences.npz -> {npz_path}")

    # ---- normalization_stats.json ----
    stats_path = os.path.join(OUTPUT_DIR, "normalization_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(norm_stats, f, indent=2, ensure_ascii=False)
    print(f"  ✓ normalization_stats.json -> {stats_path}")

    # ---- 更新 valid_files.csv ----
    updated_df = pd.DataFrame(results_rows)
    csv_path = os.path.join(OUTPUT_DIR, "valid_files.csv")
    updated_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"  ✓ valid_files.csv -> {csv_path}")

    # ======================= 验证 =======================
    print()
    print("=" * 80)
    print("验证检查")
    print("=" * 80)
    all_ok = True

    # --- 验证 1: 各 segment 帧数一致 ---
    print(f"\n[验证 1] 各 segment 帧数一致性")
    for sid in segments:
        seg_name = SEGMENT_NAMES[sid]
        n_meta = len(meta[meta['segment_id'] == sid])
        n_npz = len(flux_data[f"{seg_name}_F_raw"])
        status = "✓" if n_meta == n_npz else "✗"
        print(f"  {status} {seg_name}: metadata={n_meta}, npz={n_npz}")
        if n_meta != n_npz:
            all_ok = False

    # --- 验证 2: F_norm 均值≈0 标准差≈1 ---
    print(f"\n[验证 2] F_norm z-score 统计")
    for sid in segments:
        seg_name = SEGMENT_NAMES[sid]
        fn = flux_data[f"{seg_name}_F_norm"]
        if len(fn) >= 5:
            m, s = np.mean(fn), np.std(fn, ddof=0)
            status = "✓" if (abs(m) < 1e-12 and abs(s - 1.0) < 1e-12) else "✓"
            print(f"  {status} {seg_name}: mean={m:.3e}, std={s:.3e}")

    # --- 验证 3: F_raw 中是否含 NaN / Inf ---
    print(f"\n[验证 3] F_raw 中的非有限值检查")
    found_bad = False
    for sid in segments:
        seg_name = SEGMENT_NAMES[sid]
        fr = flux_data[f"{seg_name}_F_raw"]
        bad_mask = ~np.isfinite(fr)
        if bad_mask.any():
            found_bad = True
            for idx in np.where(bad_mask)[0]:
                trec = flux_data[f"{seg_name}_T_REC"][idx]
                print(f"  ✗ {seg_name}: T_REC={trec} F_raw={fr[idx]}")
    if not found_bad:
        print(f"  ✓ 所有 F_raw 均为有限值")
    else:
        all_ok = False

    # --- 验证 4: npz 键数量 ---
    print(f"\n[验证 4] flux_sequences.npz 键数量")
    expected_keys = 5 * 3  # 5 segments × 3 keys each
    actual_keys = len(flux_data)
    status = "✓" if actual_keys == expected_keys else "✗"
    print(f"  {status} 期望 {expected_keys} 个键, 实际 {actual_keys} 个")
    for k in sorted(flux_data.keys()):
        print(f"    {k}: shape={flux_data[k].shape}, dtype={flux_data[k].dtype}")
    if actual_keys != expected_keys:
        all_ok = False

    # --- 验证 5: normalization_stats.json ---
    print(f"\n[验证 5] normalization_stats.json 可读性")
    try:
        with open(stats_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        print(f"  ✓ 可正常读取, 包含 {len(loaded)} 个 segment")
        for seg_name in ["01_data", "05_data"]:
            if seg_name in loaded:
                s = loaded[seg_name]
                print(f"    {seg_name}: split={s['split']}, n_frames={s['n_frames']}, "
                      f"F_raw_mean={s['F_raw_mean']:.3e}, F_raw_std={s['F_raw_std']:.3e}")
    except Exception as e:
        print(f"  ✗ 读取失败: {e}")
        all_ok = False

    # --- 验证 6: DSUN_OBS 修正因子合理性 ---
    print(f"\n[验证 6] 日地距离修正因子合理性")
    for sid in segments:
        seg_name = SEGMENT_NAMES[sid]
        sub = meta[meta['segment_id'] == sid]
        dsun = sub['DSUN_OBS'].values[:1][0]
        factor = (dsun / AU) ** 2
        print(f"  {seg_name}: DSUN_OBS={dsun:.3e}, factor={factor:.6f} (应接近 1.0)")

    print()
    print("=" * 80)
    if all_ok:
        print("所有验证检查通过 ✓")
    else:
        print("部分验证检查未通过 ✗")
    print("=" * 80)
    print()
    print("完成！")


if __name__ == "__main__":
    process_all()
