"""
像素级坏点剔除
======================================
读取 valid_files.csv 中的合格 FITS 文件，按以下顺序清理坏点：
  1. BLANK 整型坏点
  2. NaN / Inf
  3. 饱和像素（> 1.5 DN/s）
  4. 日面外像素（坐标掩膜）

输出：
  - 清洗后的 FITS 文件 → 03_preprocessed_fits/{segment_id}/
  - metadata.csv
"""

import os
import glob
import numpy as np
import pandas as pd
from astropy.io import fits
from datetime import datetime


# =====================================================================
# 配置
# =====================================================================
PROJECT_ROOT = r"f:\project_2026\solar_lightcurve_dataset_2"
VALID_CSV = os.path.join(PROJECT_ROOT, "02_falut_point_processed", "valid_files.csv")
OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "03_preprocessed_fits")

# 饱和阈值（DN/s）
SATURATION_THRESHOLD = 1.5

# 分段时间段配置（根据文件名中的年份和 batch 编号划分）
SEGMENTS = {
    1: {"dir": "01_data", "split": "train"},
    2: {"dir": "02_data", "split": "train"},
    3: {"dir": "03_data", "split": "train"},
    4: {"dir": "04_data", "split": "train"},
    5: {"dir": "05_data", "split": "validate"},
}

# 输出文件夹名
OUTPUT_SUBDIRS = {
    1: "01_data",
    2: "02_data",
    3: "03_data",
    4: "04_data",
    5: "05_data",
}


def read_fits_data(fits_path):
    """读取 FITS 文件，返回 (data_float32, header)"""
    with fits.open(fits_path, memmap=False) as hdul:
        if len(hdul) < 2:
            return None, None
        header = hdul[1].header
        data = hdul[1].data.astype(np.float32)
    return data, header


def get_segment_id(filepath):
    """根据文件路径判断属于哪个 segment"""
    for sid, seg in SEGMENTS.items():
        if seg["dir"] in filepath:
            return sid
    return None


def mask_blank(data, header):
    """
    第一类：BLANK 整型坏点
    读取 BLANK、BSCALE、BZERO，计算定标后物理值，将匹配像素设为 NaN。
    """
    if "BLANK" not in header:
        return data, 0

    blank_raw = int(header["BLANK"])
    bscale = float(header.get("BSCALE", 1.0))
    bzero = float(header.get("BZERO", 0.0))
    blank_physical = blank_raw * bscale + bzero

    mask = np.isclose(data, blank_physical, rtol=1e-6, atol=1e-6)
    n_blank = int(mask.sum())
    data[mask] = np.nan
    return data, n_blank


def mask_nonfinite(data):
    """
    第二类：NaN 和 Inf
    将所有非有限值设为 NaN。
    """
    mask = ~np.isfinite(data)
    n_nan = int(mask.sum())
    data[mask] = np.nan
    return data, n_nan


def mask_saturation(data, header):
    """
    第三类：饱和像素
    将强度超过 1.5 DN/s 的像素设为 NaN。
    与头文件 SATVALS 做交叉验证，差异超过 10 倍则打印警告。
    """
    mask = data > SATURATION_THRESHOLD
    n_sat = int(mask.sum())
    data[mask] = np.nan

    # 交叉验证
    satvals_hdr = header.get("SATVALS")
    if satvals_hdr is not None and n_sat > 0:
        try:
            satvals_hdr = int(satvals_hdr)
            ratio = n_sat / max(satvals_hdr, 1)
            if ratio > 10 or (satvals_hdr > 0 and n_sat / satvals_hdr > 10):
                print(f"      警告: 实测饱和数 {n_sat} 与头文件 SATVALS={satvals_hdr} 差异超过 10 倍")
        except (ValueError, TypeError):
            pass

    return data, n_sat


def mask_off_disk(data, header):
    """
    第四类：日面外像素
    使用 meshgrid 向量化计算每个像素到日面中心的角距离。
    CRPIX1/CRPIX2 为 1-indexed，转为 0-indexed 时必须减 1。
    坐标网格使用后立即释放内存。
    """
    crpix1 = float(header.get("CRPIX1", header["NAXIS1"] / 2))
    crpix2 = float(header.get("CRPIX2", header["NAXIS2"] / 2))
    cdelt1 = float(header.get("CDELT1", 0.5))
    rsun_obs = float(header.get("RSUN_OBS", 950.0))

    # 转为 0-indexed
    cx = crpix1 - 1.0
    cy = crpix2 - 1.0

    ny, nx = data.shape
    x = np.arange(nx, dtype=np.float32) - cx
    y = np.arange(ny, dtype=np.float32) - cy

    # 向量化 meshgrid
    xx, yy = np.meshgrid(x, y)
    # 释放坐标向量
    del x, y

    dist_arcsec = np.sqrt(xx ** 2 + yy ** 2) * cdelt1
    # 释放网格
    del xx, yy

    mask = dist_arcsec > rsun_obs
    n_offdisk = int(mask.sum())
    data[mask] = np.nan
    # 释放距离矩阵
    del dist_arcsec, mask

    return data, n_offdisk


def build_output_header(orig_header, n_bad_total, n_valid):
    """
    构建输出 FITS 头文件：
    - 继承原始 HDU[1] 的所有头信息
    - 新增 CLEANING、N_BAD、N_VALID
    - 移除 BLANK
    """
    header = orig_header.copy()

    header["CLEANING"] = (True, "bad pixels set to NaN by step3")
    header["N_BAD"] = (int(n_bad_total), "total bad pixels (NaN) after cleaning")
    header["N_VALID"] = (int(n_valid), "valid pixels after cleaning")

    if "BLANK" in header:
        del header["BLANK"]

    return header


def process_all_files():
    """主处理流程"""
    print("=" * 80)
    print("像素级坏点剔除处理")
    print("=" * 80)
    print()

    # 读取合格文件列表
    valid_df = pd.read_csv(VALID_CSV)
    print(f"读取 valid_files.csv: {len(valid_df)} 条记录")
    print()

    # 创建输出目录
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    for subdir in OUTPUT_SUBDIRS.values():
        os.makedirs(os.path.join(OUTPUT_ROOT, subdir), exist_ok=True)

    metadata_records = []
    total_files = len(valid_df)
    processed = 0
    skipped_all_nan = 0
    warned_high_bad = 0

    for idx, row in valid_df.iterrows():
        processed += 1
        fits_path = row["filepath"]
        filename = row["filename"]
        segment_id = get_segment_id(fits_path)
        if segment_id is None:
            print(f"  跳过无法识别 segment 的文件: {filename}")
            continue

        out_subdir = OUTPUT_SUBDIRS[segment_id]
        out_path = os.path.join(OUTPUT_ROOT, out_subdir, filename)

        print(f"\r  [{processed}/{total_files}] 处理: {filename[:55]:55s}", end="", flush=True)

        # 读取数据
        data, header = read_fits_data(fits_path)
        if data is None or header is None:
            print(f"\n  错误: 无法读取 {fits_path}，跳过")
            continue

        # ---- 第 1 类：BLANK ----
        data, n_blank = mask_blank(data, header)

        # ---- 第 2 类：NaN / Inf ----
        data, n_nan = mask_nonfinite(data)

        # ---- 第 3 类：饱和 ----
        data, n_sat = mask_saturation(data, header)

        # ---- 第 4 类：日面外 ----
        data, n_offdisk = mask_off_disk(data, header)

        # ---- 统计 ----
        n_bad_total = int(np.isnan(data).sum())
        n_valid = int(data.size - n_bad_total)
        frac_bad = round(n_bad_total / data.size, 6)

        # ---- 保存 ----
        if n_bad_total == data.size:
            print(f"\n  错误: 全帧为 NaN，跳过保存: {filename}")
            skipped_all_nan += 1
            continue

        if frac_bad > 0.5:
            print(f"\n  警告: 坏点比例 {frac_bad:.1%} > 50%: {filename}")
            warned_high_bad += 1

        out_header = build_output_header(header, n_bad_total, n_valid)
        # RICE_1 压缩（与数据集1的 03_preprocessed_fits 产物格式一致：
        # PrimaryHDU 为空 + CompImageHDU 承载数据）
        out_hdu = fits.CompImageHDU(data, header=out_header, compression_type="RICE_1")
        out_hdu.writeto(out_path, overwrite=True)

        # ---- 收集 metadata ----
        metadata_records.append({
            "T_REC":       header.get("T_REC", ""),
            "T_OBS":       header.get("T_OBS", ""),
            "segment_id":  segment_id,
            "split":       SEGMENTS[segment_id]["split"],
            "QUALITY":     header.get("QUALITY", ""),
            "MISSVALS":    header.get("MISSVALS", ""),
            "SATVALS":     header.get("SATVALS", ""),
            "QLOOK":       header.get("QLOOK", ""),
            "DSUN_OBS":    header.get("DSUN_OBS", ""),
            "RSUN_OBS":    header.get("RSUN_OBS", ""),
            "CDELT1":      header.get("CDELT1", ""),
            "CRPIX1":      header.get("CRPIX1", ""),
            "CRPIX2":      header.get("CRPIX2", ""),
            "BSCALE":      header.get("BSCALE", ""),
            "BZERO":       header.get("BZERO", ""),
            "BUNIT":       header.get("BUNIT", ""),
            "n_blank":     n_blank,
            "n_nan":       n_nan,
            "n_sat":       n_sat,
            "n_offdisk":   n_offdisk,
            "n_bad_total": n_bad_total,
            "n_valid":     n_valid,
            "frac_bad":    frac_bad,
            "file_path":   os.path.join(OUTPUT_SUBDIRS[segment_id], filename),
        })

    print("\n")
    print("=" * 80)
    print("处理完毕，保存 metadata.csv...")
    print("=" * 80)

    # ---- 保存 metadata.csv ----
    meta_df = pd.DataFrame(metadata_records)
    meta_csv = os.path.join(PROJECT_ROOT, "03_preprocessed_fits", "metadata.csv")
    meta_df.to_csv(meta_csv, index=False, encoding="utf-8-sig")
    print(f"  metadata.csv -> {meta_csv}")

    # ---- 统计总结 ----
    print()
    print(f"  处理文件总数:        {processed}")
    print(f"  成功保存:            {len(metadata_records)}")
    print(f"  全 NaN 跳过:         {skipped_all_nan}")
    print(f"  坏点 > 50% 警告:    {warned_high_bad}")

    return meta_df, metadata_records


# =====================================================================
# 验证
# =====================================================================

def run_verifications(meta_df, metadata_records):
    """执行 5 项验证检查"""
    print()
    print("=" * 80)
    print("验证检查")
    print("=" * 80)
    print()

    all_ok = True

    # --- 检查 1: metadata.csv 总行数 ---
    print(f"[验证 1] metadata.csv 总行数一致性")
    n_meta = len(meta_df)
    n_processed = len(metadata_records)
    status = "✓" if n_meta == n_processed else "✗"
    print(f"  {status} metadata.csv 行数: {n_meta}, 处理帧数: {n_processed}")
    if n_meta != n_processed:
        all_ok = False

    # --- 检查 2: 日面外像素比例 ---
    print(f"\n[验证 2] 日面外像素比例")
    offdisk_ratios = meta_df["n_offdisk"] / (meta_df["n_offdisk"] + meta_df["n_valid"])
    mean_ratio = offdisk_ratios.mean()
    status = "✓" if 0.40 <= mean_ratio <= 0.50 else "✗"
    print(f"  {status} 平均日面外像素比例: {mean_ratio:.2%} (期望 40%~50%)")
    if not (0.40 <= mean_ratio <= 0.50):
        all_ok = False

    # --- 检查 3: CRPIX 正确性 ---
    print(f"\n[验证 3] CRPIX 正确性（理论 vs 实际有效像素数）")
    errors = []
    for _, row in meta_df.iterrows():
        try:
            rsun = float(row["RSUN_OBS"])
            cdelt = float(row["CDELT1"])
            n_valid_actual = int(row["n_valid"])

            # 理论日面像素数 = π * (RSUN_OBS / CDELT1)^2
            n_theory = np.pi * (rsun / cdelt) ** 2
            error_pct = abs(n_valid_actual - n_theory) / n_theory * 100
            errors.append(error_pct)
        except (ValueError, ZeroDivisionError):
            errors.append(999)

    if errors:
        max_err = max(errors)
        mean_err = np.mean(errors)
        status = "✓" if max_err < 1.0 else "✗"
        print(f"  {status} 最大误差: {max_err:.3f}%, 平均误差: {mean_err:.3f}% (期望 < 1%)")
        if max_err >= 1.0:
            all_ok = False

    # --- 检查 4: SATVALS 交叉验证 ---
    print(f"\n[验证 4] SATVALS 交叉验证（抽查前 10 帧）")
    checked = 0
    for _, row in meta_df.head(10).iterrows():
        n_sat = int(row["n_sat"])
        satvals = row["SATVALS"]
        try:
            satvals = int(satvals)
            ratio = n_sat / max(satvals, 1)
            line_status = "✓" if ratio < 10 else "⚠"
            print(f"  {line_status} n_sat={n_sat:6d}, SATVALS={satvals:6d}, 比值={ratio:.2f}")
        except (ValueError, TypeError, ZeroDivisionError):
            print(f"  ⚠ n_sat={n_sat}, SATVALS={satvals} (无法比较)")
        checked += 1
    print(f"  抽查 {checked} 帧")

    # --- 检查 5: 随机抽样 3 个输出 FITS ---
    print(f"\n[验证 5] 随机抽样 3 个输出 FITS 文件")
    import random
    sample = meta_df.sample(n=min(3, len(meta_df)))
    for _, row in sample.iterrows():
        fpath = os.path.join(PROJECT_ROOT, "03_preprocessed_fits", row["file_path"])
        fname = os.path.basename(fpath)
        try:
            with fits.open(fpath, memmap=False) as hdul:
                # 兼容两种产物结构：CompImageHDU（数据在扩展 HDU[1]）或 PrimaryHDU
                ext = hdul[1] if len(hdul) > 1 else hdul[0]
                hdr = ext.header
                data = ext.data

                checks = []
                checks.append(("形状 (4096,4096)", data.shape == (4096, 4096)))
                checks.append(("dtype float32", data.dtype == np.float32))
                checks.append(("含 CLEANING", "CLEANING" in hdr))
                checks.append(("含 N_BAD", "N_BAD" in hdr))
                checks.append(("不含 BLANK", "BLANK" not in hdr))

                all_pass = all(c[1] for c in checks)
                status = "✓" if all_pass else "✗"
                details = ", ".join(f"{'✓' if c[1] else '✗'}{c[0]}" for c in checks)
                print(f"  {status} {fname[:50]:50s} | {details}")
                if not all_pass:
                    all_ok = False
        except Exception as e:
            print(f"  ✗ {fname[:50]:50s} | 打开失败: {str(e)}")
            all_ok = False

    print()
    print("=" * 80)
    if all_ok:
        print("所有验证检查通过 ✓")
    else:
        print("部分验证检查未通过 ✗，请查看上方详情")
    print("=" * 80)

    return all_ok


def main():
    print(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    meta_df, metadata_records = process_all_files()

    if len(meta_df) > 0:
        run_verifications(meta_df, metadata_records)
    else:
        print("\n⚠ 没有文件被处理，跳过验证")

    print("\n完成！")


if __name__ == "__main__":
    main()
