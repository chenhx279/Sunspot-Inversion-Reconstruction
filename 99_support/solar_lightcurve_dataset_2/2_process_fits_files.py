"""
FITS 文件坏点过滤处理脚本（严格版）
======================================
针对 SDO/HMI 连续谱 FITS 文件，基于头关键字 + 图像数据双重校验。

使用的头关键字（HDU 1 — CompImageHDU）：
  - DATE-OBS     : 观测日期
  - CADENCE      : 曝光间隔（秒，代替 EXPTIME）
  - DSUN_OBS     : 日心距离（米，代替 SOLAR_DIST）
  - QUALITY      : HMI 数据质量标志（0=正常）
  - SATVALS      : 饱和像素数
  - MISSVALS     : 缺失像素数
  - TOTVALS      : 有效像素总数（用于计算饱和/缺失比例）
  - DATAMIN      : 像素最小值
  - DATAMAX      : 像素最大值
  - DATAMEAN     : 像素平均值
  - NAXIS1/NAXIS2: 图像尺寸
"""

import os
import glob
import numpy as np
import pandas as pd
from astropy.io import fits


# =====================================================================
# 阈值配置（可根据数据实际情况调整）
# =====================================================================
THRESHOLDS = {
    # 头信息阈值
    'DSUN_OBS_MIN': 1.4e11,        # 日心距下限（米），~0.94 AU
    'DSUN_OBS_MAX': 1.6e11,        # 日心距上限（米），~1.07 AU
    'CADENCE_MIN': 1.0,            # 最小曝光间隔（秒）
    # 图像质量阈值
    'SAT_RATIO_MAX': 0.05,         # 饱和像素比例上限（5%）
    'MISS_RATIO_MAX': 0.05,        # 缺失像素比例上限（5%）
    'NAN_RATIO_MAX': 0.60,         # NaN 比例上限（60%）
    'BLACK_MAX': 0.0,              # 全黑判定阈值（最大值 ≤ 此值）
}


def read_fits_header(info):
    """
    仅从头关键字提取所需信息（不加载图像数据），速度快。
    """
    try:
        with fits.open(info['filepath'], memmap=False) as hdul:
            if len(hdul) < 2:
                return None
            hdr = hdul[1].header

        return {
            'filepath': info['filepath'],
            'filename': info['filename'],
            # 时间
            'DATE-OBS': hdr.get('DATE-OBS', None),
            'T_OBS':    hdr.get('T_OBS', None),
            # 曝光
            'CADENCE':  hdr.get('CADENCE', hdr.get('EXPTIME', None)),
            # 日心距
            'DSUN_OBS': hdr.get('DSUN_OBS', hdr.get('SOLAR_DIST', None)),
            'DSUN_REF': hdr.get('DSUN_REF', None),
            # 质量标志
            'QUALITY':  hdr.get('QUALITY', None),
            # 像素统计（头中预计算值）
            'SATVALS':  hdr.get('SATVALS', None),
            'MISSVALS': hdr.get('MISSVALS', None),
            'TOTVALS':  hdr.get('TOTVALS', None),
            'DATAMIN':  hdr.get('DATAMIN', None),
            'DATAMAX':  hdr.get('DATAMAX', None),
            'DATAMEAN': hdr.get('DATAMEAN', None),
            'DATARMS':  hdr.get('DATARMS', None),
            # 图像尺寸
            'NAXIS1':   hdr.get('NAXIS1', None),
            'NAXIS2':   hdr.get('NAXIS2', None),
        }
    except Exception:
        return None


def load_data(info):
    """
    延迟加载图像数据（仅在头检查通过后调用）。
    返回 (ok, reason)，成功时将 'data' 写入 info。
    """
    try:
        with fits.open(info['filepath'], memmap=False) as hdul:
            if len(hdul) < 2:
                return False, "HDU结构不完整"
            data = hdul[1].data
            if data is None:
                return False, "图像数据为空"
            info['data'] = data
            return True, "数据加载成功"
    except Exception as e:
        return False, f"数据加载失败: {str(e)}"


# =====================================================================
# 第 1 层：头关键字检查（不加载数据，极快）
# =====================================================================

def check_header(info):
    """
    仅基于头关键字判断，不加载图像数据。
    返回 (is_valid, reason)
    """
    if info is None:
        return False, "无法读取文件头"

    # ----- 1. 关键信息缺失 -----
    required_keys = ['DATE-OBS', 'CADENCE', 'DSUN_OBS']
    for key in required_keys:
        if info[key] is None:
            return False, f"缺少关键头信息: {key}"

    # ----- 2. QUALITY 质量标志 -----
    if info['QUALITY'] is not None:
        try:
            quality = int(info['QUALITY'])
            if quality != 0:
                return False, f"QUALITY质量标志异常 (值={quality}, 期望=0)"
        except (ValueError, TypeError):
            return False, "QUALITY格式错误"

    # ----- 3. CADENCE 曝光间隔 -----
    try:
        cadence = float(info['CADENCE'])
        if cadence <= THRESHOLDS['CADENCE_MIN']:
            return False, (f"CADENCE异常 "
                           f"(值={cadence}, 阈值>{THRESHOLDS['CADENCE_MIN']})")
    except (ValueError, TypeError):
        return False, "CADENCE格式错误"

    # ----- 4. DSUN_OBS 日心距 -----
    try:
        dsun = float(info['DSUN_OBS'])
        if dsun <= THRESHOLDS['DSUN_OBS_MIN'] or dsun >= THRESHOLDS['DSUN_OBS_MAX']:
            return False, (f"DSUN_OBS超出合理范围 "
                           f"(值={dsun:.3e}, "
                           f"阈值=[{THRESHOLDS['DSUN_OBS_MIN']:.3e}, "
                           f"{THRESHOLDS['DSUN_OBS_MAX']:.3e}])")
    except (ValueError, TypeError):
        return False, "DSUN_OBS格式错误"

    # ----- 5. 图像尺寸合理性 -----
    n1 = info.get('NAXIS1')
    n2 = info.get('NAXIS2')
    if n1 is None or n2 is None:
        return False, "缺少NAXIS1/NAXIS2"
    try:
        n1, n2 = int(n1), int(n2)
        if n1 <= 0 or n2 <= 0:
            return False, f"图像尺寸异常 (NAXIS1={n1}, NAXIS2={n2})"
    except (ValueError, TypeError):
        return False, "NAXIS1/NAXIS2格式错误"

    # ----- 6. 从头统计量快速预判 -----
    tot = info.get('TOTVALS')
    if tot is not None:
        try:
            tot = float(tot)
        except (ValueError, TypeError):
            tot = None

    # 6a. 饱和比例
    sat = info.get('SATVALS')
    if sat is not None and tot is not None:
        try:
            sat_ratio = float(sat) / tot
            if sat_ratio > THRESHOLDS['SAT_RATIO_MAX']:
                return False, (f"饱和像素比例过高 "
                               f"(SATVALS/TOTVALS={sat_ratio:.2%} > "
                               f"{THRESHOLDS['SAT_RATIO_MAX']:.0%})")
        except (ValueError, TypeError, ZeroDivisionError):
            pass

    # 6b. 缺失比例
    miss = info.get('MISSVALS')
    if miss is not None and tot is not None:
        try:
            miss_ratio = float(miss) / tot
            if miss_ratio > THRESHOLDS['MISS_RATIO_MAX']:
                return False, (f"缺失像素比例过高 "
                               f"(MISSVALS/TOTVALS={miss_ratio:.2%} > "
                               f"{THRESHOLDS['MISS_RATIO_MAX']:.0%})")
        except (ValueError, TypeError, ZeroDivisionError):
            pass

    # 6c. DATAMIN/DATAMAX 快速预判
    dmin = info.get('DATAMIN')
    dmax = info.get('DATAMAX')
    if dmin is not None and dmax is not None:
        try:
            dmin, dmax = float(dmin), float(dmax)
            if dmax <= THRESHOLDS['BLACK_MAX']:
                return False, f"图像全黑 (DATAMAX={dmax})"
            if dmin < -1e3 or dmax > 1e6:
                return False, f"像素值范围异常 (DATAMIN={dmin}, DATAMAX={dmax})"
        except (ValueError, TypeError):
            pass

    return True, "头信息检查通过"


# =====================================================================
# 第 2 层：图像数据检查（加载像素数据）
# =====================================================================

def check_pixel_data(info):
    """
    基于实际像素数据做深度检查。
    返回 (is_valid, reason)
    """
    data = info.get('data')
    if data is None:
        return False, "像素数据为空"

    if not isinstance(data, np.ndarray):
        return False, "像素数据不是 ndarray"

    total_pixels = data.size
    if total_pixels == 0:
        return False, "像素数据为空数组"

    # ----- 1. 全黑 / 全坏检查 -----
    finite_mask = np.isfinite(data)
    if not finite_mask.any():
        return False, "所有像素均为非有限值"

    valid_data = data[finite_mask]
    if len(valid_data) == 0:
        return False, "无有效像素值"

    # ----- 2. 全黑 -----
    if np.max(valid_data) <= THRESHOLDS['BLACK_MAX']:
        return False, "图像全黑（像素最大值 ≤ 0）"

    # ----- 3. 数据过于单一（全饱和或全常数）-----
    try:
        std_val = float(np.nanstd(valid_data))
        p_low, p_high = np.nanpercentile(valid_data, [0.1, 99.9])
    except Exception:
        return False, "无法计算图像统计量"

    if std_val < 1e-6 or (p_high - p_low) < 1e-6:
        return False, "图像数据过于单一（疑似全饱和/全常数）"

    # 采样唯一值估计（低成本）
    try:
        step = max(1, len(valid_data) // 200000)
        sample = valid_data.ravel()[::step]
        if len(np.unique(sample)) < 5:
            return False, "图像数据过于单一（采样判定）"
    except Exception:
        pass

    # ----- 4. NaN 比例 -----
    nan_count = np.isnan(data).sum()
    nan_ratio = nan_count / total_pixels
    if nan_ratio > THRESHOLDS['NAN_RATIO_MAX']:
        return False, (f"NaN像素比例过高 "
                       f"({nan_ratio:.2%} > {THRESHOLDS['NAN_RATIO_MAX']:.0%})")

    # ----- 5. 与头统计量一致性检查 -----
    dmean_hdr = info.get('DATAMEAN')
    if dmean_hdr is not None and len(valid_data) > 0:
        try:
            data_mean = float(np.nanmean(valid_data))
            hdr_mean = float(dmean_hdr)
            if abs(data_mean - hdr_mean) > 0.1 * abs(hdr_mean) + 0.01:
                return False, (f"头信息DATAMEAN与实际数据不符 "
                               f"(头={hdr_mean:.6f}, 实际={data_mean:.6f})")
        except (ValueError, TypeError):
            pass

    return True, "像素数据检查通过"


# =====================================================================
# 综合验证流程
# =====================================================================

def validate_fits_file(info):
    """
    两步验证：
      1. 头关键字检查（快速，不加载数据）
      2. 像素数据检查（仅在头检查通过后）
    返回 (is_valid, reason, updated_info)
    """
    header_ok, header_reason = check_header(info)
    if not header_ok:
        return False, header_reason, info

    load_ok, load_reason = load_data(info)
    if not load_ok:
        return False, load_reason, info

    pixel_ok, pixel_reason = check_pixel_data(info)
    if not pixel_ok:
        return False, pixel_reason, info

    return True, "通过所有检查", info


# =====================================================================
# 主处理函数
# =====================================================================

def process_fits_files(source_dirs, output_dir):
    """
    处理所有 FITS 文件

    参数：
        source_dirs: 源目录列表
        output_dir:  输出目录
    返回：
        valid_count, bad_count
    """
    print("=" * 80)
    print("FITS 文件坏点过滤处理（严格模式）")
    print("=" * 80)

    os.makedirs(output_dir, exist_ok=True)

    valid_files = []
    bad_files = []

    # 阈值打印
    print("\n当前阈值设置:")
    for k, v in THRESHOLDS.items():
        print(f"  {k}: {v}")
    print()

    total_files = sum(
        len(glob.glob(os.path.join(d, "*.fits")))
        for d in source_dirs if os.path.exists(d)
    )

    processed = 0
    for source_dir in source_dirs:
        print(f"\n【目录】{source_dir}")
        if not os.path.exists(source_dir):
            print(f"  警告：目录不存在，跳过")
            continue

        fits_files = sorted(glob.glob(os.path.join(source_dir, "*.fits")))
        print(f"  找到 {len(fits_files)} 个 FITS 文件")

        for fits_file in fits_files:
            processed += 1
            filename = os.path.basename(fits_file)
            pct = processed / total_files * 100
            print(f"\r  总进度: {processed}/{total_files} ({pct:.1f}%) | {filename[:50]:50s}", end="", flush=True)

            info = {'filepath': fits_file, 'filename': filename}

            # 读头
            info = read_fits_header(info)
            if info is None:
                bad_files.append({
                    'filename': filename, 'filepath': fits_file,
                    'DATE-OBS': 'N/A', 'CADENCE': 'N/A',
                    'DSUN_OBS': 'N/A', 'QUALITY': 'N/A',
                    'reason': "无法读取文件头",
                })
                continue

            # 验证
            is_valid, reason, info = validate_fits_file(info)

            if is_valid:
                valid_files.append({
                    'filename': filename, 'filepath': fits_file,
                    'DATE-OBS': info['DATE-OBS'],
                    'CADENCE':  info['CADENCE'],
                    'DSUN_OBS': info['DSUN_OBS'],
                    'QUALITY':  info['QUALITY'],
                    'SATVALS':  info['SATVALS'],
                    'MISSVALS': info['MISSVALS'],
                    'status':   'valid',
                })
            else:
                bad_files.append({
                    'filename': filename, 'filepath': fits_file,
                    'DATE-OBS': info.get('DATE-OBS', 'N/A'),
                    'CADENCE':  info.get('CADENCE', 'N/A'),
                    'DSUN_OBS': info.get('DSUN_OBS', 'N/A'),
                    'QUALITY':  info.get('QUALITY', 'N/A'),
                    'reason':   reason,
                })

    print("\n")

    # ==================== 保存结果 ====================
    print("=" * 80)
    print("保存结果...")
    print("=" * 80)

    if valid_files:
        valid_df = pd.DataFrame(valid_files)
        valid_csv = os.path.join(output_dir, 'valid_files.csv')
        valid_df.to_csv(valid_csv, index=False, encoding='utf-8-sig')
        print(f"  ✓ 有效文件列表 -> {valid_csv}  ({len(valid_files)} 条)")
    else:
        print("  ⚠ 没有有效文件")

    if bad_files:
        bad_df = pd.DataFrame(bad_files)
        bad_csv = os.path.join(output_dir, 'bad_files.csv')
        bad_df.to_csv(bad_csv, index=False, encoding='utf-8-sig')
        print(f"  ✓ 无效文件列表 -> {bad_csv}  ({len(bad_files)} 条)")
        print()
        print("  无效原因分布:")
        reason_counts = pd.Series([b['reason'] for b in bad_files]).value_counts()
        for reason, count in reason_counts.items():
            print(f"    [{count:4d}] {reason}")
    else:
        print("  ✓ 没有无效文件")

    # ==================== 统计输出 ====================
    print()
    print("=" * 80)
    print("处理结果统计")
    print("=" * 80)
    print(f"  有效文件: {len(valid_files)}")
    print(f"  无效文件: {len(bad_files)}")
    print(f"  总计:     {len(valid_files) + len(bad_files)}")
    rate = len(valid_files) / (len(valid_files) + len(bad_files) or 1)
    print(f"  通过率:   {rate:.1%}")
    print("=" * 80)

    return len(valid_files), len(bad_files)


def main():
    """主函数"""
    base_path = r"f:\project_2026\solar_lightcurve_dataset_2"
    source_dirs = [
        os.path.join(base_path, "01_raw_fits", "01_data"),
        os.path.join(base_path, "01_raw_fits", "02_data"),
        os.path.join(base_path, "01_raw_fits", "03_data"),
        os.path.join(base_path, "01_raw_fits", "04_data"),
        os.path.join(base_path, "01_raw_fits", "05_data"),
    ]
    output_dir = os.path.join(base_path, "02_falut_point_processed")
    valid_count, bad_count = process_fits_files(source_dirs, output_dir)
    print(f"\n处理完成！有效文件: {valid_count}, 坏数据: {bad_count}")


if __name__ == "__main__":
    main()
