# -*- coding: utf-8 -*-
"""
步骤①②：头信息校验 + 像素级坏点清洗
========================================
① 头关键字 + 图像数据双重校验 → 02_processed_fits/valid_files.csv
② 像素级清洗（BLANK/NaN-Inf/饱和/日面外 → 置 NaN）→ 03_preprocessed_fits/

基于 dataset_2 的 2_process_fits_files.py（校验）与 3_pixel_cleaning.py（清洗），
仅改动：数据源为 solar_dataset/1_RawData，split 按 2014-2024 与 train/validate 划分。
"""
import os
import sys
import glob
import numpy as np
import pandas as pd
from astropy.io import fits
from datetime import datetime

import config_dataset as C

# 避免 GBK 控制台编码错误
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# =====================================================================
# 头校验阈值（来自 dataset_2）
# =====================================================================
THRESHOLDS = {
    'DSUN_OBS_MIN': 1.4e11,
    'DSUN_OBS_MAX': 1.6e11,
    'CADENCE_MIN': 1.0,
    'SAT_RATIO_MAX': 0.05,
    'MISS_RATIO_MAX': 0.05,
    'NAN_RATIO_MAX': 0.60,
    'BLACK_MAX': 0.0,
}


# ---------------------------------------------------------------------
# ① 日期 & split
# ---------------------------------------------------------------------
def get_date_from_name(fname):
    """从文件名提取 yyyymmdd -> datetime。"""
    base = os.path.basename(fname)
    d = base.split('.')[2].split('_')[0]   # 形如 20130101
    return datetime.strptime(d, '%Y%m%d')


def assign_split(date):
    """按 (TRAIN_YEARS, VALID_YEARS) 划分 split。范围外返回 None。"""
    y = date.year
    if C.TRAIN_YEARS[0] <= y <= C.TRAIN_YEARS[1]:
        return C.SPLIT_TRAIN
    if C.VALID_YEARS[0] <= y <= C.VALID_YEARS[1]:
        return C.SPLIT_VALID
    return None


# ---------------------------------------------------------------------
# ① 头关键字读取
# ---------------------------------------------------------------------
def read_header_info(filepath):
    try:
        with fits.open(filepath, memmap=False) as hdul:
            if len(hdul) < 2:
                return None
            hdr = hdul[1].header
        return {
            'filepath': filepath,
            'filename': os.path.basename(filepath),
            'DATE-OBS': hdr.get('DATE-OBS', None),
            'T_OBS': hdr.get('T_OBS', None),
            'T_REC': hdr.get('T_REC', None),
            'CADENCE': hdr.get('CADENCE', hdr.get('EXPTIME', None)),
            'DSUN_OBS': hdr.get('DSUN_OBS', hdr.get('SOLAR_DIST', None)),
            'QUALITY': hdr.get('QUALITY', None),
            'SATVALS': hdr.get('SATVALS', None),
            'MISSVALS': hdr.get('MISSVALS', None),
            'TOTVALS': hdr.get('TOTVALS', None),
            'DATAMIN': hdr.get('DATAMIN', None),
            'DATAMAX': hdr.get('DATAMAX', None),
            'DATAMEAN': hdr.get('DATAMEAN', None),
            'NAXIS1': hdr.get('NAXIS1', None),
            'NAXIS2': hdr.get('NAXIS2', None),
            'CRPIX1': hdr.get('CRPIX1', None),
            'CRPIX2': hdr.get('CRPIX2', None),
            'CDELT1': hdr.get('CDELT1', None),
            'CDELT2': hdr.get('CDELT2', None),
            'RSUN_OBS': hdr.get('RSUN_OBS', None),
        }
    except Exception:
        return None


def check_header(info):
    """仅头关键字判据，返回 (valid, reason)。"""
    if info is None:
        return False, "无法读取文件头"
    if info['DSUN_OBS'] is None:
        return False, "缺DSUN_OBS"
    try:
        dsun = float(info['DSUN_OBS'])
        if not (THRESHOLDS['DSUN_OBS_MIN'] <= dsun <= THRESHOLDS['DSUN_OBS_MAX']):
            return False, f"DSUN_OBS异常={dsun:.3e}"
    except (ValueError, TypeError):
        return False, "DSUN_OBS格式错误"
    q = info['QUALITY']
    if q is not None:
        try:
            if int(q) != 0:
                return False, f"QUALITY={q}"
        except (ValueError, TypeError):
            return False, "QUALITY格式错误"
    # DATAMIN/DATAMAX 预判
    dmin, dmax = info['DATAMIN'], info['DATAMAX']
    if dmin is not None and dmax is not None:
        try:
            dmax = float(dmax)
            if dmax <= THRESHOLDS['BLACK_MAX']:
                return False, "全黑"
            if float(dmin) < -1e3 or dmax > 1e6:
                return False, "像素值范围异常"
        except (ValueError, TypeError):
            pass
    return True, "OK"


# ---------------------------------------------------------------------
# ② 像素清洗
# ---------------------------------------------------------------------
def mask_blank(data, header):
    if "BLANK" not in header:
        return data, 0
    blank_raw = int(header["BLANK"])
    bscale = float(header.get("BSCALE", 1.0))
    bzero = float(header.get("BZERO", 0.0))
    blank_phys = blank_raw * bscale + bzero
    m = np.isclose(data, blank_phys, rtol=1e-6, atol=1e-6)
    data[m] = np.nan
    return data, int(m.sum())


def mask_nonfinite(data):
    m = ~np.isfinite(data)
    data[m] = np.nan
    return data, int(m.sum())


def mask_saturation(data):
    m = data > C.SATURATION_THRESHOLD
    data[m] = np.nan
    return data, int(m.sum())


def mask_off_disk(data, header):
    crpix1 = float(header.get("CRPIX1", header["NAXIS1"] / 2))
    crpix2 = float(header.get("CRPIX2", header["NAXIS2"] / 2))
    cdelt1 = float(header.get("CDELT1", 0.5))
    rsun = float(header.get("RSUN_OBS", 950.0))
    cx, cy = crpix1 - 1.0, crpix2 - 1.0
    ny, nx = data.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    r_px = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) * cdelt1
    m = r_px > rsun
    data[m] = np.nan
    return data, int(m.sum())


def clean_image(data, header):
    data = data.astype(np.float32)
    data, n_blank = mask_blank(data, header)
    data, n_nan = mask_nonfinite(data)
    data, n_sat = mask_saturation(data)
    data, n_off = mask_off_disk(data, header)
    n_bad = int(np.isnan(data).sum())
    return data, n_blank, n_nan, n_sat, n_off, n_bad


# ---------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------
def main():
    print("=" * 80)
    print("步骤①②：头信息校验 + 像素级坏点清洗")
    print(f"数据源: {C.RAW_DIR}")
    print("=" * 80)

    os.makedirs(C.P2, exist_ok=True)
    os.makedirs(C.P3, exist_ok=True)
    os.makedirs(os.path.join(C.P3, C.SPLIT_TRAIN), exist_ok=True)
    os.makedirs(os.path.join(C.P3, C.SPLIT_VALID), exist_ok=True)

    files = sorted(glob.glob(os.path.join(C.RAW_DIR, "*.fits")))
    print(f"原始帧数: {len(files)}")

    valid_records = []
    n_ok = n_fail_header = n_out_year = 0

    for i, fp in enumerate(files):
        fname = os.path.basename(fp)
        date = get_date_from_name(fname)
        split = assign_split(date)
        if split is None:                       # 2013 / 2025-2026 → 不使用
            n_out_year += 1
            continue
        info = read_header_info(fp)
        ok, reason = check_header(info)
        if not ok:
            n_fail_header += 1
            print(f"[skip] {fname[:50]}：{reason}")
            continue
        # 清洗
        with fits.open(fp, memmap=False) as hdul:
            header = hdul[1].header
            raw = hdul[1].data
        if raw is None:
            n_fail_header += 1
            print(f"[skip] {fname[:50]}：数据为空")
            continue
        data, n_blank, n_nan, n_sat, n_off, n_bad = clean_image(raw, header)
        if n_bad == data.size:
            n_fail_header += 1
            print(f"[skip] {fname[:50]}：全 NaN")
            continue

        # 保存清洗后 FITS（继承头，新增清洗统计）
        out_header = header.copy()
        out_header["CLEANING"] = (True, "bad pixels set to NaN by step2")
        out_header["N_BAD"] = (int(n_bad), "bad pixels (NaN) after cleaning")
        out_header["N_VALID"] = (int(data.size - n_bad), "valid pixels")
        if "BLANK" in out_header:
            del out_header["BLANK"]
        out_path = os.path.join(C.P3, split, fname)
        out_hdu = fits.CompImageHDU(data, header=out_header, compression_type="RICE_1")
        out_hdu.writeto(out_path, overwrite=True)

        valid_records.append({
            "T_REC": header.get("T_REC", ""),
            "T_OBS": header.get("T_OBS", ""),
            "filepath": out_path,
            "filename": fname,
            "split": split,
            "QUALITY": header.get("QUALITY", ""),
            "DSUN_OBS": header.get("DSUN_OBS", ""),
            "RSUN_OBS": header.get("RSUN_OBS", ""),
            "CRPIX1": header.get("CRPIX1", ""),
            "CRPIX2": header.get("CRPIX2", ""),
            "CDELT1": header.get("CDELT1", ""),
            "CDELT2": header.get("CDELT2", ""),
            "n_blank": n_blank,
            "n_nan_bad": n_nan,
            "n_sat": n_sat,
            "n_off_disk": n_off,
            "n_bad_total": n_bad,
            "n_valid": int(data.size - n_bad),
            "frac_bad": round(n_bad / data.size, 6),
        })
        n_ok += 1
        if (i + 1) % 500 == 0:
            print(f"  进度 {i+1}/{len(files)}，合格 {n_ok}")

    df = pd.DataFrame(valid_records)
    valid_csv = os.path.join(C.P2, "valid_files.csv")
    df.to_csv(valid_csv, index=False, encoding="utf-8-sig")
    print(f"\n✓ valid_files.csv -> {valid_csv}  共 {len(df)} 条")
    print(f"  合格: {n_ok} | 头校验失败: {n_fail_header} | 年份范围外: {n_out_year}")
    print(f"  train: {len(df[df['split']==C.SPLIT_TRAIN])}, "
          f"validate: {len(df[df['split']==C.SPLIT_VALID])}")


if __name__ == "__main__":
    main()
