"""
数据集构建步骤 5：图像裁切、缩放与归一化
==============================================
对步骤 3 产出的全分辨率 FITS 图像裁切日面区域、缩放到 512×512、以固定物理范围
[vmin, vmax] = [0, 1.5] DN/s 线性映射到 [0,1]（保留绝对亮度，可逆反演）。
"""

import os
import numpy as np
import pandas as pd
import cv2
from astropy.io import fits
from tqdm import tqdm


# =====================================================================
# 路径与参数
# =====================================================================
PROJECT_ROOT = r"f:\project_2026\solar_lightcurve_dataset_2"
FITS_ROOT = os.path.join(PROJECT_ROOT, "03_preprocessed_fits")
META_SRC = os.path.join(FITS_ROOT, "metadata.csv")
META_SPLIT = os.path.join(PROJECT_ROOT, "04_processed_data", "valid_files.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_preprocessed_image")
OUTPUT_META = os.path.join(OUTPUT_DIR, "metadata.csv")

TARGET_SIZE = 512
SEG_NAMES = {1: "01_data", 2: "02_data", 3: "03_data", 4: "04_data", 5: "05_data"}


def crop_solar_disk(data, crpix1, crpix2, cdelt1, rsun_obs):
    """5.1 以日面中心裁切正方形区域，CRPIX 1-indexed→0-indexed 减 1。"""
    ny, nx = data.shape
    cx = round(crpix1 - 1.0)
    cy = round(crpix2 - 1.0)
    half = round(rsun_obs / cdelt1)
    x0, x1 = cx - half, cx + half
    y0, y1 = cy - half, cy + half
    crop_len = 2 * half
    if x0 >= 0 and y0 >= 0 and x1 <= nx and y1 <= ny:
        cropped = data[y0:y1, x0:x1].copy()
    else:
        cropped = np.full((crop_len, crop_len), np.nan, dtype=data.dtype)
        sx0, sx1 = max(x0, 0), min(x1, nx)
        sy0, sy1 = max(y0, 0), min(y1, ny)
        cropped[sy0 - y0:sy0 - y0 + sy1 - sy0,
                sx0 - x0:sx0 - x0 + sx1 - sx0] = data[sy0:sy1, sx0:sx1]
    return cropped, x0, y0, crop_len


def resize_with_nan(data, target_size):
    """
    5.2 双线性插值缩放 NaN 感知。
    NaN 临时填 0 → 缩放 → 根据 NaN 占比恢复。
    """
    nan_mask = np.isnan(data)
    filled = np.nan_to_num(data, nan=0.0)
    resized = cv2.resize(filled, (target_size, target_size),
                         interpolation=cv2.INTER_LINEAR).astype(np.float32)
    # 计算每个目标像素对应原始区域中的 NaN 占比（均值池化模拟）
    k = max(1, data.shape[0] // target_size)
    if k > 1:
        kernel = np.ones((k, k), dtype=np.float32) / (k * k)
        nan_ratio = cv2.filter2D(nan_mask.astype(np.float32), -1, kernel,
                                 borderType=cv2.BORDER_REFLECT)
        nan_ratio = cv2.resize(nan_ratio, (target_size, target_size),
                               interpolation=cv2.INTER_LINEAR)
    else:
        nan_ratio = cv2.resize(nan_mask.astype(np.float32), (target_size, target_size),
                               interpolation=cv2.INTER_LINEAR)
    resized[nan_ratio > 0.5] = np.nan
    return resized


FIXED_VMIN = 0.0
FIXED_VMAX = 1.5  # DN/s 饱和阈值，太阳日面典型强度 0.35~1.23 DN/s


def normalize_fixed(data, vmin=FIXED_VMIN, vmax=FIXED_VMAX):
    """
    5.3 固定物理范围线性映射到 [0,1]。
    img = clip(data, vmin, vmax)，再 (x - vmin) / (vmax - vmin)。
    全库共用同一组参数，保留跨帧/跨活动周的绝对亮度差异，反演时 img*(vmax-vmin)+vmin 可复原 DN/s。
    """
    normalized = np.clip(data, vmin, vmax)
    normalized = (normalized - vmin) / (vmax - vmin)
    normalized[np.isnan(data)] = np.nan
    return normalized


def process_all():
    """主处理流程"""
    print("=" * 80)
    print("步骤 5：图像裁切、缩放与归一化")
    print(f"目标尺寸: {TARGET_SIZE}×{TARGET_SIZE}")
    print("=" * 80)
    print()

    meta3 = pd.read_csv(META_SRC)
    meta4 = pd.read_csv(META_SPLIT)
    meta3["segment_id"] = meta3["segment_id"].astype(int)
    meta4["segment_id"] = meta4["segment_id"].astype(int)
    # meta3 已有 split 列，用 meta4 的 split 覆盖它
    meta3 = meta3.drop(columns=["split"], errors="ignore")
    meta = meta3.merge(meta4[["T_REC", "segment_id", "split"]],
                       on=["T_REC", "segment_id"], how="left")
    meta["split"] = meta["split"].fillna("train")
    print(f"读取元数据: {len(meta)} 帧")
    print(f"  train: {len(meta[meta['split']=='train'])}, "
          f"validate: {len(meta[meta['split']=='validate'])}")
    print()

    for sn in SEG_NAMES.values():
        os.makedirs(os.path.join(OUTPUT_DIR, sn), exist_ok=True)

    records, errors = [], []
    total = len(meta)

    for idx in tqdm(range(total), desc="处理进度", ncols=80):
        row = meta.iloc[idx]
        sid, seg_dir = int(row["segment_id"]), SEG_NAMES[int(row["segment_id"])]
        fname = os.path.basename(row["file_path"])
        stem = os.path.splitext(fname)[0]
        fits_full = os.path.join(FITS_ROOT, row["file_path"])
        if not os.path.exists(fits_full):
            errors.append(f"文件不存在: {fits_full}")
            continue
        try:
            with fits.open(fits_full, memmap=False) as hdul:
                ext = hdul[1] if len(hdul) > 1 else hdul[0]
                data = ext.data.astype(np.float32)
        except Exception as e:
            errors.append(f"读取失败: {e}")
            continue
        cr, cd, cdl, rs = (float(row[k]) for k in ["CRPIX1","CRPIX2","CDELT1","RSUN_OBS"])
        cropped, x0, y0, cs = crop_solar_disk(data, cr, cd, cdl, rs)
        resized = resize_with_nan(cropped, TARGET_SIZE)
        normed = normalize_fixed(resized)
        np.save(os.path.join(OUTPUT_DIR, seg_dir, f"{stem}.npy"), normed)
        np.save(os.path.join(OUTPUT_DIR, seg_dir, f"{stem}_mask.npy"), np.isnan(normed))
        records.append({"T_REC":row["T_REC"],"T_OBS":row.get("T_OBS",""),
            "segment_id":sid,"split":row["split"],"QUALITY":row.get("QUALITY",""),
            "DSUN_OBS":row.get("DSUN_OBS",""),"CRPIX1":cr,"CRPIX2":cd,
            "CDELT1":cdl,"RSUN_OBS":rs,"crop_x0":x0,"crop_y0":y0,
            "crop_size":cs,"fixed_vmin":FIXED_VMIN,"fixed_vmax":FIXED_VMAX,
            "processed_path":f"{seg_dir}/{stem}.npy","mask_path":f"{seg_dir}/{stem}_mask.npy"})

    result_df = pd.DataFrame(records)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    result_df.to_csv(OUTPUT_META, index=False, encoding="utf-8-sig")
    print(f"\n✓ metadata.csv -> {OUTPUT_META}")
    print(f"  成功: {len(records)}, 失败: {len(errors)}")

    # =================== 验证 ===================
    print("\n" + "=" * 80)
    print("验证检查")
    print("=" * 80)
    import random
    all_ok = True
    samples = random.sample(records, min(3, len(records)))

    print(f"\n[验证 1] 随机 3 帧输出 .npy")
    for rec in samples:
        arr = np.load(os.path.join(OUTPUT_DIR, rec["processed_path"]))
        valid = arr[np.isfinite(arr)]
        ok = arr.shape == (TARGET_SIZE,TARGET_SIZE) and arr.dtype == np.float32
        ok = ok and (len(valid)==0 or (valid.min()>=0 and valid.max()<=1))
        print(f"  {'✓' if ok else '✗'} shape={arr.shape}, dtype={arr.dtype}",
              end="")
        print(f", range=[{valid.min():.4f},{valid.max():.4f}]" if len(valid)>0 else ", (全NaN)")
        all_ok &= ok

    print(f"\n[验证 2] mask 文件")
    for rec in samples:
        mask = np.load(os.path.join(OUTPUT_DIR, rec["mask_path"]))
        arr = np.load(os.path.join(OUTPUT_DIR, rec["processed_path"]))
        ok = mask.shape==(TARGET_SIZE,TARGET_SIZE) and mask.dtype==bool
        ok = ok and np.array_equal(mask, np.isnan(arr))
        print(f"  {'✓' if ok else '✗'} shape={mask.shape}, dtype={mask.dtype}")
        all_ok &= ok

    print(f"\n[验证 3] 固定归一化范围一致性")
    bad = result_df[(result_df["fixed_vmin"] != FIXED_VMIN) |
                    (result_df["fixed_vmax"] != FIXED_VMAX)]
    print(f"  {'✓' if len(bad)==0 else '✗'} 全部 {len(result_df)} 行 "
          f"fixed_vmin={FIXED_VMIN}, fixed_vmax={FIXED_VMAX}")
    all_ok &= len(bad) == 0

    print(f"\n[验证 4] 裁切中心偏差")
    rec = samples[0]
    cx_exp, cy_exp = round(float(rec["CRPIX1"])-1), round(float(rec["CRPIX2"])-1)
    cx_act = rec["crop_x0"] + rec["crop_size"]//2
    cy_act = rec["crop_y0"] + rec["crop_size"]//2
    ok = abs(cx_act-cx_exp)<=1 and abs(cy_act-cy_exp)<=1
    print(f"  {'✓' if ok else '✗'} dx={abs(cx_act-cx_exp)}, dy={abs(cy_act-cy_exp)}")
    all_ok &= ok

    print(f"\n[验证 5] 帧数一致")
    print(f"  {'✓' if len(records)==len(meta) else '✗'} {len(meta)}→{len(records)}")
    all_ok &= len(records) == len(meta)

    print("\n" + "=" * 80)
    print(f"{'所有验证通过 ✓' if all_ok else '部分验证未通过 ✗'}")
    print("=" * 80)


if __name__ == "__main__":
    process_all()
