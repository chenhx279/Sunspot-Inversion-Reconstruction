# -*- coding: utf-8 -*-
"""
步骤③：空间降分辨率 4096→512（方案 A）
========================================
读取步骤②清洗后的 FITS（03_preprocessed_fits，4096×4096 DN/s），
日面中心裁切 → NaN 感知缩放至 512×512 → 保存 DN/s（不归一化）+ mask。

输出 04_lowres_images/{train|validate}/{stem}.npy (float32 512×512, DN/s)
      + {stem}_mask.npy (bool 无效像素)
      + metadata.csv（含原始 WCS 与缩放几何，供黑子识别坐标转换）

关键：黑子面积占比/质心/倾角是比例/几何量，不随分辨率变化，
      因此 512 图即可用于黑子识别（速度 64 倍提升，精度不变）。
"""
import os
import sys
import numpy as np
import pandas as pd
import cv2
from astropy.io import fits
from tqdm import tqdm

import config_dataset as C

# 避免 GBK 控制台编码错误
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def crop_solar_disk(data, crpix1, crpix2, cdelt1, rsun_obs):
    """日面中心裁切正方形；CRPIX 1->0-indexed 减 1。"""
    ny, nx = data.shape
    cx = round(crpix1 - 1.0)
    cy = round(crpix2 - 1.0)
    half = round(rsun_obs / cdelt1)
    x0, x1 = cx - half, cx + half
    y0, y1 = cy - half, cy + half
    crop_len = 2 * half
    if 0 <= x0 and 0 <= y0 and x1 <= nx and y1 <= ny:
        cropped = data[y0:y1, x0:x1].copy()
    else:
        cropped = np.full((crop_len, crop_len), np.nan, dtype=data.dtype)
        sx0, sx1 = max(x0, 0), min(x1, nx)
        sy0, sy1 = max(y0, 0), min(y1, ny)
        cropped[sy0 - y0:sy0 - y0 + (sy1 - sy0),
                sx0 - x0:sx0 - x0 + (sx1 - sx0)] = data[sy0:sy1, sx0:sx1]
    return cropped, x0, y0, crop_len


def resize_with_nan(data, target_size, min_valid_frac=0.5):
    """
    NaN 感知的块平均降采样（normalized convolution），保留 DN/s。

    原理：
      cv2.resize 是线性算子，故
          resize(data * w) / resize(w),   w = 1(有限) / 0(NaN)
      恰好等于「盒内有效像素的加权平均」，从而
        - 日盘外 NaN 不会以 0.0 参与插值而**伪造出暗点**；
        - 分母 w 同时给出盒内有效像素占比，用于决定输出是否有效。

    注意（历史 bug）：旧实现用 np.nan_to_num(data, nan=0.0) 把 NaN 当亮度 0
      输入 INTER_LINEAR，且仅在 nan_ratio>0.5 时才置 NaN，导致 NaN/有效
      过渡带（有效占比 0.2~0.5）的像素被压暗至 ΔI<-0.15，在日面边缘
      伪造出大量单像素"黑子"。同时旧实现用 INTER_LINEAR 做 7.3× 下采样，
      并非真正块平均（信息抽样不足）。此处改用 INTER_AREA（按面积精确
      加权平均），并对权重做归一化。
    """
    arr = np.asarray(data, dtype=np.float32)
    finite = np.isfinite(arr).astype(np.float32)
    vals = np.where(finite > 0, arr, 0.0).astype(np.float32)

    # INTER_AREA：降采样时按面积重叠精确做盒平均（对非整数比例同样正确）
    num = cv2.resize(vals, (target_size, target_size),
                     interpolation=cv2.INTER_AREA)
    den = cv2.resize(finite, (target_size, target_size),
                     interpolation=cv2.INTER_AREA)

    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    # 有效像素占比不足的格点标记为无效（NaN）
    out = np.where(den >= min_valid_frac, out, np.nan)
    return out.astype(np.float32)


def main():
    print("=" * 80)
    print(f"步骤③：空间降分辨率 4096→{C.TARGET_SIZE}（方案 A，保留 DN/s）")
    print("=" * 80)
    os.makedirs(C.P4, exist_ok=True)
    for sp in (C.SPLIT_TRAIN, C.SPLIT_VALID):
        os.makedirs(os.path.join(C.P4, sp), exist_ok=True)

    valid = pd.read_csv(os.path.join(C.P2, "valid_files.csv"))
    print(f"合格帧数: {len(valid)}")

    records, errors = [], []
    for idx in tqdm(range(len(valid)), desc="降分辨率", ncols=80):
        row = valid.iloc[idx]
        split = row["split"]
        src = row["filepath"]                 # 03_preprocessed_fits 下
        stem = os.path.splitext(row["filename"])[0]
        if not os.path.exists(src):
            errors.append(f"文件不存在: {src}")
            continue
        try:
            with fits.open(src, memmap=False) as hdul:
                ext = hdul[1] if len(hdul) > 1 else hdul[0]
                data = ext.data.astype(np.float32)
        except Exception as e:
            errors.append(f"读取失败 {stem}: {e}")
            continue
        cr, cd, cdl, rs = (float(row[k]) for k in ["CRPIX1", "CRPIX2", "CDELT1", "RSUN_OBS"])
        cropped, x0, y0, cs = crop_solar_disk(data, cr, cd, cdl, rs)
        resized = resize_with_nan(cropped, C.TARGET_SIZE)

        # 保存 DN/s 图 + mask
        np.save(os.path.join(C.P4, split, f"{stem}.npy"), resized)
        np.save(os.path.join(C.P4, split, f"{stem}_mask.npy"), np.isnan(resized))

        # 缩放后的几何（黑子识别坐标转换用）：
        #   CRPIX 按 (x0,y0) 相对中心缩放到 512；CDELT 按 crop_len/512 放大
        crop_len = cs
        scale = C.TARGET_SIZE / crop_len
        cdelt_new = cdl / scale                     # CDELT 角秒/像素（放大）
        # 中心在裁剪图中位置 (crop_len/2, crop_len/2)，映射到 512 像素坐标（0-indexed）
        cxr = crop_len / 2.0 * scale                # 缩减后的中心像素 x
        cyr = crop_len / 2.0 * scale
        crpix1_new = cxr + 1.0                      # CRPIX（1-indexed）
        crpix2_new = cyr + 1.0
        # RSUN_OBS 必须保持"角秒"物理量（disk_geometry 用它算物理日面面积与 rho）
        rsun_new = rs
        records.append({
            "T_REC": row["T_REC"], "split": split, "filename": row["filename"],
            "stem": stem,
            "CRPIX1": crpix1_new, "CRPIX2": crpix2_new,
            "CDELT1": cdelt_new, "RSUN_OBS": rsun_new,
            "crop_x0": x0, "crop_y0": y0, "crop_len": crop_len,
            "scale": scale,
            "processed_path": f"{split}/{stem}.npy",
            "mask_path": f"{split}/{stem}_mask.npy",
        })

    meta_df = pd.DataFrame(records)
    meta_df.to_csv(os.path.join(C.P4, "metadata.csv"), index=False, encoding="utf-8-sig")
    print(f"\n✓ 完成 {len(records)} 帧，失败 {len(errors)}")
    if errors[:5]:
        print("前 5 个错误：", errors[:5])


if __name__ == "__main__":
    main()
