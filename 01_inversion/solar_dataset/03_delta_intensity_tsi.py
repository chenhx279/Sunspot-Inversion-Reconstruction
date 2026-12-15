# -*- coding: utf-8 -*-
"""
步骤③：宁静区基准 I0 + 差值 ΔI + TSI 光变序列
====================================================
步骤③：逐帧以"像素中位数法"求宁静基准 I0（DN/s），再算 ΔI = I − I0。
  输出 05_delta_intensity/{train|validate}/{stem}_dI.npy (512×512, DN/s, 不归一化)
       + {stem}_quiet.npy (每帧标量 I0, DN/s)
  同时：全盘积分 TSI（对清洗后 4096 做 nansum × 日地距离修正），逐段 z-score。
  输出 07_tsi_sequences/tsi_sequences.npz

要点：ΔI 保持物理量（不归一化）；在 4096 上计算中位数与差值，
再裁切+缩放（不归一化）到 512，以保证物理量一致。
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

AU = 1.495978707e11   # 米


# ---------------------------------------------------------------------
# 裁切/缩放工具（不归一化，保留 DN/s）
# ---------------------------------------------------------------------
def crop_solar_disk(data, crpix1, crpix2, cdelt1, rsun_obs):
    ny, nx = data.shape
    cx, cy = round(crpix1 - 1.0), round(crpix2 - 1.0)
    half = round(rsun_obs / cdelt1)
    x0, x1, y0, y1 = cx - half, cx + half, cy - half, cy + half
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

    历史 bug（已在 02_downsample.py 同步修复）：
      旧实现 np.nan_to_num(data, nan=0.0) 把 NaN 当亮度 0 送入 INTER_LINEAR，
      且仅在 nan_ratio>0.5 时才置 NaN，于是 NaN/有效过渡带（有效占比
      0.2~0.5）的像素被压暗至 ΔI < -0.15，在日面边缘伪造出大量单像素
      "黑子"（实测 rho∈[0.997,1.000]，100% 为 1~2 px）。

    正确做法：cv2.resize 是线性算子，故
        resize(data*w) / resize(w),  w = 1(有限)/0(NaN)
      即盒内有效像素的加权平均，NaN 不参与插值。INTER_AREA 在非整数
      比例（crop_len=3746 → 512，scale≈7.32）下也按面积精确加权。
    """
    arr = np.asarray(data, dtype=np.float32)
    finite = np.isfinite(arr).astype(np.float32)
    vals = np.where(finite > 0, arr, 0.0).astype(np.float32)

    num = cv2.resize(vals, (target_size, target_size),
                     interpolation=cv2.INTER_AREA)
    den = cv2.resize(finite, (target_size, target_size),
                     interpolation=cv2.INTER_AREA)

    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out = np.where(den >= min_valid_frac, out, np.nan)
    return out.astype(np.float32)


def quiet_level(data):
    """像素中位数宁静基准 I0（对日面内有限值）。"""
    vals = data[np.isfinite(data)]
    if vals.size == 0:
        return np.nan
    return float(np.nanmedian(vals))


def main():
    print("=" * 80)
    print("步骤④⑥：宁静基准 I0 + 差值 ΔI + TSI 光变序列")
    print("=" * 80)
    for d in (C.P5, C.P7):
        os.makedirs(d, exist_ok=True)
    for sp in (C.SPLIT_TRAIN, C.SPLIT_VALID):
        os.makedirs(os.path.join(C.P5, sp), exist_ok=True)

    valid = pd.read_csv(os.path.join(C.P2, "valid_files.csv"))
    print(f"合格帧数: {len(valid)}")

    # 按 split 分组累计（TSI 序列按段 z-score）
    tsi = {C.SPLIT_TRAIN: {"T_REC": [], "F_raw": []},
           C.SPLIT_VALID: {"T_REC": [], "F_raw": []}}

    dI_records, errors = [], []
    for idx in tqdm(range(len(valid)), desc="计算 ΔI / TSI", ncols=80):
        row = valid.iloc[idx]
        split = row["split"]
        stem = os.path.splitext(row["filename"])[0]
        src = row["filepath"]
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

        # ---- ④ 宁静基准（4096 全图，中位数）----
        i0 = quiet_level(data)
        dI = data - i0
        # 裁切 + 缩放（不归一化，保留物理量）
        cr, cd, cdl, rs = (float(row[k]) for k in ["CRPIX1", "CRPIX2", "CDELT1", "RSUN_OBS"])
        cropped, _, _, _ = crop_solar_disk(dI, cr, cd, cdl, rs)
        dI_resized = resize_with_nan(cropped, C.TARGET_SIZE)

        np.save(os.path.join(C.P5, split, f"{stem}_dI.npy"), dI_resized)
        np.save(os.path.join(C.P5, split, f"{stem}_quiet.npy"), np.array(i0, dtype=np.float32))
        dI_records.append({"T_REC": row["T_REC"], "split": split,
                           "filename": row["filename"], "I0": i0,
                           "dI_min": float(np.nanmin(dI_resized)),
                           "dI_max": float(np.nanmax(dI_resized))})

        # ---- ⑥ TSI：全盘积分（4096，已清洗，日面内外 NaN）----
        dsun = float(row["DSUN_OBS"])
        factor = (dsun / AU) ** 2                     # 日地距离修正
        F_raw = np.nansum(data, dtype=np.float64) * factor
        tsi[split]["T_REC"].append(row["T_REC"])
        tsi[split]["F_raw"].append(F_raw)

    # 保存 ΔI 元数据
    dI_meta = pd.DataFrame(dI_records)
    dI_meta.to_csv(os.path.join(C.P5, "dI_metadata.csv"), index=False, encoding="utf-8-sig")

    # ---- ⑥ TSI 归一化（逐段 z-score）----
    out = {}
    for split, d in tsi.items():
        t_rec = np.array(d["T_REC"], dtype=object)
        f_raw = np.array(d["F_raw"], dtype=np.float64)
        mean, std = f_raw.mean(), f_raw.std(ddof=0)
        f_norm = (f_raw - mean) / std if std > 0 else f_raw * 0.0
        out[f"{split}_T_REC"] = t_rec
        out[f"{split}_F_raw"] = f_raw
        out[f"{split}_F_norm"] = f_norm
        print(f"  [{split}] n={len(f_raw)}, F_mean={mean:.4e}, F_std={std:.4e}")
    np.savez(os.path.join(C.P7, "tsi_sequences.npz"), **out)
    print(f"\n✓ ΔI 完成 {len(dI_records)} 帧，失败 {len(errors)}")
    print(f"✓ TSI -> {C.P7}/tsi_sequences.npz")


if __name__ == "__main__":
    main()
