# -*- coding: utf-8 -*-
"""
正确映射下的根因确认
======================
cv2.resize(INTER_LINEAR) 下采样映射: src = (dst+0.5)*scale - 0.5
其中 04_lowres_images 的输入是 crop_solar_disk 的产物（带偏移 x0,y0）。

对 512 图每个像素，取其映射点附近的原始块，统计 NaN 占比 nanfrac，
检查「0 < nanfrac < 0.5」的像素是否被系统性压暗 —— 这正是
resize_with_nan 中 np.nan_to_num(nan=0.0) 造成的亮度污染。
"""
import os
import sys
import glob
import numpy as np
import pandas as pd
from astropy.io import fits

sys.path.insert(0, r"f:\project_2026\solar_dataset")
sys.path.insert(0, r"f:\project_2026\recognition")
import config_dataset as C
import importlib
spot_mod = importlib.import_module("04_spot_truth")
import coordinate
import sunspot_detect
import importlib.util

# 直接载入 02_downsample 的函数（文件名以数字开头，需 spec 加载）
spec = importlib.util.spec_from_file_location(
    "ds", r"f:\project_2026\solar_dataset\02_downsample.py")
ds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ds)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    spot_mod._patch_detect()
    valid = pd.read_csv(os.path.join(C.P2, "valid_files.csv")).set_index("filename")
    lowres = pd.read_csv(os.path.join(C.P4, "metadata.csv")).set_index("stem").to_dict("index")

    key = [k for k in valid.index if "20190715" in k][0]
    row = valid.loc[key]
    stem = os.path.splitext(key)[0]
    split = row["split"]

    d512 = np.load(os.path.join(C.P4, split, f"{stem}.npy")).astype(np.float32)
    src = glob.glob(os.path.join(C.P3, split, f"{stem}*.fits"))[0]
    with fits.open(src, memmap=False) as hdul:
        ext = hdul[1] if len(hdul) > 1 else hdul[0]
        raw = ext.data.astype(np.float32)
        hdr0 = ext.header.copy()

    # 复现裁剪偏移
    cdelt_raw = abs(hdr0["CDELT1"])
    rsun_raw = float(hdr0["RSUN_OBS"])
    cropped, x0, y0, crop_len = ds.crop_solar_disk(
        raw, hdr0["CRPIX1"], hdr0["CRPIX2"], cdelt_raw, rsun_raw)
    scale = crop_len / float(C.TARGET_SIZE)
    print("=" * 86)
    print("根因确认：降采样时的 NaN 零填充亮度污染")
    print("=" * 86)
    print(f"原始 {raw.shape}  CDELT1={cdelt_raw:.6f}\"  RSUN_OBS={rsun_raw:.2f}\"")
    print(f"裁剪: 偏移=({x0},{y0})  边长={crop_len}  缩放 scale={scale:.4f}")
    print(f"裁剪图 NaN 占比={np.isnan(cropped).mean():.4f}   "
          f"512 图 NaN 占比={np.isnan(d512).mean():.4f}")

    hdr = spot_mod._build_geom_header(lowres[stem], row["T_REC"])
    rho = coordinate.normalized_radius(hdr, *d512.shape)
    g = coordinate.disk_geometry(hdr)
    print(f"512 几何: cx={g['cx']:.1f} cy={g['cy']:.1f} "
          f"R_px={1/g['rho_per_px']:.2f}  (disk 半径像素)")

    # ---- 对每个 512 像素算映射块 NaN 占比 ----
    ny, nx = d512.shape
    blk_nan = np.full((ny, nx), np.nan, np.float32)
    blk_mean = np.full((ny, nx), np.nan, np.float32)
    blk_n = max(2, int(round(scale)))
    for y in range(ny):
        sy = int(round((y + 0.5) * scale - 0.5))
        for x in range(nx):
            sx = int(round((x + 0.5) * scale - 0.5))
            b = cropped[sy - blk_n // 2:sy + blk_n // 2,
                        sx - blk_n // 2:sx + blk_n // 2]
            if b.size == 0:
                continue
            f = b[np.isfinite(b)]
            blk_nan[y, x] = 1.0 - f.size / b.size
            if f.size:
                blk_mean[y, x] = f.mean()

    # ---- [1] 按 nanfrac 分箱看 512 值 ----
    print("\n[1] 512 值 与 映射块 NaN 占比 的关系（全图）")
    print(f"  {'块NaN占比':>16} {'像素数':>8} {'512中位':>9} {'512 p5':>9} {'512 min':>9} "
          f"{'块有限均值中位':>15} {'512-块均值中位':>15}")
    print("  " + "-" * 92)
    for lo, hi in [(0.0, 0.02), (0.02, 0.15), (0.15, 0.3), (0.3, 0.45),
                   (0.45, 0.5), (0.5, 0.7), (0.7, 1.01)]:
        sel = np.isfinite(blk_nan) & (blk_nan >= lo) & (blk_nan < hi)
        if sel.sum() == 0:
            continue
        v, bm = d512[sel], blk_mean[sel]
        d = v - bm
        print(f"  [{lo:.2f},{hi:.2f}) {sel.sum():>8d} {np.nanmedian(v):>9.4f} "
              f"{np.nanpercentile(v,5):>9.4f} {np.nanmin(v):>9.4f} "
              f"{np.nanmedian(bm):>15.4f} {np.nanmedian(d):>+15.4f}")

    # ---- [2] 聚焦检出像素 ----
    cfg = spot_mod._Config()
    seg = sunspot_detect.detect(hdr, d512, cfg)
    ys, xs = np.where(seg["spot"])
    print(f"\n[2] 检出像素 n={len(ys)}  的映射块 NaN 占比")
    if len(ys):
        nf = blk_nan[ys, xs]
        print(f"  nanfrac: min={nf.min():.3f} 中位={np.median(nf):.3f} max={nf.max():.3f}")
        print(f"  落在 (0.02,0.5) 的比例 = {100*((nf>0.02)&(nf<0.5)).mean():.1f}%")
        print(f"  落在 (0.5,1.0] 的比例  = {100*(nf>0.5).mean():.1f}%")
        r = rho[ys, xs]
        print(f"  这些像素的 rho: min={r.min():.4f} 中位={np.median(r):.4f} max={r.max():.4f}")
        d = d512[ys, xs] - blk_mean[ys, xs]
        print(f"  512值 − 块有限均值: 中位={np.nanmedian(d):+.4f} "
              f"p10={np.nanpercentile(d,10):+.4f}")
        print("\n  逐像素（前 15 个）:")
        print(f"    {'(x,y)':>12} {'rho':>7} {'512值':>8} {'块均值':>8} {'差':>8} {'块NaN%':>8}")
        for k in range(min(15, len(ys))):
            print(f"    ({xs[k]:>4},{ys[k]:>4}) {rho[ys[k],xs[k]]:>7.4f} "
                  f"{d512[ys[k],xs[k]]:>8.4f} {blk_mean[ys[k],xs[k]]:>8.4f} "
                  f"{d512[ys[k],xs[k]]-blk_mean[ys[k],xs[k]]:>+8.4f} "
                  f"{100*blk_nan[ys[k],xs[k]]:>7.1f}%")

    # ---- [3] 假阳性直接检验：用块均值重做检测 ----
    print("\n[3] 把 512 值替换为「块有限均值」后重做检测（消除零填充污染）")
    clean = np.where(np.isnan(blk_mean), np.nan, blk_mean).astype(np.float32)
    seg2 = sunspot_detect.detect(hdr, clean, cfg)
    print(f"  原检测像素数 = {int(seg['spot'].sum())}")
    print(f"  修正后像素数 = {int(seg2['spot'].sum())}")
    ys2, xs2 = np.where(seg2["spot"])
    if len(ys2):
        print(f"  修正后 rho>0.95 的像素 = {int((rho[ys2,xs2]>0.95).sum())}")

    # ---- [4] rho 截断的效果 ----
    print("\n[4] 若对检测加 rho 上限（物理上 mu<0.3 即 rho>0.95 区域面积/位置不可靠）")
    print(f"  {'rho_max':>8} {'保留像素':>9} {'占总检出':>9} {'保留帧(仅此帧示意)':>18}")
    for rm in [1.0, 0.99, 0.98, 0.95, 0.90, 0.85]:
        keep = int((seg["spot"] & (rho < rm)).sum())
        tot = int(seg["spot"].sum())
        print(f"  {rm:>8.2f} {keep:>9d} {100*keep/tot:>8.1f}% "
              f"{'有检出' if keep > 0 else '无检出':>18}")


if __name__ == "__main__":
    main()
