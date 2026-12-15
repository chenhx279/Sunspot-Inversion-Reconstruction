# -*- coding: utf-8 -*-
"""
决定性检验：边缘暗点是真实的，还是降采样/裁剪的假象？
========================================================
取活动低年帧，在原始 4096 图上定位 512 检出位置对应的原始块，
比较：原始块均值 vs 512 值；并检查原始块内 NaN 占比。

判据：
  - 若原始块均值 ≈ 1.0 而 512 值 ≈ 0.5  → 降采样假象（NaN 混入）
  - 若原始块本身就 ≈ 0.5               → HMI 产品在日面边缘的真实（但非黑子）特征
"""
import os
import sys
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

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    spot_mod._patch_detect()
    valid = pd.read_csv(os.path.join(C.P2, "valid_files.csv")).set_index("filename")
    lowres = pd.read_csv(os.path.join(C.P4, "metadata.csv")).set_index("stem").to_dict("index")

    class Cfg:
        MIN_SPOT_AREA_PX = C.MIN_SPOT_AREA_PX
        GROUP_GAP_PX = C.GROUP_GAP_PX
        MIN_GROUP_AREA_PX = C.MIN_GROUP_AREA_PX
        BACKGROUND_METHOD = C.BACKGROUND_METHOD
        UMBRA_DELTA = C.UMBRA_DELTA
        PENUMBRA_DELTA = C.PENUMBRA_DELTA
    cfg = Cfg()

    rows = valid[valid.index.str.contains("20190715")].head(1)
    if len(rows) == 0:
        rows = valid[valid.index.str.contains("2019")].head(1)

    for fn, row in rows.iterrows():
        stem = os.path.splitext(fn)[0]
        d512 = np.load(os.path.join(C.P4, row["split"], f"{stem}.npy")).astype(np.float32)
        hdr = spot_mod._build_geom_header(lowres[stem], row["T_REC"])
        seg = sunspot_detect.detect(hdr, d512, cfg)
        print("=" * 84)
        print(f"帧 {row['T_REC'][:10]}  512 检出像素数 = {int(seg['spot'].sum())}")
        print("=" * 84)

        with fits.open(rows.index[0] and valid.loc[fn, "filepath"], memmap=False) as hdul:
            ext = hdul[1] if len(hdul) > 1 else hdul[0]
            raw = ext.data.astype(np.float32)
        print(f"原始图 shape={raw.shape}  有限值占比={np.isfinite(raw).mean():.4f}  "
              f"min={np.nanmin(raw):.4f} max={np.nanmax(raw):.4f}")

        geo = lowres[stem]
        print("\n降采样几何(512):", {k: (round(float(geo[k]), 4) if k != 'stem' else geo[k])
                                 for k in ["CRPIX1", "CRPIX2", "CDELT1", "RSUN_OBS"]})

        # 512 图上检出的像素坐标
        ys, xs = np.where(seg["spot"])
        # 原始图几何：用 4096 原图头求日心与半径，再算缩放比
        k = 8
        print(f"\n{'512(x,y)':>14} {'512值':>8} {'块内NaN%':>9} {'块内NaN均值':>11} "
              f"{'原始块fin均值':>12} {'原始块min':>10}")
        print("-" * 74)
        for y, x in list(zip(ys, xs))[:12]:
            y0, y1 = y * k, (y + 1) * k
            x0, x1 = x * k, (x + 1) * k
            blk = raw[y0:y1, x0:x1]
            nanfrac = 100 * (~np.isfinite(blk)).mean()
            fin = blk[np.isfinite(blk)]
            blkmean = fin.mean() if fin.size else np.nan
            print(f"  ({x:>4},{y:>4}) {d512[y, x]:>8.4f} {nanfrac:>8.1f}% "
                  f"{(np.nanmean(blk) if fin.size else np.nan):>11.4f} "
                  f"{blkmean:>12.4f} {fin.min() if fin.size else np.nan:>10.4f}")

        # 关键对照：沿中线扫描，看 512 与原始径向剖面
        print("\n[对照] 沿水平中线 r/Rsun 剖面（512 值 vs 原始块均值）")
        cy5 = 256
        print(f"  {'x':>5} {'rho':>7} {'512值':>9} {'原始块fin均值':>13} {'块内NaN%':>9}")
        for x in [0, 1, 2, 3, 4, 5, 6, 8, 12, 20, 40]:
            blk = raw[cy5 * k:(cy5 + 1) * k, x * k:(x + 1) * k]
            fin = blk[np.isfinite(blk)]
            g = coordinate.disk_geometry(hdr)
            rho = abs(x - g["cx"]) * g["rho_per_px"]
            print(f"  {x:>5} {rho:>7.3f} {d512[cy5, x]:>9.4f} "
                  f"{(fin.mean() if fin.size else np.nan):>13.4f} "
                  f"{100*(~np.isfinite(blk)).mean():>8.1f}%")

        # 最外圈统计
        rho_map = coordinate.normalized_radius(hdr, *d512.shape)
        for lo, hi in [(0.98, 0.99), (0.99, 1.0), (0.995, 1.0)]:
            m = (rho_map >= lo) & (rho_map < hi)
            v = d512[m]
            print(f"\n512 图 rho∈[{lo},{hi}): n={m.sum():>5d} "
                  f"中位={np.nanmedian(v):.4f} p1={np.nanpercentile(v,1):.4f} "
                  f"min={np.nanmin(v):.4f}  <0.85的像素数={int((v<0.85).sum())}")


if __name__ == "__main__":
    main()
