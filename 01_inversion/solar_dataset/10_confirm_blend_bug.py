# -*- coding: utf-8 -*-
"""
确认根因：resize_with_nan 的 NaN 零填充 + cv2.resize 混叠
==========================================================
假设：cv2.resize(INTER_LINEAR) 在做 8× 下采样时并不做块平均，
只对映射点附近 2×2 做双线性插值。由于 NaN 被 np.nan_to_num 填成 0.0，
凡是插值窗口跨越「NaN/有效」边界的块，结果会被 0.0 污染而**异常变暗**，
形成 rho≈1 处的一条伪黑环。nan_ratio>0.5 的阈值只拦住了 NaN 占多数的块。

检验：对 rho>0.99 的每个 512 像素，用原始 4096 数据算其对应块的
NaN 占比（按 cv2 的映射中心取 8×8），看「0 < nanfrac < 1」的像素
是否显著更暗。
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

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    valid = pd.read_csv(os.path.join(C.P2, "valid_files.csv")).set_index("filename")
    lowres = pd.read_csv(os.path.join(C.P4, "metadata.csv")).set_index("stem").to_dict("index")

    row = valid[valid.index.str.contains("20190715")].iloc[0]
    fn = valid[valid.index.str.contains("20190715")].index[0]
    stem = os.path.splitext(fn)[0]
    split = row["split"]

    d512 = np.load(os.path.join(C.P4, split, f"{stem}.npy")).astype(np.float32)
    mask512 = np.load(os.path.join(C.P4, split, f"{stem}_mask.npy"))

    # 读 P3 清洗后 FITS（step ② 的产物，NaN 已置入）
    import glob
    cand = glob.glob(os.path.join(C.P3, split, f"{stem}*.fits"))
    print(f"P3 清洗图: {cand}")
    with fits.open(cand[0], memmap=False) as hdul:
        ext = hdul[1] if len(hdul) > 1 else hdul[0]
        raw = ext.data.astype(np.float32)

    print("=" * 84)
    print("确认根因：NaN 零填充 + cv2.resize 双线性下采样混叠")
    print("=" * 84)
    print(f"原始 {raw.shape}: 有限值 {np.isfinite(raw).mean():.4f}, "
          f"NaN {np.isnan(raw).mean():.4f}")
    print(f"512 图: NaN {np.isnan(d512).mean():.4f}, _mask 中 NaN {mask512.mean():.4f}")
    print(f"512 图在 _mask 为 True 处的值 NaN? {np.isnan(d512[mask512]).all()}")

    hdr = spot_mod._build_geom_header(lowres[stem], row["T_REC"])
    rho = coordinate.normalized_radius(hdr, *d512.shape)

    k = 8
    ny, nx = d512.shape
    # 每个 512 像素对应 4096 块（cv2 映射中心近似 -> 取 k×k 块）
    blk_nan = np.zeros((ny, nx), np.float32)
    blk_mean = np.full((ny, nx), np.nan, np.float32)
    for y in range(ny):
        for x in range(nx):
            b = raw[y * k:(y + 1) * k, x * k:(x + 1) * k]
            if b.size == 0:
                continue
            blk_nan[y, x] = (~np.isfinite(b)).mean()
            f = b[np.isfinite(b)]
            if f.size:
                blk_mean[y, x] = f.mean()

    print("\n[1] 512 值 vs 原始块 NaN 占比（只看 rho>0.99 的环）")
    m = rho > 0.99
    print(f"  rho>0.99 像素数 = {m.sum()}")
    print(f"  {'原始块NaN占比':>14} {'像素数':>7} {'512中位':>9} {'512 p1':>9} "
          f"{'原始块有限均值中位':>18}")
    print("  " + "-" * 66)
    for lo, hi in [(0.0, 0.001), (0.001, 0.25), (0.25, 0.5), (0.5, 0.75),
                   (0.75, 0.999), (0.999, 1.001)]:
        sel = m & (blk_nan >= lo) & (blk_nan < hi)
        if sel.sum() == 0:
            continue
        v = d512[sel]
        bm = blk_mean[sel]
        print(f"  [{lo:.3f},{hi:.3f}) {sel.sum():>7d} {np.nanmedian(v):>9.4f} "
              f"{np.nanpercentile(v,1):>9.4f} {np.nanmedian(bm):>18.4f}")

    print("\n[2] 决定性对照：512 值 与 原始块有限均值 的一致性")
    print("    若两者应一致但 512 明显更暗 → 0.0 填充污染")
    sel = m & (blk_nan > 0.05) & (blk_nan < 0.95) & np.isfinite(blk_mean)
    if sel.sum():
        d = d512[sel] - blk_mean[sel]
        print(f"    混合块 (0.05<nanfrac<0.95): n={sel.sum()}")
        print(f"      512值 - 原始块有限均值: 中位={np.nanmedian(d):+.4f} "
              f"p10={np.nanpercentile(d,10):+.4f} p90={np.nanpercentile(d,90):+.4f}")
        print(f"      512 值 < -0.15 的像素数 = {int((d512[sel] < 1.0-0.15).sum())}")
    sel2 = m & (blk_nan <= 0.001) & np.isfinite(blk_mean)
    if sel2.sum():
        d2 = d512[sel2] - blk_mean[sel2]
        print(f"    纯有效块 (nanfrac≈0): n={sel2.sum()}")
        print(f"      512值 - 原始块有限均值: 中位={np.nanmedian(d2):+.4f} "
              f"p10={np.nanpercentile(d2,10):+.4f}")

    print("\n[3] 结论性检查：伪黑环是否恰好位于 NaN/有效过渡带")
    dark = m & (d512 < 0.85)
    print(f"    rho>0.99 且 512值<0.85 的像素数 = {dark.sum()}")
    if dark.sum():
        bn = blk_nan[dark]
        print(f"    这些像素的原始块 NaN 占比: min={bn.min():.3f} "
              f"中位={np.median(bn):.3f} max={bn.max():.3f}")
        print(f"    其中 NaN 占比严格在 (0,1) 之间的比例 = "
              f"{100*((bn>0.001)&(bn<0.999)).mean():.1f}%")
        print(f"    其中 _mask 标记为 NaN 的比例 = {100*mask512[dark].mean():.1f}%")
        print("\n    → 若绝大多数落在 (0,1) 且几乎不被 _mask 标记，")
        print("      则确认为 cv2.resize 双线性下采样 + NaN 零填充的混叠伪影。")


if __name__ == "__main__":
    main()
