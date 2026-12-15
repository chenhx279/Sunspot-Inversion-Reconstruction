# -*- coding: utf-8 -*-
"""
验证修复后的 512 图：边缘伪暗点是否已根除
============================================
直接检查 04_lowres_images 中新生成的 512 图：
  1. 各 rho 环的亮度分位数（伪影会表现为 rho 接近 1 处 min 突然掉到 ~0.33）
  2. 用相同阈值做检测，统计 rho>0.9 的检出数
  3. 与旧产物对比（若旧图已备份）
"""
import os
import sys
import numpy as np
import pandas as pd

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
    cfg = spot_mod._Config()

    print("=" * 92)
    print("验证修复后的 512 图：边缘伪暗点是否根除")
    print("=" * 92)

    # 覆盖活动极小/极大年 + 之前伪影最严重的日期
    keys = ["20190715", "20190615", "20190815", "20200115",
            "20140101", "20230501", "20240101"]
    print(f"\n{'日期':>10} {'512 NaN%':>9} {'rho环':>12} {'中位':>8} {'p1':>8} "
          f"{'min':>8} {'<-0.15像素':>10} {'检出px':>8} {'检出rho中位':>11}")
    print("-" * 100)
    for k in keys:
        matches = [x for x in valid.index if k in x]
        if not matches:
            continue
        fn = matches[0]
        row = valid.loc[fn]
        stem = os.path.splitext(fn)[0]
        img = np.load(os.path.join(C.P4, row["split"], f"{stem}.npy")).astype(np.float32)
        hdr = spot_mod._build_geom_header(lowres[stem], row["T_REC"])
        rho = coordinate.normalized_radius(hdr, *img.shape)
        on_disk = coordinate.disk_mask(hdr, *img.shape, data=img)
        i0 = float(np.nanmedian(img[on_disk]))
        dI = img - i0
        seg = sunspot_detect.detect(hdr, img, cfg)
        npx = int(seg["spot"].sum())
        rmed = (f"{np.median(rho[seg['spot']]):.4f}" if npx else "—")

        first = True
        for lo, hi in [(0.0, 0.5), (0.90, 0.99), (0.99, 1.01)]:
            m = on_disk & (rho >= lo) & (rho < hi)
            if m.sum() < 10:
                continue
            v = dI[m]
            nbad = int((v < C.PENUMBRA_DELTA).sum())
            tag = row["T_REC"][:10] if first else ""
            nanpct = f"{100*np.isnan(img).mean():.1f}" if first else ""
            npxs = f"{npx}" if first else ""
            print(f"{tag:>10} {nanpct:>9} [{lo:.2f},{hi:.2f}) {np.median(v):>8.4f} "
                  f"{np.percentile(v,1):>8.4f} {v.min():>8.4f} {nbad:>10d} {npxs:>8} {rmed:>11}")
            first = False
        print("-" * 100)

    print("\n【判读】修复后应满足：")
    print("  · rho∈[0.99,1.01) 环的 min 应 ≥ -0.15（不再有伪暗点），或极少数样本")
    print("  · 检出像素的 rho 中位应显著 < 0.99（真实黑子多在中日面附近）")
    print("  · 活动极小年（2019/2020）检出应接近 0，活动极大年应有检出")


if __name__ == "__main__":
    main()
