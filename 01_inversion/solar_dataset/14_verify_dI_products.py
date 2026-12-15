# -*- coding: utf-8 -*-
"""
验证修复后的 05_delta_intensity 产物
======================================
新旧 dI 图对比：边缘是否仍有伪暗点。
dI 图与 512 图是两条独立流水线（dI 在 4096 上算中位数后缩放），
若只修了 02_downsample 而漏修 03_delta_intensity_tsi 的副本，
dI 图仍会带伪影 —— 本脚本专门检查这一点。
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

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    spot_mod._patch_detect()
    valid = pd.read_csv(os.path.join(C.P2, "valid_files.csv")).set_index("filename")
    lowres = pd.read_csv(os.path.join(C.P4, "metadata.csv")).set_index("stem").to_dict("index")
    cfg = spot_mod._Config()

    print("=" * 94)
    print("验证修复后的 dI 产物（05_delta_intensity）")
    print("=" * 94)
    keys = ["20190715", "20190615", "20200115", "20140101", "20230501", "20240101"]
    print(f"\n{'日期':>10} {'dI NaN%':>9} {'rho环':>12} {'中位':>9} {'p1':>9} "
          f"{'min':>9} {'<-0.15像素':>10} {'<-0.30像素':>10}")
    print("-" * 94)
    for k in keys:
        matches = [x for x in valid.index if k in x]
        if not matches:
            continue
        fn = matches[0]
        row = valid.loc[fn]
        stem = os.path.splitext(fn)[0]
        split = row["split"]
        p = os.path.join(C.P5, split, f"{stem}_dI.npy")
        if not os.path.exists(p):
            print(f"{k:>10}  dI 文件缺失")
            continue
        dI = np.load(p).astype(np.float32)
        hdr = spot_mod._build_geom_header(lowres[stem], row["T_REC"])
        ny, nx = dI.shape
        rho = coordinate.normalized_radius(hdr, ny, nx)
        on_disk = coordinate.disk_mask(hdr, ny, nx, data=dI)

        first = True
        for lo, hi in [(0.0, 0.5), (0.90, 0.99), (0.99, 1.01)]:
            m = on_disk & (rho >= lo) & (rho < hi)
            if m.sum() < 10:
                continue
            v = dI[m]
            n15 = int((v < C.PENUMBRA_DELTA).sum())
            n30 = int((v < C.UMBRA_DELTA).sum())
            tag = row["T_REC"][:10] if first else ""
            nanpct = f"{100*np.isnan(dI).mean():.1f}" if first else ""
            print(f"{tag:>10} {nanpct:>9} [{lo:.2f},{hi:.2f}) {np.median(v):>9.4f} "
                  f"{np.percentile(v,1):>9.4f} {v.min():>9.4f} {n15:>10d} {n30:>10d}")
            first = False
        print("-" * 94)

    print("\n【判读】最外环 rho∈[0.99,1.01) 的 min 应 > -0.15；")
    print("        极小年该环中 <-0.15 的像素数应为 0（伪影已清除）。")


if __name__ == "__main__":
    main()
