# -*- coding: utf-8 -*-
"""量化 col① 显示拉伸：为什么日面变成纯白、黑子变成纯黑。"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, r"f:\project_2026\solar_dataset")
import config_dataset as C

STRETCH = 0.32
m = pd.read_csv(os.path.join(C.P4, "metadata.csv"))

# 取 gallery 里几个已知 T_REC（含黑子/无黑子）
for trec in ["2019.06.01_00:00:00.000_TAI", "2014.01.01_00:00:00.000_TAI"]:
    sub = m[m["T_REC"].astype(str).str.contains(trec.split("_")[0])].head(1)
    if not len(sub):
        continue
    r = sub.iloc[0]
    img = np.load(os.path.join(C.P4, r["processed_path"])).astype(np.float64)
    disk = np.isfinite(img) & (img > 0.05)   # 排除 NaN / 日盘外
    v = img[disk]
    med = float(np.median(v))
    vmin, vmax = med - STRETCH, med
    white = 100 * np.mean(v >= vmax)
    black = 100 * np.mean(v <= vmin)
    gray  = 100 - white - black
    print("="*88)
    print(f"{r['T_REC']}   日面像素 {v.size}")
    print(f"  日面强度分布: p1={np.percentile(v,1):.3f} p10={np.percentile(v,10):.3f} "
          f"med={med:.4f} p90={np.percentile(v,90):.3f} p99={np.percentile(v,99):.3f}")
    print(f"  显示 vmin={vmin:.4f}  vmax={vmax:.4f}   (STRETCH={STRETCH})")
    print(f"  → 纯白(≥vmax) {white:5.2f}%   纯黑(≤vmin) {black:5.2f}%   灰阶 {gray:5.2f}%")
    # 宁静区（μ>0.9 近似）与黑子区
    quiet = v[(v > 0.98) & (v < 1.02)]
    print(f"  宁静光球(0.98~1.02) 占比 {100*quiet.size/v.size:5.1f}%  "
          f"其值域宽度仅 {np.percentile(v,99)-np.percentile(v,1):.4f}（对比显示带宽 {STRETCH}）")
