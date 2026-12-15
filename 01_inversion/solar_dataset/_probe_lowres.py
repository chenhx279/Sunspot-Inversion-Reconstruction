# -*- coding: utf-8 -*-
"""确认 04_lowres_images 是否已归一化 [0,1] 或仍是 DN/s(~1.0)。"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, r"f:\project_2026\solar_dataset")
import config_dataset as C

m = pd.read_csv(os.path.join(C.P4, "metadata.csv"))
print("rows:", len(m), "splits:", m["split"].value_counts().to_dict())
# 取 2019 年的若干帧
sub = m[m["T_REC"].astype(str).str.contains("20190601")].head(3)
if not len(sub):
    sub = m.head(3)
for _, r in sub.iterrows():
    p = os.path.join(C.P4, r["processed_path"])
    a = np.load(p).astype(np.float64)
    fin = a[np.isfinite(a)]
    print(f"{r['T_REC']}  {os.path.basename(p)}  fin%={100*fin.size/a.size:5.1f}  "
          f"min={fin.min():.4f} p10={np.percentile(fin,10):.4f} med={np.median(fin):.4f} "
          f"p90={np.percentile(fin,90):.4f} max={fin.max():.4f}")
