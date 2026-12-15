# -*- coding: utf-8 -*-
"""临时探针：确认各来源图像的归一化状态与数值量级。"""
import os
import sys
import glob
import numpy as np
import pandas as pd
from astropy.io import fits

sys.path.insert(0, r"f:\project_2026\solar_dataset")
import config_dataset as C

def stat(tag, a):
    a = np.asarray(a, dtype=np.float64)
    fin = a[np.isfinite(a)]
    if fin.size == 0:
        print(f"  {tag:34s} 全 NaN")
        return
    print(f"  {tag:34s} shape={a.shape} fin%={100*fin.size/a.size:6.2f} "
          f"min={np.min(fin):.5f} p10={np.percentile(fin,10):.5f} "
          f"med={np.median(fin):.5f} p90={np.percentile(fin,90):.5f} "
          f"max={np.max(fin):.5f}")

print("="*100)
print("[A] solar_dataset/processed/04_lowres_images  (PINN gallery 现用)")
m4 = pd.read_csv(os.path.join(C.P4, "metadata.csv"))
row4 = m4[m4["T_REC"].astype(str).str.contains("20140101")].head(1)
if len(row4):
    r = row4.iloc[0]
    stat("04_lowres 512", np.load(os.path.join(C.P4, r["processed_path"])))

print("\n[B] solar_dataset/processed/03_preprocessed_fits  (4096 清洗后)")
p3 = glob.glob(os.path.join(C.P3, "**", "*20140101*continuum.fits"), recursive=True)
print("  03 candidates:", len(p3))
if p3:
    with fits.open(p3[0], memmap=False) as h:
        d = h[1].data.astype(np.float32)
        stat("03_preprocessed 4096", d)
        for k in ("BUNIT","BZERO","BSCALE","EXPTIME","DATAMIN","DATAMAX"):
            print(f"      HDU1 {k} = {h[1].header.get(k)}")

print("\n[C] solar_dataset/1_RawData  (原始 FITS)")
p1 = glob.glob(os.path.join(C.RAW_DIR, "**", "*20140101*continuum.fits"), recursive=True)
print("  raw candidates:", len(p1))
if p1:
    with fits.open(p1[0], memmap=False) as h:
        for i, hd in enumerate(h):
            if hd.data is None:
                continue
            stat(f"raw HDU{i}", hd.data)
            for k in ("BUNIT","BZERO","BSCALE","EXPTIME","DATAMIN","DATAMAX"):
                v = hd.header.get(k)
                if v is not None:
                    print(f"      HDU{i} {k} = {v}")

print("\n[D] solar_lightcurve_dataset_2/05_preprocessed_image  (归一化到[0,1])")
BASE2 = r"f:\project_2026\solar_lightcurve_dataset_2"
m5 = os.path.join(BASE2, "05_preprocessed_image", "metadata.csv")
if os.path.exists(m5):
    m5d = pd.read_csv(m5)
    print("  cols:", list(m5d.columns))
    sub = m5d[m5d.astype(str).apply(lambda s: s.str.contains("2014").any(), axis=1)].head(1)
    if not len(sub):
        sub = m5d.head(1)
    r5 = sub.iloc[0]
    cand = [c for c in ("processed_path","image_path","path","filename","stem") if c in m5d.columns]
    print("  path cols:", cand)
    for c in cand:
        pth = os.path.join(BASE2, "05_preprocessed_image", str(r5[c]))
        if os.path.exists(pth):
            try:
                stat("05_preprocessed npy", np.load(pth))
            except Exception as e:
                print("     load err:", e)
            break

sys.path.insert(0, r"f:\project_2026\solar_lightcurve_dataset_2")
print("\n[E] solar_lightcurve_dataset_2/03_preprocessed_fits (4096, 归一化前)")
p32 = glob.glob(os.path.join(BASE2, "03_preprocessed_fits", "**", "*.fits"), recursive=True)
print("  candidates:", len(p32))
if p32:
    with fits.open(p32[0], memmap=False) as h:
        stat("03_preprocessed_2 4096", h[1].data.astype(np.float32))
        for k in ("BUNIT","BZERO","BSCALE","EXPTIME"):
            print(f"      HDU1 {k} = {h[1].header.get(k)}")
print("="*100)
