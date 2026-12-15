# -*- coding: utf-8 -*-
"""对比几种显示拉伸，选出最贴近"真实图像"（不裁成纯白/纯黑）的方案。"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
_DS = _PARENT if os.path.isfile(os.path.join(_PARENT, "config_dataset.py")) \
    else os.path.join(_PARENT, "solar_dataset")
sys.path.insert(0, _DS)
import config_dataset as C
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

m = pd.read_csv(os.path.join(C.P4, "metadata.csv"))
# 找一个有明显黑子的帧
sub = m[m["T_REC"].astype(str).str.contains("2019.06")].head(1)
r = sub.iloc[0]
img = np.load(os.path.join(C.P4, r["processed_path"])).astype(np.float64)
disk = np.isfinite(img) & (img > 0.05)
v = img[disk]
med = float(np.median(v))
p1, p2, p98, p99, p998 = np.percentile(v, [1, 2, 98, 99, 99.8])

opts = [
    ("(a) 现用: med-0.32 ~ med",        dict(vmin=med-0.32, vmax=med)),
    ("(b) 日面 p1 ~ p99",                dict(vmin=p1, vmax=p99)),
    ("(c) 日面 p2 ~ p99.8",              dict(vmin=p2, vmax=p998)),
    ("(d) 固定 [0.0, 1.10] DN/s",        dict(vmin=0.0, vmax=1.10)),
    ("(e) 幂律 gamma=0.25 [min,max]",    dict(vmin=np.nanmin(v), vmax=np.nanmax(v), power=True)),
]

fig, axes = plt.subplots(1, len(opts), figsize=(3.1*len(opts), 3.4))
for ax, (name, kw) in zip(axes, opts):
    power = kw.pop("power", False)
    if power:
        norm = PowerNorm(gamma=0.25, vmin=kw["vmin"], vmax=kw["vmax"])
        ax.imshow(img, cmap="gray", norm=norm, interpolation="nearest")
    else:
        ax.imshow(img, cmap="gray", interpolation="nearest", **kw)
    ax.set_title(name, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle(f"显示拉伸对照  {r['T_REC'][:10]}   (p1={p1:.4f} p99={p99:.4f} med={med:.4f})", fontsize=10)
fig.tight_layout()
out = os.path.join(_HERE, "out", "_stretch_compare.png")
fig.savefig(out, dpi=110, bbox_inches="tight"); plt.close(fig)
print("saved:", out, os.path.getsize(out))
