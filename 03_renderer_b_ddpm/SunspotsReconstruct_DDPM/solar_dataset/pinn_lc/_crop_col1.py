# -*- coding: utf-8 -*-
"""临时：裁出 gallery 左列，便于查看 col① 的渲染效果。"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

_HERE = os.path.dirname(os.path.abspath(__file__))
p = os.path.join(_HERE, "out", "fig_gallery.png")
img = mpimg.imread(p)
H, W = img.shape[:2]
print("gallery size:", W, H)
# 左列（col①）大致占 0~30% 宽；取前 4 行
crop = img[0:int(H*0.42), 0:int(W*0.315)]
out = os.path.join(_HERE, "out", "_gallery_col1_crop.png")
plt.imsave(out, crop)
print("saved:", out, crop.shape)
