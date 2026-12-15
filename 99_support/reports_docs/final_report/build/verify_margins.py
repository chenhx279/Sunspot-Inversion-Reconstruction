# -*- coding: utf-8 -*-
"""Check that no text/image block exceeds the text area of the page."""
import glob
import os
import sys

import pymupdf

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pdf = sorted(glob.glob(os.path.join(ROOT, "*.pdf")), key=lambda x: len(x))[0]
d = pymupdf.open(pdf)

CM = 72 / 2.54
L, R = 3.175 * CM, 21.59 * CM - 3.175 * CM
T, B = 2.54 * CM, 27.94 * CM - 2.54 * CM
print(f"text area x:[{L:.1f},{R:.1f}] y:[{T:.1f},{B:.1f}]  page={d[0].rect}")

bad = 0
for i in range(len(d)):
    for b in d[i].get_text("blocks"):
        x0, y0, x1, y1 = b[:4]
        txt = (b[4] or "").strip().replace("\n", " ")[:36]
        if y0 > B - 2:   # footer, skip
            continue
        if x1 > R + 6 or x0 < L - 6 or y1 > B + 6 or y0 < T - 6:
            bad += 1
            print(f"  p{i+1} box=({x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f}) {txt}")
    for im in d[i].get_image_info():
        x0, y0, x1, y1 = im["bbox"]
        if x1 > R + 2 or x0 < L - 2:
            bad += 1
            print(f"  p{i+1} IMAGE bbox=({x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f})")
print("out-of-margin blocks:", bad)
