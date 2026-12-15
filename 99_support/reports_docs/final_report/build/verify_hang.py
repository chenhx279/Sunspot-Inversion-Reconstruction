# -*- coding: utf-8 -*-
"""Confirm that only hanging punctuation exceeds the right margin."""
import glob
import os
import sys

import pymupdf

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pdf = sorted(glob.glob(os.path.join(ROOT, "*.pdf")), key=lambda x: len(x))[0]
d = pymupdf.open(pdf)
CM = 72 / 2.54
R = 21.59 * CM - 3.175 * CM

over = []
for i in range(len(d)):
    for b in d[i].get_text("blocks"):
        x0, y0, x1, y1, txt = b[0], b[1], b[2], b[3], (b[4] or "")
        if y0 > 27.94 * CM - 2.54 * CM - 2:
            continue
        if x1 > R + 3:
            over.append((i + 1, round(x1, 1), txt.rstrip()[-4:].replace("\n", " ")))

print("blocks beyond right margin:", len(over))
import collections
c = collections.Counter(t[-1] for _, _, t in over if t)
print("last chars:", c.most_common())
for row in over[:6]:
    print("  ", row)
