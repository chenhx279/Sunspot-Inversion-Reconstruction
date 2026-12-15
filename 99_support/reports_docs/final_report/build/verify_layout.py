# -*- coding: utf-8 -*-
"""Check TOC contents and figure/caption co-location."""
import glob
import os
import re
import sys

import pymupdf

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pdf = sorted(glob.glob(os.path.join(ROOT, "*.pdf")), key=lambda x: len(x))[0]
d = pymupdf.open(pdf)

print("== TOC pages ==")
for i in range(len(d)):
    t = d[i].get_text()
    if "录" in t and ("..." in t or "…" in t):
        print(f"p{i+1}: {t[:300].replace(chr(10), ' | ')}")
        break

print("\n== image pages and captions ==")
cap_re = re.compile(r"^(图)\s*[0-9]+[-–][0-9]+")
for i in range(len(d)):
    n_img = len(d[i].get_images())
    caps = [l.strip()[:30] for l in d[i].get_text().split("\n") if cap_re.match(l.strip())]
    if n_img or caps:
        print(f"p{i+1:02d} images={n_img} captions={len(caps)} {caps}")
