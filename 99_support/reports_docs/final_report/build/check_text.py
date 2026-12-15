# -*- coding: utf-8 -*-
"""Spot-check specific passages in the exported PDF."""
import glob
import os
import sys

import pymupdf

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pdf = sorted(glob.glob(os.path.join(ROOT, "*.pdf")), key=lambda x: len(x))[0]
d = pymupdf.open(pdf)
print("pages:", len(d))

for i in range(len(d)):
    t = d[i].get_text()
    if "参考文献" in t and "[1]" in t:
        print(f"--- refs start p{i+1} ---")
        print(t[t.index("参考文献"):t.index("参考文献") + 520])
        break

for i in range(len(d)):
    t = d[i].get_text()
    if "以下命令均在项目根目录下执行" in t:
        k = t.index("以下命令均在项目根目录下执行")
        print(f"--- code intro p{i+1} ---")
        print(t[k:k + 160])
        break

# also check the appendix B code block page
for i in range(len(d)):
    t = d[i].get_text()
    if "解释器：" in t:
        k = t.index("解释器：")
        print(f"--- appendix B p{i+1} ---")
        print(t[k:k + 220])
        break
