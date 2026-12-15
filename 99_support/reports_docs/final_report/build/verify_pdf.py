# -*- coding: utf-8 -*-
"""Verify the exported PDF: captions, figure/table counts, TOC, page layout."""
import glob
import os
import re
import sys

import pymupdf

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
pdf = sorted(glob.glob(os.path.join(ROOT, "*.pdf")), key=lambda x: len(x))[0]
md = [x for x in glob.glob(os.path.join(ROOT, "*.md")) if not os.path.basename(x).startswith("_part")][0]

d = pymupdf.open(pdf)
print("PDF:", os.path.basename(pdf), "pages:", len(d))

cap_re = re.compile(r"^(图|表)\s*([0-9A-C]+[-–][0-9]+)")
caps = []
for i in range(len(d)):
    for ln in d[i].get_text().split("\n"):
        m = cap_re.match(ln.strip())
        if m:
            caps.append((i + 1, m.group(1), m.group(2), ln.strip()[:60]))

figs = [c for c in caps if c[1] == "图"]
tbls = [c for c in caps if c[1] == "表"]
print("figure captions:", len(figs), " table captions:", len(tbls))
for c in caps:
    print(f"  p{c[0]:02d} {c[1]}{c[2]}  {c[3][:44]}")

txt = open(md, encoding="utf-8").read()
print("md !FIG:", txt.count("!FIG "), " !TBL:", txt.count("!TBL "), " !EQ:", txt.count("!EQ "))
print("pipes left:", sum(1 for i in range(len(d)) for l in d[i].get_text().split("\n")
                         if l.strip().startswith("|")))
print("images embedded:", sum(len(d[i].get_images()) for i in range(len(d))))

# TOC check
toc_pages = [i + 1 for i in range(len(d)) if "目　　录" in d[i].get_text() or "目 录" in d[i].get_text()]
print("TOC start page:", toc_pages)

# empty pages / very short pages
for i in range(len(d)):
    n = len(d[i].get_text().strip())
    if n < 150:
        print(f"  SHORT page {i+1}: {n} chars")
