# -*- coding: utf-8 -*-
"""Update fields/TOC and export every report DOCX to PDF via Word COM."""
import os
import sys

import win32com.client as win32

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TARGETS = sys.argv[1:] or [
    "20260138_从太阳到恒星_结题报告.docx",
    "20260138_从太阳到恒星_结题报告_附录与扩展.docx",
]

word = win32.DispatchEx("Word.Application")
word.Visible = False
word.DisplayAlerts = 0
try:
    for name in TARGETS:
        src = os.path.join(ROOT, name)
        dst = os.path.splitext(src)[0] + ".pdf"
        if not os.path.exists(src):
            print("missing", src)
            continue
        doc = word.Documents.Open(src, ReadOnly=False, AddToRecentFiles=False)
        doc.Fields.Update()
        for story in doc.StoryRanges:
            story.Fields.Update()
        try:
            for toc in doc.TablesOfContents:
                toc.Update()
        except Exception:
            pass
        doc.Repaginate()
        pages = doc.ComputeStatistics(2)          # wdStatisticPages
        doc.Save()
        doc.ExportAsFixedFormat(dst, 17)          # wdExportFormatPDF
        doc.Close(SaveChanges=0)
        print("%-64s %3d pages -> %s" % (name, pages, os.path.basename(dst)))
finally:
    word.Quit()
