# -*- coding: utf-8 -*-
"""Export report DOCX files to PDF with Word COM.

Documents are opened read-only so the export never fights another Word
instance that has the same file open, and the DOCX on disk is left untouched.
"""
import os
import sys

import win32com.client as win32

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = sys.argv[1:] or ["20260138_从太阳到恒星_结题报告.docx",
                         "20260138_从太阳到恒星_结题填报材料.docx"]

word = win32.DispatchEx("Word.Application")
word.Visible = False
word.DisplayAlerts = 0
try:
    for name in NAMES:
        src = os.path.join(ROOT, name)
        dst = os.path.splitext(src)[0] + ".pdf"
        if not os.path.exists(src):
            print("missing", src)
            continue
        doc = word.Documents.Open(src, ReadOnly=True, AddToRecentFiles=False)
        doc.Fields.Update()
        for story in doc.StoryRanges:
            story.Fields.Update()
        try:
            for toc in doc.TablesOfContents:
                toc.Update()
        except Exception:
            pass
        doc.Repaginate()
        pages = doc.ComputeStatistics(2)
        doc.ExportAsFixedFormat(dst, 17)
        doc.Close(SaveChanges=0)
        print("%-64s %3d pages -> %s" % (name, pages, os.path.basename(dst)))
finally:
    word.Quit()
