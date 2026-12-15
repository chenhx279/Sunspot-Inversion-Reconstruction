# -*- coding: utf-8 -*-
"""Build the project-completion filing document (five system text boxes) on A4,
reusing the paragraph/figure/table helpers from build_docx.py."""
import io
import os
import re

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

import build_docx as B

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MD = os.path.join(ROOT, "结题填报材料.md")
OUT = os.path.join(ROOT, "20260138_从太阳到恒星_结题填报材料.docx")

TEXT_W_CM = 21.0 - 2.5 * 2          # A4, 16.0 cm
BODY_PT = 11.5                      # denser than the report: 8-page budget
BODY_LS = 1.36
FIG_W_CM = 12.5


def picture(doc, path):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(8)
    pf.space_after = Pt(3)
    pf.keep_with_next = True
    w = B.img_width_cm(path, max_w=FIG_W_CM, max_h=20.0)
    p.add_run().add_picture(path, width=Cm(w))
    return p


def rule_below(p):
    pPr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    bot = OxmlElement("w:bottom")
    bot.set(qn("w:val"), "single")
    bot.set(qn("w:sz"), "6")
    bot.set(qn("w:space"), "4")
    bot.set(qn("w:color"), "808080")
    bdr.append(bot)
    pPr.append(bdr)


def section_heading(doc, text):
    p = doc.add_heading(level=1)
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(16)
    pf.space_after = Pt(9)
    pf.line_spacing = 1.15
    pf.keep_with_next = True
    r = p.add_run(text)
    B.set_run_font(r, east="黑体", size=14.5, bold=True, color=(0, 0, 0))
    rule_below(p)
    return p


def sub_heading(doc, text):
    p = doc.add_heading(level=2)
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(9)
    pf.space_after = Pt(4)
    pf.line_spacing = 1.15
    pf.keep_with_next = True
    r = p.add_run(text)
    B.set_run_font(r, east="黑体", size=12.5, bold=True, color=(0, 0, 0))
    return p


def title_block(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("中山大学大学生创新训练项目")
    B.set_run_font(r, east="黑体", size=15, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run("结 题 填 报 材 料")
    B.set_run_font(r, east="黑体", size=24, bold=True)

    info = [
        ("项目编号", "20260138"),
        ("项目名称", "从太阳到恒星：基于白光光变曲线的黑子活动示踪研究"),
        ("项目负责人", "李若瑜"),
        ("项目组成员", "谢钧饶　陈弘曦"),
        ("指导教师", "刘丽娟　副教授"),
        ("所在学院", "大气科学学院"),
    ]
    for k, v in info:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format
        pf.space_before = Pt(1.5)
        pf.space_after = Pt(1.5)
        r = p.add_run("%s：%s" % (k, v))
        B.set_run_font(r, east="宋体", size=11.5)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    pf = p.paragraph_format
    pf.space_after = Pt(4)
    r = p.add_run("（本文按结题系统五个填报框分节，各节内容可整节复制填入对应文本框）")
    B.set_run_font(r, east="楷体", size=10.5, color=(0x59, 0x59, 0x59))


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.footer_distance = Cm(1.5)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(BODY_PT)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)
    for lvl in (1, 2, 3):
        st = doc.styles["Heading %d" % lvl]
        st.font.name = "Times New Roman"
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")

    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    B.field(fp, " PAGE ", "1")
    for r in fp.runs:
        B.set_run_font(r, size=9)

    title_block(doc)

    lines = io.open(MD, encoding="utf-8").read().split("\n")
    i, n = 0, len(lines)
    while i < n:
        s = lines[i].strip()
        if not s:
            i += 1
            continue

        if s.startswith("!FIG "):
            path, cap = [x.strip() for x in s[5:].split("|", 1)]
            picture(doc, os.path.join(ROOT, path.replace("/", os.sep)))
            B.add_caption(doc, cap, "fig")
            i += 1
            continue

        if s.startswith("!TBL "):
            B.add_caption(doc, s[5:].strip(), "tbl")
            i += 1
            while i < n and not lines[i].strip():
                i += 1
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            B.add_table(doc, rows)
            gap = doc.add_paragraph()
            gap.paragraph_format.space_after = Pt(0)
            gap.paragraph_format.line_spacing = 0.6
            continue

        if s.startswith("### "):
            sub_heading(doc, s[4:].strip()); i += 1; continue
        if s.startswith("## "):
            sub_heading(doc, s[3:].strip()); i += 1; continue
        if s.startswith("# "):
            section_heading(doc, s[2:].strip()); i += 1; continue

        if s.startswith("- "):
            B.add_bullet(doc, s[2:].strip()); i += 1; continue

        B.add_body(doc, s, indent=True, size=BODY_PT, ls=BODY_LS)
        i += 1

    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    build()
