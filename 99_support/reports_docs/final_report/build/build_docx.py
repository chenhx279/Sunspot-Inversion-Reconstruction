# -*- coding: utf-8 -*-
"""Build the final DOCX from 结题报告.md using the reference report's layout."""
import io
import os
import re
import sys
from PIL import Image
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import omml
from eqtex import EQ_TEX

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # final_report/
MD = os.path.join(ROOT, "结题报告.md")
OUT = os.path.join(ROOT, "20260138_从太阳到恒星_结题报告.docx")

if len(sys.argv) > 1:
    MD = os.path.abspath(sys.argv[1])
if len(sys.argv) > 2:
    OUT = os.path.abspath(sys.argv[2])
COVER_SUB = "结 题 报 告"
if len(sys.argv) > 3:
    COVER_SUB = sys.argv[3]

TEXT_W_CM = 21.59 - 3.175 * 2                     # 15.24 cm
BODY_PT = 12
CAP_PT = 9
TBL_PT = 8.5


# ---------------------------------------------------------------- helpers
def set_run_font(run, latin="Times New Roman", east="宋体", size=BODY_PT,
                 bold=None, italic=None, color=None):
    run.font.size = Pt(size)
    run.font.name = latin
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def shade(el, hexcolor):
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hexcolor)
    el.append(sh)


def field(par, instr, placeholder=""):
    r = par.add_run()
    fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "begin")
    r._r.append(fc)
    r2 = par.add_run()
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve")
    it.text = instr
    r2._r.append(it)
    r3 = par.add_run()
    fs = OxmlElement("w:fldChar"); fs.set(qn("w:fldCharType"), "separate")
    r3._r.append(fs)
    if placeholder:
        par.add_run(placeholder)
    r4 = par.add_run()
    fe = OxmlElement("w:fldChar"); fe.set(qn("w:fldCharType"), "end")
    r4._r.append(fe)
    return par


def img_width_cm(path, max_w=TEXT_W_CM * 0.74, max_h=19.5):
    with Image.open(path) as im:
        w, h = im.size
    cm = max_w
    if h / w * cm > max_h:
        cm = max_h * w / h
    return cm


def add_picture_par(doc, path, width_cm=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True
    w = width_cm if width_cm else img_width_cm(path)
    p.add_run().add_picture(path, width=Cm(w))
    return p


def add_caption(doc, text, kind="fig"):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(2 if kind == "fig" else 6)
    pf.space_after = Pt(7 if kind == "fig" else 2)
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    pf.keep_with_next = kind == "tbl"
    r = p.add_run(text)
    set_run_font(r, east="黑体", size=CAP_PT, bold=True)
    return p


def add_body(doc, text, indent=True, size=BODY_PT, align="justify", ls=1.1):
    p = doc.add_paragraph()
    p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
                   "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
    pf = p.paragraph_format
    pf.first_line_indent = Pt(size * 2) if indent else Cm(0)
    pf.line_spacing = ls
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    add_inline(p, text, size)
    return p


BOLD_RE = re.compile(r"(\*\*.+?\*\*|`.+?`)")


def add_inline(par, text, size=BODY_PT, east="宋体"):
    for seg in BOLD_RE.split(text):
        if not seg:
            continue
        if seg.startswith("**") and seg.endswith("**"):
            r = par.add_run(seg[2:-2])
            set_run_font(r, east=east, size=size, bold=True)
        elif seg.startswith("`") and seg.endswith("`"):
            r = par.add_run(seg[1:-1])
            set_run_font(r, latin="Consolas", east="宋体", size=size - 1)
        else:
            r = par.add_run(seg)
            run_font(r, seg, size, east)


def run_font(run, text, size, east="宋体"):
    latin = "Times New Roman"
    if re.search(r"[\u4e00-\u9fff]", text):
        east_f = east
    else:
        east_f = east
    set_run_font(run, latin=latin, east=east_f, size=size)


def add_heading(doc, text, level):
    sizes = {1: 15, 2: 13, 3: 12}
    p = doc.add_heading(level=level)
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(9 if level == 1 else 6)
    pf.space_after = Pt(5 if level == 1 else 3)
    pf.line_spacing = 1.1
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, east="黑体", size=sizes[level], bold=True, color=(0, 0, 0))
    return p


def set_cell_borders(cell, **kwargs):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        if edge in kwargs:
            sz, color = kwargs[edge]
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), "single" if sz else "nil")
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
            borders.append(el)
    tcPr.append(borders)


def add_table(doc, rows):
    header, body = rows[0], rows[1:]
    ncol = len(header)
    t = doc.add_table(rows=len(body) + 1, cols=ncol)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    tblPr = t._tbl.tblPr
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "autofit")
    tblPr.append(lay)

    def fill(cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.LEFT):
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = align
        pf = p.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.line_spacing = 1.0
        pf.space_before = Pt(1.5)
        pf.space_after = Pt(1.5)
        add_inline(p, text, size=TBL_PT)
        for r in p.runs:
            r.bold = r.bold or bold

    for j, h in enumerate(header):
        fill(t.rows[0].cells[j], h, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        set_cell_borders(t.rows[0].cells[j], top=(12, "000000"), bottom=(6, "000000"),
                         left=(0, "auto"), right=(0, "auto"))
    # repeat header row
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader"); trPr.append(th)
    for i, row in enumerate(body):
        for j in range(ncol):
            txt = row[j] if j < len(row) else ""
            fill(t.rows[i + 1].cells[j], txt,
                 align=WD_ALIGN_PARAGRAPH.CENTER if (j > 0 and len(txt) <= 14 and
                        not re.search(r"[\u4e00-\u9fff]{10}", txt)) else WD_ALIGN_PARAGRAPH.LEFT)
            last = (i == len(body) - 1)
            set_cell_borders(t.rows[i + 1].cells[j],
                             top=(0, "auto"),
                             bottom=(12, "000000") if last else (0, "auto"),
                             left=(0, "auto"), right=(0, "auto"))
    return t


EQ_NUM_CM = 1.2          # width reserved for the "(d-n)" tag


def _omath_para(tex):
    """Display-mode <m:oMathPara> for the given LaTeX snippet."""
    para = OxmlElement("m:oMathPara")
    pr = OxmlElement("m:oMathParaPr")
    jc = OxmlElement("m:jc")
    jc.set(qn("m:val"), "center")
    pr.append(jc)
    para.append(pr)
    para.append(omml.latex_to_omml(tex))
    return para


def _grid_setup(t, width_cm):
    """Fixed-width, zero-margin, borderless grid (schema-ordered tblPr)."""
    tblPr = t._tbl.tblPr
    for tag in ("w:tblW", "w:tblInd", "w:tblLayout", "w:tblCellMar", "w:tblBorders"):
        for e in tblPr.findall(qn(tag)):
            tblPr.remove(e)

    def ins(el):
        look = tblPr.find(qn("w:tblLook"))
        if look is not None:
            look.addprevious(el)
        else:
            tblPr.append(el)

    tw = OxmlElement("w:tblW")
    tw.set(qn("w:w"), str(int(Cm(width_cm).twips)))
    tw.set(qn("w:type"), "dxa")
    ins(tw)
    ind = OxmlElement("w:tblInd")
    ind.set(qn("w:w"), "0")
    ind.set(qn("w:type"), "dxa")
    ins(ind)
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    ins(lay)
    mar = OxmlElement("w:tblCellMar")
    for side in ("top", "left", "bottom", "right"):
        e = OxmlElement("w:" + side)
        e.set(qn("w:w"), "0")
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    ins(mar)


def add_equation(doc, name, num):
    """A display equation centred on the text column with its number flush to
    the right margin. A borderless two-cell grid keeps the formula a native,
    editable Word equation object."""
    if name not in EQ_TEX:
        raise KeyError("no LaTeX source for equation %r in eqtex.py" % name)
    t = doc.add_table(rows=1, cols=3)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    w0 = Cm(EQ_NUM_CM)
    w1 = Cm(TEXT_W_CM - 2 * EQ_NUM_CM)
    w2 = Cm(EQ_NUM_CM)
    for col, w in zip(t.columns, (w0, w1, w2)):
        col.width = w
    _grid_setup(t, TEXT_W_CM)
    c0, c1, c2 = t.rows[0].cells
    c0.width = w0
    c1.width = w1
    c2.width = w2
    for c in (c0, c1, c2):
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_borders(c, top=(0, "auto"), bottom=(0, "auto"),
                         left=(0, "auto"), right=(0, "auto"))
    p0 = c1.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p0.paragraph_format
    pf.left_indent = Cm(0)
    pf.right_indent = Cm(0)
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(5)
    pf.space_after = Pt(5)
    pf.line_spacing = 1.0
    p0._p.append(_omath_para(EQ_TEX[name]))
    p1 = c2.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(5)
    p1.paragraph_format.space_after = Pt(5)
    p1.paragraph_format.line_spacing = 1.0
    r = p1.add_run(num)
    set_run_font(r, size=BODY_PT)
    trPr = t.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def add_code_block(doc, lines):
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.columns[0].width = Cm(TEXT_W_CM)
    cell = t.rows[0].cells[0]
    cell.width = Cm(TEXT_W_CM)
    cell.text = ""
    shade(cell._tc.get_or_add_tcPr(), "F5F5F5")
    set_cell_borders(cell, top=(4, "BFBFBF"), bottom=(4, "BFBFBF"),
                     left=(4, "BFBFBF"), right=(4, "BFBFBF"))
    first = True
    for ln in lines:
        p = cell.paragraphs[0] if first else cell.add_paragraph()
        first = False
        pf = p.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.line_spacing = 1.0
        pf.space_before = Pt(1)
        pf.space_after = Pt(1)
        r = p.add_run(ln)
        set_run_font(r, latin="Consolas", east="宋体", size=8.5)
    return t


def add_reference(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.left_indent = Cm(0.85)
    pf.first_line_indent = Cm(-0.85)
    pf.line_spacing = 1.15
    pf.space_before = Pt(0)
    pf.space_after = Pt(2)
    add_inline(p, text, size=9)
    return p


def add_bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    pf = p.paragraph_format
    pf.line_spacing = 1.4
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    add_inline(p, text)
    return p


# ---------------------------------------------------------------- cover
def build_cover(doc):
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("中山大学大学生创新训练项目")
    set_run_font(r, east="黑体", size=20, bold=True)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    r = p.add_run(COVER_SUB)
    set_run_font(r, east="黑体", size=30, bold=True)

    for _ in range(2):
        doc.add_paragraph()

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("从太阳到恒星：基于白光光变曲线的黑子活动示踪研究")
    set_run_font(r, east="黑体", size=16, bold=True)

    for _ in range(3):
        doc.add_paragraph()

    info = [("项目编号", "20260138"),
            ("项目名称", "从太阳到恒星：基于白光光变曲线的黑子活动示踪研究"),
            ("项目负责人", "李若瑜"),
            ("项目组成员", "谢钧饶　陈弘曦"),
            ("指导教师", "刘丽娟　副教授"),
            ("所在学院", "大气科学学院"),
            ("项目期限", "一年期")]
    for k, v in info:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format
        pf.space_before = Pt(4); pf.space_after = Pt(4)
        pf.left_indent = Cm(3.4)
        r = p.add_run(f"{k}：")
        set_run_font(r, east="黑体", size=12, bold=True)
        r = p.add_run(v)
        set_run_font(r, east="宋体", size=12)

    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("2026 年 12 月")
    set_run_font(r, east="宋体", size=12)

    doc.add_page_break()


def build_toc(doc):
    doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run("目　　录")
    set_run_font(r, east="黑体", size=16, bold=True)
    # not in TOC
    pPr = p._p.get_or_add_pPr()
    ol = OxmlElement("w:outlineLvl"); ol.set(qn("w:val"), "9"); pPr.append(ol)

    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    field(p, ' TOC \\o "1-3" \\h \\z \\u ', "")
    for r in p.runs:
        set_run_font(r, size=10.5)
    doc.add_page_break()


def build_front_matter(doc):
    sec = doc.sections[0]
    # footer page number
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field(p, " PAGE ", "1")
    for r in p.runs:
        set_run_font(r, size=9)


# ---------------------------------------------------------------- main
def main():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.59)
    sec.page_height = Cm(27.94)
    sec.left_margin = Cm(3.175)
    sec.right_margin = Cm(3.175)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.footer_distance = Cm(1.5)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(BODY_PT)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = 1.0
    for lvl in (1, 2, 3):
        st = doc.styles[f"Heading {lvl}"]
        st.font.name = "Times New Roman"
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")

    build_front_matter(doc)
    build_cover(doc)

    lines = io.open(MD, encoding="utf-8").read().split("\n")
    i = 0
    n = len(lines)
    first_h1 = True
    section = "body"
    while i < n:
        ln = lines[i].rstrip()
        s = ln.strip()

        if not s:
            i += 1
            continue

        if s == "!TOC":
            build_toc(doc)
            i += 1
            continue

        if s.startswith("```"):
            i += 1
            block = []
            while i < n and not lines[i].strip().startswith("```"):
                block.append(lines[i].rstrip())
                i += 1
            i += 1
            add_code_block(doc, block)
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
            continue

        if s.startswith("!FIG "):
            body = s[5:]
            path, cap = [x.strip() for x in body.split("|", 1)]
            # optional "@<cm>" suffix pins the printed width, for wide
            # multi-panel figures that need the full text column
            width = None
            if "@" in path:
                path, wtxt = path.rsplit("@", 1)
                width = float(wtxt)
            add_picture_par(doc, os.path.join(ROOT, path.replace("/", os.sep)),
                            width)
            add_caption(doc, cap, "fig")
            i += 1
            continue

        if s.startswith("!EQ "):
            body = s[4:]
            name, num = [x.strip() for x in body.split("|", 1)]
            add_equation(doc, name, num)
            i += 1
            continue

        if s.startswith("!TBL "):
            cap = s[5:].strip()
            add_caption(doc, cap, "tbl")
            i += 1
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                raw = lines[i].strip().strip("|")
                cells = [c.strip() for c in raw.split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            add_table(doc, rows)
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
            continue

        if s.startswith("### "):
            add_heading(doc, s[4:].strip(), 3); i += 1; continue
        if s.startswith("## "):
            add_heading(doc, s[3:].strip(), 2); i += 1; continue
        if s.startswith("# "):
            title = s[2:].strip()
            if not first_h1:
                pass
            if title == "Abstract":
                doc.add_page_break()
            add_heading(doc, title, 1)
            first_h1 = False
            if title == "摘要":
                section = "zh_abs"
            elif title == "Abstract":
                section = "en_abs"
            elif title == "参考文献":
                section = "refs"
            else:
                section = "body"
            i += 1
            continue

        if s.startswith("|"):
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                raw = lines[i].strip().strip("|")
                cells = [c.strip() for c in raw.split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            add_table(doc, rows)
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
            continue

        if s.startswith("- "):
            add_bullet(doc, s[2:].strip()); i += 1; continue

        if section == "refs" and re.match(r"^\[[0-9]+\]", s):
            add_reference(doc, s)
            i += 1
            continue

        if section in ("zh_abs", "en_abs"):
            add_body(doc, s, size=10.5, ls=1.4)
        else:
            add_body(doc, s)
        i += 1

    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
