#!/usr/bin/env python3
"""md2docx.py -- faithful Markdown -> DOCX renderer for the project report.

Renders report/报告.md into report/报告.docx: cover page, heading hierarchy,
tables with grid borders, centred figures with captions, code blocks, page
numbers.  No content is rewritten -- numbers stay exactly as they are in the
markdown, which itself is generated from results/*.csv.
"""
import os
import re
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "report", "报告.md")
DST = os.path.join(ROOT, "report", "报告.docx")

BODY_CN, BODY_EN = "宋体", "Times New Roman"
HEAD_CN, HEAD_EN = "黑体", "Arial"
MONO = "Consolas"
ACCENT = RGBColor(0x1F, 0x3B, 0x63)


def set_font(run, cn=BODY_CN, en=BODY_EN, size=10.5, bold=False, color=None, italic=False):
    run.font.name = en
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), en)
    rFonts.set(qn("w:hAnsi"), en)
    rFonts.set(qn("w:eastAsia"), cn)
    if color is not None:
        run.font.color.rgb = color


def shade(container, hex_color):
    """container is a CT_TcPr or CT_PPr element (already created)."""
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    container.append(shd)


INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")


def add_inline(par, text, size=10.5, cn=BODY_CN, en=BODY_EN, color=None):
    for piece in INLINE.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**"):
            r = par.add_run(piece[2:-2])
            set_font(r, cn, en, size, bold=True, color=color)
        elif piece.startswith("`") and piece.endswith("`"):
            r = par.add_run(piece[1:-1])
            set_font(r, "宋体", MONO, size - 1.2, color=color)
        else:
            r = par.add_run(piece)
            set_font(r, cn, en, size, color=color)
    return par


def add_page_number_footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    run._element.addnext(fld)
    for r in p.runs:
        set_font(r, size=9)


def parse_table(lines, i):
    """returns (rows, next_index)"""
    rows = []
    while i < len(lines) and lines[i].strip().startswith("|"):
        line = lines[i].strip()
        if not re.match(r"^\|[\s:\-|]+\|$", line):
            cells = [c.strip() for c in line.strip("|").split("|")]
            rows.append(cells)
        i += 1
    return rows, i


def add_table(doc, rows):
    if not rows:
        return
    ncol = max(len(r) for r in rows)
    table = doc.add_table(rows=0, cols=ncol)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate(rows):
        cells = table.add_row().cells
        for ci in range(ncol):
            txt = row[ci] if ci < len(row) else ""
            cell = cells[ci]
            cell.text = ""
            par = cell.paragraphs[0]
            par.paragraph_format.space_before = Pt(2)
            par.paragraph_format.space_after = Pt(2)
            numeric = bool(re.match(r"^[\d\.,\s×%\-–—~+±]+$", txt)) and any(c.isdigit() for c in txt)
            if numeric:
                par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if ri == 0:
                add_inline(par, txt, size=9)
                for r in par.runs:
                    r.bold = True
                shade(cell._element.get_or_add_tcPr(), "E8EDF5")
            else:
                add_inline(par, txt, size=9)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_code(doc, block):
    par = doc.add_paragraph()
    par.paragraph_format.left_indent = Cm(0.4)
    par.paragraph_format.space_before = Pt(6)
    par.paragraph_format.space_after = Pt(6)
    par.paragraph_format.line_spacing = 1.0
    shade(par._element.get_or_add_pPr(), "F5F5F5")
    for k, line in enumerate(block):
        r = par.add_run(line)
        set_font(r, "宋体", MONO, 8.5)
        if k < len(block) - 1:
            r.add_break()


def build():
    md = open(SRC, encoding="utf-8").read().split("\n")
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Cm(2.2)
    sec.bottom_margin = Cm(2.2)
    sec.left_margin = Cm(2.4)
    sec.right_margin = Cm(2.4)
    add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.size = Pt(10.5)
    normal.font.name = BODY_EN
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_CN)
    normal.paragraph_format.line_spacing = 1.45
    normal.paragraph_format.space_after = Pt(4)

    # ---------------- cover
    for _ in range(4):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("《系统优化》课程项目研究报告")
    set_font(r, HEAD_CN, HEAD_EN, 14, color=RGBColor(0x55, 0x55, 0x55))
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(24)
    r = p.add_run("向量检索服务的索引压缩\n与自适应检索优化")
    set_font(r, HEAD_CN, HEAD_EN, 26, bold=True, color=ACCENT)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    r = p.add_run("从 float32 倒排表到「SQ8 量化 + 精确重排 + 查询自适应预算」的可复现优化案例")
    set_font(r, BODY_CN, BODY_EN, 11.5, color=RGBColor(0x44, 0x44, 0x44))

    for _ in range(7):
        doc.add_paragraph()
    for line in ["姓　　名：　（自填）", "学　　号：　（自填）", "专　　业：　（自填）",
                 "指导教师：　郭健美", "提交日期：　2026 年 12 月 14 日"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(8)
        r = p.add_run(line)
        set_font(r, BODY_CN, BODY_EN, 12)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---------------- body
    i = 0
    in_code = False
    code_buf = []
    first_h1_done = False

    while i < len(md):
        line = md[i]
        s = line.rstrip()

        if s.startswith("```"):
            if in_code:
                add_code(doc, code_buf)
                code_buf, in_code = [], False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if not s.strip():
            i += 1
            continue

        if s.strip() in ("---", "***"):
            i += 1
            continue

        # images
        m = re.match(r"^!\[(.*?)\]\((.*?)\)", s.strip())
        if m:
            alt, path = m.group(1), m.group(2)
            full = os.path.join(os.path.dirname(SRC), path)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            if os.path.exists(full):
                p.add_run().add_picture(full, width=Cm(15.2))
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.paragraph_format.space_after = Pt(10)
            r = cap.add_run(alt)
            set_font(r, BODY_CN, BODY_EN, 9, color=RGBColor(0x55, 0x55, 0x55))
            i += 1
            continue

        # tables
        if s.strip().startswith("|"):
            rows, i = parse_table(md, i)
            add_table(doc, rows)
            continue

        # headings
        m = re.match(r"^(#{1,4})\s+(.*)$", s.strip())
        if m:
            level = len(m.group(1))
            text = m.group(2).strip()
            if level == 1 and not first_h1_done:
                first_h1_done = True
                i += 1
                continue
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.space_before = Pt(18 if level == 1 else 12)
            pf.space_after = Pt(6)
            pf.keep_with_next = True
            r = p.add_run(text)
            if level == 1:
                set_font(r, HEAD_CN, HEAD_EN, 16, bold=True, color=ACCENT)
                pf.space_before = Pt(6)
                pPr = p._element.get_or_add_pPr()
                pbdr = OxmlElement("w:pBdr")
                bottom = OxmlElement("w:bottom")
                bottom.set(qn("w:val"), "single")
                bottom.set(qn("w:sz"), "8")
                bottom.set(qn("w:color"), "1F3B63")
                pbdr.append(bottom)
                pPr.append(pbdr)
            elif level == 2:
                set_font(r, HEAD_CN, HEAD_EN, 14, bold=True, color=ACCENT)
            elif level == 3:
                set_font(r, HEAD_CN, HEAD_EN, 12, bold=True, color=RGBColor(0x2A, 0x2A, 0x2A))
            else:
                set_font(r, HEAD_CN, HEAD_EN, 11, bold=True)
            i += 1
            continue

        # blockquote
        if s.strip().startswith(">"):
            buf = []
            while i < len(md) and md[i].strip().startswith(">"):
                buf.append(md[i].strip().lstrip(">").strip())
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.6)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            add_inline(p, " ".join(buf), size=10)
            for r in p.runs:
                r.italic = True
                r.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
            continue

        # lists
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
        if m:
            indent = len(m.group(1)) // 2
            ordered = m.group(2)[0].isdigit()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.75 + 0.6 * indent)
            p.paragraph_format.first_line_indent = Cm(-0.45)
            p.paragraph_format.space_after = Pt(2)
            marker = m.group(2) if ordered else ("•" if indent else "●")
            r = p.add_run(marker + " ")
            set_font(r, BODY_CN, BODY_EN, 10.5)
            add_inline(p, m.group(3))
            i += 1
            continue

        # meta lines right under the title
        if s.strip().startswith(("课程：", "工作负载：", "实验平台：", "——")):
            p2 = doc.add_paragraph()
            p2.alignment = WD_ALIGN_PARAGRAPH.CENTER if s.strip().startswith("——") else WD_ALIGN_PARAGRAPH.LEFT
            p2.paragraph_format.space_after = Pt(2)
            p2.paragraph_format.left_indent = Cm(0) if s.strip().startswith("——") else Cm(0.2)
            r = p2.add_run(s.strip())
            set_font(r, BODY_CN, BODY_EN, 9.5 if not s.strip().startswith("——") else 11,
                     color=RGBColor(0x55, 0x55, 0x55), italic=s.strip().startswith("——"))
            i += 1
            continue

        # paragraph
        buf = [s.strip()]
        i += 1
        while i < len(md):
            nxt = md[i].rstrip()
            if (not nxt.strip() or nxt.strip().startswith(("#", "|", ">", "```", "!["))
                    or re.match(r"^(\s*)([-*]|\d+\.)\s+", md[i]) or nxt.strip() in ("---", "***")):
                break
            buf.append(nxt.strip())
            i += 1
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0.0)
        add_inline(p, "".join(buf))

    doc.save(DST)
    print("saved", DST)


if __name__ == "__main__":
    build()
