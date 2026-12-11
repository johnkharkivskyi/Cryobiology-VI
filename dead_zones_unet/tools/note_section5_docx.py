"""Build a .docx with section 5 of the team's explanatory note from report/note_uk/section5_uk.md, formatted like the
note itself: paragraphs, headings, captions, tables and formulas are cloned from the note's own export (Google Docs ->
File -> Download -> .docx), so the result can be pasted into the Google Doc without restyling.

    python tools/note_section5_docx.py --template <note.docx> --md report/note_uk/section5_uk.md
                                       --out report/note_uk/section5_uk.docx

Markdown subset of section5_uk.md:
    # / ## / ###        heading 1 / 2 / 3 (heading 1 starts a new page, as in the note)
    - text              list item, written as "– text" (the note's style)
    $$ formula | (5.1)  centred formula with its number; " \\ " inside the formula breaks the line
    ![caption](path)    figure (path relative to the md file) + caption below; ORIG:<n> keeps the note's own figure
                        from body element n (figure 5.1)
    Таблиця ...         table caption; the following "| a | b |" lines are the table (first line = header);
                        "|| text |" is a group row spanning all columns
    x_{i}, 10^{−4}      subscript / superscript
    @END                the rest is notes for other parts of the note (rendered after a page break)
"""
import argparse
import copy
import io
import re
import zipfile
from pathlib import Path

from lxml import etree
from PIL import Image

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
PR = "http://schemas.openxmlformats.org/package/2006/relationships"
NS = {"w": W, "r": R, "a": A, "wp": WP}
IMG_TYPE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
TABLE_W = 9200          # dxa, as the note's tables
MAX_TABLE_W = 10200     # dxa, the text width of the note
MAX_IMG_W = 6300000     # EMU (~17.5 cm); the text width of the note is ~18 cm
IMG_W = {"fig5_3": 4300000, "fig5_5": 5200000, "fig5_6": 6000000}


def w(tag):
    return f"{{{W}}}{tag}"


def text_of(el):
    return "".join(el.itertext())


class Templates:
    def __init__(self, body):
        kids = list(body)
        self.kids = kids
        start = next(i for i, k in enumerate(kids) if text_of(k).strip() == "5 ПОШУК НЕКРОТИЧНИХ ЗОН")

        def style(k):
            s = k.find("w:pPr/w:pStyle", NS)
            return s.get(w("val")) if s is not None else None

        def first(pred, frm=start):
            return next(k for k in kids[frm:] if pred(k))

        self.h1 = kids[start]
        self.h2 = first(lambda k: style(k) == "Heading2")
        self.h3 = next(k for k in kids if style(k) == "Heading3")
        self.body = first(lambda k: text_of(k).startswith("Некротичну зону визначено"))
        self.fig_caption = first(lambda k: text_of(k).startswith("Рисунок 5.1"))
        self.tab_caption = first(lambda k: text_of(k).startswith("Таблиця 5.1"))
        self.formula = first(lambda k: text_of(k).startswith("IoU(A, B)"))
        self.table = first(lambda k: etree.QName(k).localname == "tbl" and text_of(k).startswith("Розмітник"))
        i = kids.index(self.table)
        self.after_table = kids[i + 1]
        self.image = first(lambda k: k.find(".//w:drawing", NS) is not None)


def clear_runs(p):
    for ch in list(p):
        if etree.QName(ch).localname != "pPr":
            p.remove(ch)


def add_runs(p, text, rpr, bold=None):
    """text with x_{sub} and x^{sup} markup -> runs with the template run properties."""
    for part in re.split(r"(_\{[^}]*\}|\^\{[^}]*\})", text):
        if not part:
            continue
        r = etree.SubElement(p, w("r"))
        rp = copy.deepcopy(rpr) if rpr is not None else etree.Element(w("rPr"))
        if bold is not None:
            for tag in ("b", "bCs"):
                old = rp.find(f"w:{tag}", NS)
                if old is not None:
                    rp.remove(old)
            if bold:
                sz = rp.find("w:sz", NS)
                for tag in ("bCs", "b"):
                    el = etree.Element(w(tag))
                    el.set(w("val"), "1")
                    (sz.addprevious(el) if sz is not None else rp.append(el))
        if part[:2] in ("_{", "^{"):
            va = etree.SubElement(rp, w("vertAlign"))
            va.set(w("val"), "subscript" if part[0] == "_" else "superscript")
            part = part[2:-1]
        r.append(rp)
        for k, piece in enumerate(part.replace("U-Net", "U‑Net").split("‑")):
            if k:
                etree.SubElement(r, w("noBreakHyphen"))  # "U-Net" never breaks at the hyphen
            if piece:
                t = etree.SubElement(r, w("t"))
                t.text = piece
                t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")


def para_like(tpl, text, bold=None, font=None):
    p = copy.deepcopy(tpl)
    rpr = tpl.find("w:r/w:rPr", NS)
    rpr = copy.deepcopy(rpr) if rpr is not None else None
    if rpr is not None:
        for t in ("rtl",):
            el = rpr.find(f"w:{t}", NS)
            if el is not None:
                rpr.remove(el)
        if font:
            f = rpr.find("w:rFonts", NS)
            for k in ("ascii", "cs", "eastAsia", "hAnsi"):
                f.set(w(k), font)
    clear_runs(p)
    add_runs(p, text, rpr, bold)
    return p


class Builder:
    def __init__(self, tpl, md_dir):
        self.t, self.md_dir = tpl, md_dir
        self.out, self.images = [], []   # images: (rid, path)
        self.next_rid, self.next_docpr = 900, 900

    def heading(self, level, text):
        self.out.append(para_like({1: self.t.h1, 2: self.t.h2, 3: self.t.h3}[level], text))

    def body(self, text):
        self.out.append(para_like(self.t.body, text))

    def formula(self, expr, num):
        """Centred formula, number after it; " \\ " in expr breaks the line (long formulas)."""
        lines = expr.split(" \\ ")
        p = para_like(self.t.formula, lines[0] + ("" if len(lines) > 1 else f"        {num}"), font="Times New Roman")
        rpr = p.find("w:r/w:rPr", NS)
        for k, line in enumerate(lines[1:], 1):
            br = etree.SubElement(etree.SubElement(p, w("r")), w("br"))
            br.getparent().insert(0, copy.deepcopy(rpr))
            add_runs(p, line + (f"        {num}" if k == len(lines) - 1 else ""), rpr)
        self.out.append(p)

    def figure(self, caption, src):
        if src.startswith("ORIG:"):
            self.out.append(copy.deepcopy(self.t.kids[int(src[5:])]))
        else:
            path = self.md_dir / src
            rid = f"rId{self.next_rid}"
            self.next_rid += 1
            self.images.append((rid, path))
            px_w, px_h = Image.open(path).size
            cx = IMG_W.get(path.stem[:6], MAX_IMG_W)
            cy = int(cx * px_h / px_w)
            p = copy.deepcopy(self.t.image)
            for ext in p.iter(f"{{{WP}}}extent", f"{{{A}}}ext"):
                ext.set("cx", str(cx))
                ext.set("cy", str(cy))
            doc_pr = p.find(".//wp:docPr", NS)
            doc_pr.set("id", str(self.next_docpr))
            doc_pr.set("name", path.name)
            self.next_docpr += 1
            for c in p.iter("{http://schemas.openxmlformats.org/drawingml/2006/picture}cNvPr"):
                c.set("name", path.name)
            p.find(".//a:blip", NS).set(f"{{{R}}}embed", rid)
            self.out.append(p)
        self.out.append(para_like(self.t.fig_caption, caption))

    def table(self, caption, rows):
        self.out.append(para_like(self.t.tab_caption, caption))
        tpl = self.t.table
        tpl_rows = tpl.findall("w:tr", NS)
        head_tc, body_tc = tpl_rows[0].find("w:tc", NS), tpl_rows[1].find("w:tc", NS)
        n = len(rows[0])
        tbl = etree.Element(w("tbl"))
        tbl.append(copy.deepcopy(tpl.find("w:tblPr", NS)))
        widths = self._widths(rows, n)
        tbl.find("w:tblPr/w:tblW", NS).set(w("w"), str(sum(widths)))
        grid = etree.SubElement(tbl, w("tblGrid"))
        for x in widths:
            etree.SubElement(grid, w("gridCol")).set(w("w"), str(x))
        for i, row in enumerate(rows):
            tr = copy.deepcopy(tpl_rows[0 if i == 0 else 1])
            for tc in tr.findall("w:tc", NS):
                tr.remove(tc)
            tr.find("w:trPr/w:tblHeader", NS).set(w("val"), "1" if i == 0 else "0")
            group = len(row) == 1 and n > 1
            for j, cell in enumerate(row):
                tc = copy.deepcopy(head_tc if i == 0 else body_tc)
                tcpr = tc.find("w:tcPr", NS)
                tcw = etree.Element(w("tcW"))
                tcw.set(w("w"), str(sum(widths) if group else widths[j]))
                tcw.set(w("type"), "dxa")
                tcpr.insert(0, tcw)
                if group:
                    gs = etree.Element(w("gridSpan"))
                    gs.set(w("val"), str(n))
                    tcw.addnext(gs)
                p_tpl = tc.find("w:p", NS)
                p = para_like(p_tpl, cell, bold=True if (i == 0 or group) else None)
                jc = p.find("w:pPr/w:jc", NS)
                jc.set(w("val"), "center" if i == 0 or (j > 0 and not group) else "left")
                tc.remove(p_tpl)
                tc.append(p)
                tr.append(tc)
            tbl.append(tr)
        self.out.append(tbl)
        self.out.append(copy.deepcopy(self.t.after_table))

    @staticmethod
    def _widths(rows, n):
        """Column widths (dxa) so that no word is broken: the longest header word (bold) and the longest body word
        (short cells such as "16 / 12" are kept whole) set the minimum; the rest of the table width goes to the
        columns with more text. The table is TABLE_W wide, or wider (up to MAX_TABLE_W) if the minimum needs it."""
        mins, text = [], []
        for j in range(n):
            cells = [r[j] for r in rows if len(r) == n]
            head = max(len(x) for x in cells[0].split())
            body = max([len(c) if len(c) <= 9 else max(len(x) for x in c.split()) for c in cells[1:]] or [1])
            mins.append(max(head * 145, body * 120) + 140)
            text.append(sum(len(c) for c in cells))
        if sum(mins) > MAX_TABLE_W:  # too many columns: shrink evenly (Word may then break a long header word)
            mins = [m * MAX_TABLE_W / sum(mins) for m in mins]
        width = min(max(TABLE_W, round(sum(mins))), MAX_TABLE_W)
        extra = max(0, width - sum(mins))
        ws = [int(m + extra * x / sum(text)) for m, x in zip(mins, text)]
        ws[-1] += width - sum(ws)
        return ws


def parse(md, b):
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        i += 1
        if not ln:
            continue
        if ln == "@END":
            continue
        m = re.match(r"^(#{1,3}) (.+)$", ln)
        if m:
            b.heading(len(m.group(1)), m.group(2))
            continue
        if ln.startswith("- "):
            b.body("– " + ln[2:])
            continue
        if ln.startswith("$$ "):
            expr, num = ln[3:].rsplit("|", 1)
            b.formula(expr.strip(), num.strip())
            continue
        m = re.match(r"^!\[(.+)\]\((.+)\)$", ln)
        if m:
            b.figure(m.group(1), m.group(2))
            continue
        if ln.startswith("Таблиця ") and i < len(lines) and (lines[i].startswith("|") or not lines[i].strip()):
            rows = []
            while i < len(lines) and not lines[i].startswith("|"):
                i += 1
            while i < len(lines) and lines[i].startswith("|"):
                row = lines[i].strip()
                if row.startswith("||"):
                    rows.append([row.strip("| ").strip()])
                else:
                    rows.append([c.strip() for c in row.strip("|").split("|")])
                i += 1
            b.table(ln, rows)
            continue
        b.body(ln)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--md", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = zipfile.ZipFile(a.template)
    files = {n: src.read(n) for n in src.namelist() if not n.endswith("/")}
    doc = etree.fromstring(files["word/document.xml"])
    body = doc.find("w:body", NS)
    b = Builder(Templates(body), Path(a.md).parent)
    parse(Path(a.md).read_text(encoding="utf-8"), b)
    sect = body.find("w:sectPr", NS)
    for k in list(body):
        body.remove(k)
    for el in b.out:
        body.append(el)
    body.append(sect)
    # the Google Docs export writes some twip values as floats (e.g. 1133.8582677165355) and omits the gutter;
    # Word accepts them, the OOXML schema does not
    for el in doc.iter():
        for k, v in el.attrib.items():
            if k.startswith(f"{{{W}}}") and re.fullmatch(r"-?\d+\.\d+", v):
                el.set(k, str(round(float(v))))
    pg_mar = sect.find("w:pgMar", NS)
    if pg_mar is not None and pg_mar.get(w("gutter")) is None:
        pg_mar.set(w("gutter"), "0")
    # relationships: drop images that are no longer used, add the new ones
    rels = etree.fromstring(files["word/_rels/document.xml.rels"])
    used = {v for el in doc.iter() for k, v in el.attrib.items() if k.startswith(f"{{{R}}}")}
    for rel in list(rels):
        if rel.get("Type") == IMG_TYPE and rel.get("Id") not in used:
            files.pop("word/" + rel.get("Target"), None)
            rels.remove(rel)
    for rid, path in b.images:
        target = f"media/note5_{path.name}"
        files["word/" + target] = path.read_bytes()
        rel = etree.SubElement(rels, f"{{{PR}}}Relationship")
        rel.set("Id", rid)
        rel.set("Type", IMG_TYPE)
        rel.set("Target", target)
    files["word/_rels/document.xml.rels"] = etree.tostring(rels, xml_declaration=True, encoding="UTF-8",
                                                           standalone=True)
    files["word/document.xml"] = etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in src.namelist():
            if name in files:
                z.writestr(name, files.pop(name))
        for name, data in files.items():
            z.writestr(name, data)
    Path(a.out).write_bytes(buf.getvalue())
    print("written", a.out, "| figures:", len(b.images), "| body elements:", len(b.out))


if __name__ == "__main__":
    main()
