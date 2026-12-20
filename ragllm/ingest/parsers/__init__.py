"""各檔案類型的解析器，輸出 Block 清單。重套件都在函式內 import，沒裝就略過該類型。"""
from __future__ import annotations

import io
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from ..blocks import Block, ParsedDoc
from . import vision

_MD_HEAD = re.compile(r"^(#{1,6})\s+(.*)$")
_FM_DATE = re.compile(r"^date:\s*['\"]?([0-9]{4}-[0-9]{2}-[0-9]{2})", re.M)
SUPPORTED = {".md", ".txt", ".pdf", ".docx", ".pptx", ".xlsx", ".png", ".jpg", ".jpeg", ".heic"}


def _mtime(p: Path) -> str:
    return datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat()


def markdown_blocks(text: str, page: int | None = None) -> list[Block]:
    """Markdown 依 # 標題分節；連續的 | 表格行合成一個 table block。"""
    blocks, para, table = [], [], []

    def flush_para():
        if para:
            blocks.append(Block("text", "\n".join(para), page))
            para.clear()

    def flush_table():
        if table:
            blocks.append(Block("table", "\n".join(table), page))
            table.clear()

    for line in text.splitlines():
        m = _MD_HEAD.match(line)
        if line.lstrip().startswith("|"):
            flush_para()
            table.append(line)
            continue
        flush_table()
        if m:
            flush_para()
            blocks.append(Block("heading", m.group(2).strip(), page, level=len(m.group(1))))
        elif line.strip():
            para.append(line)
        else:
            flush_para()
    flush_para()
    flush_table()
    return blocks


def parse_text(p: Path, rel: str) -> ParsedDoc:
    text = p.read_text(encoding="utf-8", errors="replace")
    m = _FM_DATE.search(text[:2000])
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            text = text[end + 4:]
    return ParsedDoc(rel, "text/markdown", markdown_blocks(text),
                     sent_at=m.group(1) if m else _mtime(p))


def _drop_headers_footers(pages: list[str]) -> list[str]:
    """出現在一半以上頁面、且位在頁首或頁尾 2 行內的同一行文字視為頁首頁尾。"""
    if len(pages) < 3:
        return pages
    edge = Counter()
    for t in pages:
        lines = [l.strip() for l in t.splitlines() if l.strip()]
        for l in set(lines[:2] + lines[-2:]):
            edge[re.sub(r"\d+", "#", l)] += 1
    drop = {k for k, v in edge.items() if v > len(pages) / 2}
    out = []
    for t in pages:
        lines = t.splitlines()
        out.append("\n".join(l for l in lines if re.sub(r"\d+", "#", l.strip()) not in drop))
    return out


def parse_pdf(p: Path, rel: str) -> ParsedDoc:
    import fitz  # PyMuPDF

    doc = fitz.open(p)
    try:
        import pymupdf4llm
        pages = [c["text"] for c in pymupdf4llm.to_markdown(doc, page_chunks=True)]
    except ImportError:
        pages = [page.get_text() for page in doc]
    pages = _drop_headers_footers(pages)
    blocks: list[Block] = []
    for i, (page, text) in enumerate(zip(doc, pages), 1):
        if len(text.strip()) < 30 and page.get_images():          # 掃描頁 → OCR
            png = page.get_pixmap(dpi=200).tobytes("png")
            ocr = vision.ocr(png)
            if ocr:
                blocks.append(Block("text", ocr, i, meta={"ocr": True}))
            continue
        blocks.extend(markdown_blocks(text, i))
        area = page.rect.width * page.rect.height
        for info in page.get_image_info(xrefs=True):              # 大圖 → OCR + 描述
            x0, y0, x1, y1 = info["bbox"]
            if info.get("xref") and (x1 - x0) * (y1 - y0) > 0.1 * area:
                img = doc.extract_image(info["xref"])["image"]
                desc = vision.describe(img)
                if desc:
                    blocks.append(Block("image", desc, i, meta={"pdf_image_xref": info["xref"]}))
    return ParsedDoc(rel, "application/pdf", blocks, sent_at=_mtime(p), page_count=len(doc))


def _docx_table(t) -> str:
    rows = [[c.text.strip().replace("|", "/") for c in r.cells] for r in t.rows]
    if not rows:
        return ""
    head = "| " + " | ".join(rows[0]) + " |"
    sep = "|" + " --- |" * len(rows[0])
    return "\n".join([head, sep] + ["| " + " | ".join(r) + " |" for r in rows[1:]])


def parse_docx(p: Path, rel: str) -> ParsedDoc:
    import docx

    d = docx.Document(str(p))
    blocks: list[Block] = []
    body = d.element.body
    tables = {t._element: t for t in d.tables}
    paras = {para._element: para for para in d.paragraphs}
    for el in body.iterchildren():
        if el in paras:
            para = paras[el]
            style = (para.style.name or "").lower()
            m = re.match(r"heading (\d)", style)
            if m and para.text.strip():
                blocks.append(Block("heading", para.text.strip(), level=int(m.group(1))))
            elif para.text.strip():
                blocks.append(Block("text", para.text))
        elif el in tables:
            md = _docx_table(tables[el])
            if md:
                blocks.append(Block("table", md))
    return ParsedDoc(rel, "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                     blocks, sent_at=_mtime(p))


def parse_pptx(p: Path, rel: str) -> ParsedDoc:
    from pptx import Presentation

    prs = Presentation(str(p))
    blocks = []
    for n, slide in enumerate(prs.slides, 1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                parts.append(shape.text_frame.text.strip())
            if getattr(shape, "has_table", False) and shape.has_table:
                rows = [[c.text.strip() for c in r.cells] for r in shape.table.rows]
                if rows:
                    parts.append("\n".join(["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * len(rows[0])]
                                           + ["| " + " | ".join(r) + " |" for r in rows[1:]]))
            if shape.shape_type == 13:                             # picture
                desc = vision.describe(shape.image.blob)
                if desc:
                    parts.append(f"[圖片] {desc}")
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            parts.append("備註：" + slide.notes_slide.notes_text_frame.text.strip())
        if parts:
            blocks.append(Block("slide", "\n".join(parts), n, meta={"slide": n}))
    return ParsedDoc(rel, "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                     blocks, sent_at=_mtime(p), page_count=len(prs.slides))


def parse_xlsx(p: Path, rel: str, max_rows: int = 500) -> ParsedDoc:
    import openpyxl

    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    blocks = []
    for ws in wb.worksheets:
        rows = [[("" if v is None else str(v)) for v in r] for r in ws.iter_rows(values_only=True)]
        rows = [r for r in rows if any(c.strip() for c in r)]
        if not rows:
            continue
        head, data = rows[0], rows[1:]
        blocks.append(Block("heading", ws.title, level=1))
        if len(data) > max_rows:                                   # 大表只留欄位摘要
            blocks.append(Block("text", f"工作表「{ws.title}」共 {len(data)} 列，欄位：{'、'.join(head)}"))
            continue
        for i in range(0, len(data), 20):                          # 每 20 列一個 parent
            lines = ["；".join(f"{h}: {v}" for h, v in zip(head, r) if v.strip()) for r in data[i:i + 20]]
            blocks.append(Block("table", "\n".join(lines), meta={"sheet": ws.title, "row_start": i + 2}))
    return ParsedDoc(rel, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                     blocks, sent_at=_mtime(p))


def parse_image(p: Path, rel: str) -> ParsedDoc:
    data = p.read_bytes()
    parts = [x for x in (vision.ocr(data), vision.describe(data)) if x]
    blocks = [Block("image", "\n".join(parts), meta={"image_path": rel})] if parts else []
    return ParsedDoc(rel, "image/" + p.suffix.lower().lstrip("."), blocks, sent_at=_mtime(p))


def parse_file(p: Path, rel: str) -> ParsedDoc | None:
    ext = p.suffix.lower()
    fn = {".md": parse_text, ".txt": parse_text, ".pdf": parse_pdf, ".docx": parse_docx,
          ".pptx": parse_pptx, ".xlsx": parse_xlsx}.get(ext)
    if ext in (".png", ".jpg", ".jpeg", ".heic"):
        fn = parse_image
    if fn is None:
        return None
    doc = fn(p, rel)
    doc.raw_bytes = p.read_bytes()
    return doc
