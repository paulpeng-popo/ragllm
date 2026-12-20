"""讀本機資料夾成文件清單：Markdown / 純文字 / PDF / Gmail 匯出的 mbox。

資料只在本機讀，不會送出去。PDF 需要 pdfplumber（pip install pdfplumber）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

TEXT_EXT = {".md", ".txt"}


@dataclass
class Doc:
    source: str          # 檔名（相對於資料夾）或 Gmail Message-ID
    text: str
    title: str = ""
    date: str = ""       # ISO 8601；檔案用修改時間或 frontmatter 的 date
    thread: str = ""     # 信件主旨去掉 Re:/Fwd: 後的字串，用來串同一件事
    kind: str = "file"   # file / mail


_FM_DATE = re.compile(r"^date:\s*['\"]?([0-9]{4}-[0-9]{2}-[0-9]{2})", re.M)


def _mtime(p: Path) -> str:
    return datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).date().isoformat()


def _read_text(p: Path) -> Doc:
    text = p.read_text(encoding="utf-8", errors="replace")
    m = _FM_DATE.search(text[:2000])
    return Doc(source=str(p), text=text, title=p.stem, date=m.group(1) if m else _mtime(p))


def _read_pdf(p: Path) -> Doc | None:
    try:
        import pdfplumber
    except ImportError:
        return None
    with pdfplumber.open(p) as pdf:
        text = "\n".join((page.extract_text() or "") for page in pdf.pages)
    return Doc(source=str(p), text=text, title=p.stem, date=_mtime(p))


from ragllm.ingest.mail import read_mbox, strip_quoted  # noqa: E402,F401


def iter_docs(folder: str | Path) -> Iterator[Doc]:
    root = Path(folder).expanduser()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        ext = p.suffix.lower()
        if ext in TEXT_EXT:
            d = _read_text(p)
        elif ext == ".pdf":
            d = _read_pdf(p)
        elif ext == ".mbox":
            yield from read_mbox(p)
            continue
        else:
            continue
        if d and d.text.strip():
            d.source = str(p.relative_to(root))
            yield d
