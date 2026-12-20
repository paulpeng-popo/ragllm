"""切塊規則（計劃書附錄 A1）：先依結構切 parent，再在 parent 內依句界切 child。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..text import Tokenizer
from .blocks import Block

# 句界：中文標點，或英文標點後接空白。標點保留在前一句。
_SENT = re.compile(r"(?<=[。！？；!?;])|(?<=[.!?])(?=\s)|\n+")


@dataclass
class Parent:
    text: str
    heading_path: list[str]
    page_start: int | None
    page_end: int | None
    kind: str = "text"                    # text / table / image / slide
    meta: dict = field(default_factory=dict)
    tokens: int = 0


@dataclass
class Child:
    parent_index: int
    text: str
    kind: str
    page: int | None
    tokens: int
    meta: dict = field(default_factory=dict)


def sentences(text: str) -> list[str]:
    return [s for s in (p.strip() for p in _SENT.split(text)) if s]


def table_rows_split(md: str, max_rows: int = 30, group: int = 20) -> list[str]:
    """Markdown 表格：≤ max_rows 列不切；更大就每 group 列一塊並重複表頭。"""
    lines = [l for l in md.strip().splitlines() if l.strip()]
    if len(lines) <= 2 + max_rows:
        return [md.strip()]
    head, body = lines[:2], lines[2:]
    return ["\n".join(head + body[i:i + group]) for i in range(0, len(body), group)]


class Chunker:
    def __init__(self, tok: Tokenizer, child_tokens=256, child_max=384, overlap=32,
                 parent_max=1500, min_child=40):
        self.tok, self.target, self.max = tok, child_tokens, child_max
        self.overlap, self.parent_max, self.min_child = overlap, parent_max, min_child

    # ---- parents ----
    def parents(self, blocks: list[Block]) -> list[Parent]:
        out: list[Parent] = []
        path: list[str] = []
        buf: list[str] = []
        pages: list[int] = []

        def flush():
            if buf:
                text = "\n".join(buf).strip()
                if text:
                    out.extend(self._cap(Parent(text, list(path), min(pages, default=None),
                                                max(pages, default=None))))
            buf.clear()
            pages.clear()

        for b in blocks:
            if b.kind == "heading":
                flush()
                lvl = max(b.level, 1)
                path[:] = path[: lvl - 1] + [b.text.strip()]
            elif b.kind in ("table", "image", "slide"):
                flush()
                out.append(Parent(b.text.strip(), list(path), b.page, b.page, kind=b.kind,
                                  meta=dict(b.meta)))
            else:
                buf.append(b.text)
                if b.page is not None:
                    pages.append(b.page)
        flush()
        for p in out:
            p.tokens = self.tok.count(p.text)
        return [p for p in out if p.text]

    def _cap(self, p: Parent) -> list[Parent]:
        """超過 parent_max 就在句界切成約 1024 token 的多段。"""
        if self.tok.count(p.text) <= self.parent_max:
            return [p]
        parts, cur, n = [], [], 0
        for s in sentences(p.text):
            t = self.tok.count(s)
            if cur and n + t > 1024:
                parts.append(" ".join(cur))
                cur, n = [], 0
            cur.append(s)
            n += t
        if cur:
            parts.append(" ".join(cur))
        return [Parent(x, p.heading_path, p.page_start, p.page_end, p.kind, dict(p.meta)) for x in parts]

    # ---- children ----
    def children(self, parents: list[Parent]) -> list[Child]:
        out: list[Child] = []
        for i, p in enumerate(parents):
            if p.kind == "table":
                for part in table_rows_split(p.text):
                    out.append(Child(i, part, "table", p.page_start, self.tok.count(part), dict(p.meta)))
                continue
            if p.kind in ("image", "slide") and p.tokens <= self.max:
                out.append(Child(i, p.text, p.kind, p.page_start, p.tokens, dict(p.meta)))
                continue
            for piece in self._split(p.text):
                out.append(Child(i, piece, p.kind, p.page_start, self.tok.count(piece), dict(p.meta)))
        return out

    def _split(self, text: str) -> list[str]:
        sents = sentences(text)
        chunks: list[list[str]] = []
        cur: list[str] = []
        n = 0
        for s in sents:
            t = self.tok.count(s)
            if t > self.max:                      # 單句過長：硬切但不切開英數字串
                if cur:
                    chunks.append(cur)
                    cur, n = [], 0
                chunks.extend([[w] for w in self._hard_split(s)])
                continue
            if cur and n + t > self.target:
                chunks.append(cur)
                tail, tn = [], 0                  # 重疊：帶上一塊結尾約 overlap token
                for x in reversed(cur):
                    tn += self.tok.count(x)
                    if tn > self.overlap:
                        break
                    tail.insert(0, x)
                cur, n = list(tail), sum(self.tok.count(x) for x in tail)
            cur.append(s)
            n += t
        if cur:
            chunks.append(cur)
        texts = [" ".join(c).strip() for c in chunks if c]
        merged: list[str] = []
        for t in texts:                           # 太短的併到前一塊
            if merged and self.tok.count(t) < self.min_child:
                merged[-1] = merged[-1] + " " + t
            else:
                merged.append(t)
        return merged

    def _hard_split(self, s: str) -> list[str]:
        units = re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-/_]*|\s+|.", s)
        out, cur, n = [], "", 0
        for u in units:
            t = self.tok.count(u)
            if cur and n + t > self.target:
                out.append(cur.strip())
                cur, n = "", 0
            cur += u
            n += t
        if cur.strip():
            out.append(cur.strip())
        return out


def header_for(filename: str, heading_path: list[str], page: int | None) -> str:
    h = " > ".join([filename] + [x for x in heading_path if x])
    return f"{h} [p.{page}]" if page else h
