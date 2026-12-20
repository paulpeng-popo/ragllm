"""單一文件的完整匯入：解析 → 正規化 → 切塊 → embedding → 寫入。可重入：內容沒變就跳過。"""
from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
from pathlib import Path

from ..config import settings
from ..text import Tokenizer, lang_of, normalize
from .blocks import Block, ParsedDoc
from .chunker import Chunker, header_for
from .mail import Mail, read_mbox
from .parsers import SUPPORTED, parse_file

log = logging.getLogger("ragllm.ingest")

TABLE_PROMPT = "用繁體中文寫 120 字以內的表格摘要：主題、欄位、可以用來回答什麼問題。只輸出摘要。\n\n{table}"


def summarize_table(md: str) -> str:
    body = json.dumps({"model": settings.llm_model, "prompt": TABLE_PROMPT.format(table=md[:4000]),
                       "stream": False, "options": {"temperature": 0}}).encode()
    req = urllib.request.Request(f"{settings.ollama_url}/api/generate", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read()).get("response", "").strip()
    except Exception:
        return ""


def mail_to_doc(m: Mail) -> ParsedDoc:
    text = f"主旨：{m.title}\n寄件者：{m.sender}\n日期：{m.date}\n\n{m.body}"
    return ParsedDoc(filename=m.title or "(無主旨)", mime="message/rfc822", blocks=[Block("text", text)],
                     source="gmail", external_id=m.source, thread_key=m.thread, sent_at=m.date,
                     raw_bytes=text.encode())


class Ingestor:
    def __init__(self, store, embed=None, tok: Tokenizer | None = None, table_summaries: bool = True):
        self.store = store
        self._embed = embed
        self.tok = tok or Tokenizer(settings.embed_model)
        self.chunker = Chunker(self.tok, settings.child_tokens, settings.child_max, settings.child_overlap,
                               settings.parent_max_tokens)
        self.table_summaries = table_summaries

    @property
    def embed(self):
        if self._embed is None:
            from ..models import embedder
            self._embed = embedder()
        return self._embed

    def build_rows(self, doc: ParsedDoc):
        parents = self.chunker.parents(doc.blocks)
        children = self.chunker.children(parents)
        items = []
        for ch in children:
            p = parents[ch.parent_index]
            items.append((ch.parent_index, ch.kind if doc.source != "gmail" else "mail", ch.page, ch.text,
                          header_for(doc.filename, p.heading_path, ch.page), ch.meta))
            if ch.kind == "table" and self.table_summaries:
                s = summarize_table(ch.text)
                if s:
                    items.append((ch.parent_index, "table_summary", ch.page, s,
                                  header_for(doc.filename, p.heading_path, ch.page), ch.meta))
        first = next((b.text for b in doc.blocks if b.kind == "heading"), "")
        body = " ".join(b.text for b in doc.blocks if b.kind != "heading")[:600]
        items.append((None, "doc_card", None, f"{doc.filename}\n{first}\n{body}".strip(), doc.filename, {}))
        enc = self.embed.encode([f"{h}\n{normalize(t)}" for _, _, _, t, h, _ in items])
        rows = [{"parent_index": pi, "kind": kind, "page": page, "lang": lang_of(text), "text": text,
                 "text_norm": normalize(text), "header": header, "tokens": self.tok.count(text),
                 "dense": e.dense, "sparse": e.sparse, "meta": meta}
                for (pi, kind, page, text, header, meta), e in zip(items, enc)]
        return parents, rows

    def ingest_doc(self, doc: ParsedDoc, collection: str) -> tuple[str, str]:
        """回傳 (狀態, document_id)。狀態：new / updated / unchanged / failed。"""
        coll = self.store.collection_id(collection)
        sha = hashlib.sha256(doc.raw_bytes or b"").hexdigest()
        found = self.store.find_document(coll, sha, doc.filename, doc.external_id or None)
        if found and found[1] == sha:
            return "unchanged", found[0]
        if found and doc.source == "gmail":          # 舊信只新增、不覆蓋
            return "unchanged", found[0]
        try:
            parents, rows = self.build_rows(doc)
            if not rows:
                return "unchanged", ""
            doc_id = self.store.write_document(coll, doc, sha, parents, rows, found[0] if found else None)
            return ("updated" if found else "new"), doc_id
        except Exception as e:                        # 單一檔案失敗不中斷整批
            log.exception("匯入失敗：%s", doc.filename)
            self.store.mark_failed(coll, doc, sha, f"{type(e).__name__}: {e}")
            return "failed", ""

    def ingest_path(self, path: Path, root: Path, collection: str) -> list[tuple[str, str]]:
        rel = str(path.relative_to(root)) if path.is_relative_to(root) else path.name
        if path.suffix.lower() == ".mbox":
            return [self.ingest_doc(mail_to_doc(m), collection) for m in read_mbox(path)]
        try:
            doc = parse_file(path, rel)
        except Exception as e:
            log.exception("解析失敗：%s", rel)
            return [("failed", str(e))]
        return [self.ingest_doc(doc, collection)] if doc else []

    def ingest_folder(self, root: str | Path, collection: str = "default") -> dict[str, int]:
        root = Path(root).expanduser()
        stats: dict[str, int] = {}
        for p in sorted(root.rglob("*")):
            if not p.is_file() or any(part.startswith(".") for part in p.relative_to(root).parts):
                continue
            if p.suffix.lower() not in SUPPORTED and p.suffix.lower() != ".mbox":
                continue
            for status, _ in self.ingest_path(p, root, collection):
                stats[status] = stats.get(status, 0) + 1
            log.info("%s %s", p.relative_to(root), stats)
        return stats
