"""問答服務：API 與 CLI 共用。"""
from __future__ import annotations

import time
from datetime import datetime
from typing import Callable, Iterator

from .config import settings
from .generation.answer import build_context, chat_stream, clean_citations, messages
from .retrieval.search import Searcher
from .retrieval.timeparse import TZ
from .text import Tokenizer

REFUSAL = "資料不足，找不到能回答這個問題的內容。"


class QA:
    def __init__(self, store, searcher: Searcher | None = None, chat: Callable = chat_stream,
                 tok: Tokenizer | None = None):
        self.store = store
        self.searcher = searcher or Searcher(store)
        self.chat = chat
        self.tok = tok or Tokenizer()

    def stream(self, question: str, collections: list[str] | None = None,
               now: datetime | None = None) -> Iterator[tuple[str, object]]:
        """產生 (事件, 資料)：route、sources、token…、done。"""
        now = now or datetime.now(TZ)
        coll_ids = [self.store.collection_id(c) for c in collections] if collections else None
        res = self.searcher.search(question, coll_ids, now)
        yield "route", {"intent": res.time.intent,
                        "date_from": res.time.date_from.isoformat() if res.time.date_from else None,
                        "date_to": res.time.date_to.isoformat() if res.time.date_to else None}
        parents = self.store.parents_by_id([c.parent_id for c in res.candidates if c.parent_id])
        sources = build_context(res.candidates, parents, settings.context_parents,
                                settings.context_max_tokens, self.tok.count)
        yield "sources", [{k: v for k, v in s.items() if k != "text"} | {"snippet": s["text"][:200]}
                          for s in sources]
        t0 = time.perf_counter()
        if res.refused:
            answer, used = REFUSAL, []
            yield "token", answer
        else:
            parts = []
            for tok in self.chat(messages(question, sources, res.time.intent, now)):
                parts.append(tok)
                yield "token", tok
            answer, used = clean_citations("".join(parts), len(sources))
        timings = res.timings_ms | {"generate": round((time.perf_counter() - t0) * 1000, 1)}
        qid = self.store.log_query(
            question=question, question_norm=res.question_norm, intent="refused" if res.refused else res.time.intent,
            date_from=res.time.date_from, date_to=res.time.date_to,
            candidates=[{"chunk_id": c.chunk_id, "rerank": round(c.rerank, 4)} for c in res.candidates],
            answer=answer, citations=used, model=settings.llm_model, timings_ms=timings)
        yield "done", {"query_log_id": qid, "answer": answer, "citations": used, "timings_ms": timings}

    def answer(self, question: str, collections: list[str] | None = None) -> dict:
        out = {}
        for ev, data in self.stream(question, collections):
            if ev in ("route", "sources", "done"):
                out[ev] = data
        return out["done"] | {"sources": out["sources"], "route": out["route"]}


def feedback_to_chunk(store, ingestor, query_log_id: int, corrected: str | None) -> str | None:
    """正評或有修正答案的回饋，變成 _feedback collection 裡的一份文件，參與一般檢索。"""
    from .ingest.blocks import Block, ParsedDoc
    log = store.query_log(query_log_id)
    if not log:
        return None
    text = f"問題：{log['question']}\n人工確認的答案：{corrected or log['answer']}"
    doc = ParsedDoc(filename=f"人工校正 #{query_log_id}", mime="text/plain", blocks=[Block("text", text)],
                    source="feedback", external_id=f"feedback://{query_log_id}",
                    sent_at=datetime.now(TZ).isoformat(), raw_bytes=text.encode())
    status, doc_id = ingestor.ingest_doc(doc, "_feedback")
    return doc_id or None
