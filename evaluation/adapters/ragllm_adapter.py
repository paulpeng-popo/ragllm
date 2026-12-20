"""新系統的檢索 adapter：python -m evaluation.run --retriever ragllm"""
from __future__ import annotations

import time

from .base import Hit, Result


class Ragllm:
    name = "ragllm"

    def __init__(self, collections=None):
        from ragllm.db.store import Store
        from ragllm.retrieval.search import Searcher
        self.searcher = Searcher(Store())
        self.colls = collections

    def retrieve(self, question: str, k: int) -> Result:
        t0 = time.perf_counter()
        res = self.searcher.search(question, self.colls)
        hits, seen = [], set()
        for c in res.candidates:
            if c.source_key not in seen:
                seen.add(c.source_key)
                hits.append(Hit(c.source_key, c.rerank, c.sent_at or ""))
        return Result(hits=hits[:k], refused=res.refused, latency_ms=(time.perf_counter() - t0) * 1000)
