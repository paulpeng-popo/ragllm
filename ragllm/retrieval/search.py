"""查詢流程：時間解析 → 三路候選（dense / sparse / 型號比對）→ RRF → rerank → 依問法整理。"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ..config import settings
from ..text import normalize
from .timeparse import TZ, TimeQuery, parse

_CODE = re.compile(r"[a-z0-9][a-z0-9.\-/_]*[0-9][a-z0-9.\-/_]*|[a-z]+-[a-z0-9]+", re.I)


def exact_terms(q_norm: str) -> list[str]:
    """抽出型號、編號這類英數字串（至少 3 個字元、含數字或連字號）。"""
    return sorted({t for t in _CODE.findall(q_norm) if len(t) >= 3})[:5]


def rrf(lists: list[list], k: int = 60, key=lambda r: r.chunk_id) -> list:
    score, first = {}, {}
    for lst in lists:
        for rank, r in enumerate(lst):
            kk = key(r)
            score[kk] = score.get(kk, 0.0) + 1.0 / (k + rank + 1)
            first.setdefault(kk, r)
    return [first[kk] for kk in sorted(score, key=lambda x: -score[x])]


def _age_days(sent_at: str | None, now: datetime) -> float | None:
    if not sent_at:
        return None
    try:
        return max((now - datetime.fromisoformat(sent_at)).total_seconds() / 86400, 0.0)
    except ValueError:
        return None


def recency_adjust(cands: list, now: datetime) -> None:
    """問題沒寫時間時，信件依新舊微調：一年前的信分數乘約 0.9，筆記與文件不調。"""
    for c in cands:
        age = _age_days(c.sent_at, now)
        if c.source == "gmail" and age is not None:
            c.final = c.rerank * (0.85 + 0.15 * math.exp(-age / 365))
        else:
            c.final = c.rerank


def pick_latest(cands: list, rel_ratio: float = 0.7) -> list:
    """latest：分數夠接近最高分的候選裡，最新的排第一，其餘照分數。"""
    if not cands:
        return cands
    best = max(c.rerank for c in cands)
    relevant = [c for c in cands if c.rerank >= best * rel_ratio and c.sent_at]
    if not relevant:
        return cands
    newest = max(relevant, key=lambda c: c.sent_at)
    return [newest] + [c for c in cands if c is not newest]


def timeline(cands: list, threshold: float, max_items: int = 6) -> list:
    """evolution：保留相關的各時間點，依日期由舊到新；最舊與最新一定留下。"""
    rel = [c for c in cands if c.rerank >= threshold and c.sent_at] or [c for c in cands if c.sent_at]
    rel.sort(key=lambda c: c.sent_at)
    if len(rel) <= max_items:
        return rel
    middle = sorted(rel[1:-1], key=lambda c: -c.rerank)[: max_items - 2]
    return sorted([rel[0], rel[-1], *middle], key=lambda c: c.sent_at)


@dataclass
class Candidate:
    chunk_id: int
    parent_id: int | None
    document_id: str
    filename: str
    external_id: str | None
    source: str
    kind: str
    page: int | None
    sent_at: str | None
    header: str
    text: str
    rerank: float = 0.0
    final: float = 0.0

    @property
    def source_key(self) -> str:
        """評估用的來源名稱：檔案是相對路徑，信件是 Message-ID。"""
        return self.external_id or self.filename


@dataclass
class SearchResult:
    question: str
    question_norm: str
    time: TimeQuery
    candidates: list[Candidate]
    refused: bool
    timings_ms: dict = field(default_factory=dict)


class Searcher:
    def __init__(self, store, embed=None, rerank=None):
        self.store, self._embed, self._rerank = store, embed, rerank

    @property
    def embed(self):
        if self._embed is None:
            from ..models import embedder
            self._embed = embedder()
        return self._embed

    @property
    def reranker(self):
        if self._rerank is None:
            from ..models import reranker
            self._rerank = reranker()
        return self._rerank

    def _gather(self, enc, terms, colls, tq: TimeQuery):
        df, dt = tq.date_from, tq.date_to
        d = self.store.search_dense(enc.dense, settings.topk_dense, colls, df, dt)
        s = self.store.search_sparse(enc.sparse, settings.topk_sparse, colls, df, dt)
        e = self.store.search_exact(terms, settings.topk_exact, colls, df, dt) if terms else []
        return rrf([d, s, e], settings.rrf_k)

    def search(self, question: str, collections: list[str] | None = None,
               now: datetime | None = None) -> SearchResult:
        t = {}
        t0 = time.perf_counter()
        now = now or datetime.now(TZ)
        qn = normalize(question)
        tq = parse(question, now, settings.recent_days)
        enc = self.embed.encode([qn])[0]
        t["encode"] = time.perf_counter() - t0
        terms = exact_terms(qn)
        fused = self._gather(enc, terms, collections, tq)
        if not fused and tq.has_range and tq.date_from and (tq.date_to - tq.date_from) <= timedelta(days=31):
            tq = TimeQuery(tq.intent, tq.date_to - timedelta(days=90), tq.date_to)   # 「最近」沒結果就放寬
            fused = self._gather(enc, terms, collections, tq)
        t["retrieve"] = time.perf_counter() - t0 - t["encode"]
        cands = [Candidate(r.chunk_id, r.parent_id, r.document_id, r.filename, r.external_id, r.source,
                           r.kind, r.page, r.sent_at, r.header, r.text)
                 for r in fused[: settings.rerank_candidates]]
        t1 = time.perf_counter()
        for c, s in zip(cands, self.reranker.score(qn, [f"{c.header}\n{c.text}" for c in cands])):
            c.rerank = s
        t["rerank"] = time.perf_counter() - t1
        refused = not cands or max(c.rerank for c in cands) < settings.refuse_threshold
        if tq.intent == "evolution":
            ordered = timeline(cands, settings.refuse_threshold)
            ordered += [c for c in sorted(cands, key=lambda c: -c.rerank) if c not in ordered]
        else:
            if tq.intent == "none":
                recency_adjust(cands, now)
            else:
                for c in cands:
                    c.final = c.rerank
            ordered = sorted(cands, key=lambda c: -c.final)
            if tq.intent == "latest":
                ordered = pick_latest(ordered)
        return SearchResult(question, qn, tq, ordered, refused,
                            {k: round(v * 1000, 1) for k, v in t.items()})
