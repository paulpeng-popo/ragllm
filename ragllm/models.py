"""bge-m3（dense + sparse）與 bge-reranker-v2-m3。在 M1 上用 MPS、fp16。
FlagEmbedding 在第一次使用時才載入，測試可換成假的實作。"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .config import settings

SPARSE_DIM = 250002          # bge-m3（XLM-R）詞表大小


def device() -> str:
    if settings.device != "auto":
        return settings.device
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


@dataclass
class Encoded:
    dense: list[float]
    sparse: dict[int, float]     # token id -> 權重


class Embedder:
    def __init__(self, model: str | None = None):
        from FlagEmbedding import BGEM3FlagModel
        dev = device()
        self.m = BGEM3FlagModel(model or settings.embed_model, use_fp16=dev != "cpu", devices=dev)

    def encode(self, texts: list[str], batch_size: int = 16) -> list[Encoded]:
        out = self.m.encode(texts, batch_size=batch_size, max_length=1024,
                            return_dense=True, return_sparse=True, return_colbert_vecs=False)
        return [Encoded(list(map(float, d)), {int(k): float(v) for k, v in s.items()})
                for d, s in zip(out["dense_vecs"], out["lexical_weights"])]


class Reranker:
    def __init__(self, model: str | None = None):
        from FlagEmbedding import FlagReranker
        dev = device()
        self.m = FlagReranker(model or settings.rerank_model, use_fp16=dev != "cpu", devices=dev)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        s = self.m.compute_score([[query, p] for p in passages], normalize=True, max_length=512)
        return [float(x) for x in (s if isinstance(s, list) else [s])]


@lru_cache(maxsize=1)
def embedder() -> Embedder:
    return Embedder()


@lru_cache(maxsize=1)
def reranker() -> Reranker:
    return Reranker()
