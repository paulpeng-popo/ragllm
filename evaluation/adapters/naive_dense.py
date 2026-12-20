"""重現舊版做法的基準：1000 字一塊、重疊 100、只用 bge-m3 dense 向量、
相似度門檻 0.4、取前 4（與 chromaAPI.search_collection 相同設定）。

在新的資料（~/ragllm-data）上跑，才能和新系統用同一份資料比較。
需要：pip install sentence-transformers numpy
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

from ..corpus import iter_docs
from .base import Hit, Result

CHUNK, OVERLAP = 1000, 100


def _chunks(text: str) -> list[str]:
    step = CHUNK - OVERLAP
    return [text[i:i + CHUNK] for i in range(0, max(len(text), 1), step) if text[i:i + CHUNK].strip()]


def _device() -> str:
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


class NaiveDense:
    name = "naive_dense"

    def __init__(self, data_dir: str, as_is: bool = True, threshold: float = 0.4,
                 cache_dir: str = "evaluation/.cache", model: str = "BAAI/bge-m3"):
        import numpy as np
        from sentence_transformers import SentenceTransformer

        self.np = np
        self.as_is, self.threshold = as_is, threshold
        self.model = SentenceTransformer(model, device=_device())
        self.sources, self.dates, texts = [], [], []
        for d in iter_docs(data_dir):
            for c in _chunks(d.text):
                self.sources.append(d.source)
                self.dates.append(d.date)
                texts.append(c)
        if not texts:
            raise SystemExit(f"{data_dir} 裡沒有可讀的檔案")
        key = hashlib.sha256(("\0".join(texts) + model).encode()).hexdigest()[:16]
        cache = Path(cache_dir) / f"naive_{key}.npy"
        if cache.exists():
            self.emb = np.load(cache)
        else:
            self.emb = self.model.encode(texts, batch_size=16, normalize_embeddings=True,
                                         show_progress_bar=True).astype("float32")
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.emb)

    def retrieve(self, question: str, k: int) -> Result:
        t0 = time.perf_counter()
        q = self.model.encode([question], normalize_embeddings=True)[0]
        scores = self.emb @ q
        order = self.np.argsort(-scores)
        limit = 4 if self.as_is else k
        hits = []
        for i in order[: limit * 5]:
            if self.as_is and scores[i] < self.threshold:
                break
            hits.append(Hit(self.sources[i], float(scores[i]), self.dates[i]))
            if len(hits) >= limit:
                break
        return Result(hits=hits, refused=not hits, latency_ms=(time.perf_counter() - t0) * 1000)
