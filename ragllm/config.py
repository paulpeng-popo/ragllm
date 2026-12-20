"""設定：環境變數或 .env（前綴 RAGLLM_）。密碼只放 .env。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _env(name: str, default):
    raw = os.environ.get(f"RAGLLM_{name}")
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.lower() in ("1", "true", "yes")
    return type(default)(raw)


@dataclass
class Settings:
    database_url: str = "postgresql://ragllm:ragllm@localhost:5432/ragllm"
    data_dir: str = "~/ragllm-data"
    storage_dir: str = "~/ragllm-data/.uploads"
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b"
    vlm_model: str = "qwen2.5vl:7b"
    embed_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    device: str = "auto"                 # auto / mps / cuda / cpu
    child_tokens: int = 256
    child_max: int = 384
    child_overlap: int = 32
    parent_max_tokens: int = 1500
    topk_dense: int = 40
    topk_sparse: int = 40
    topk_exact: int = 20
    rrf_k: int = 60
    rerank_candidates: int = 20
    context_parents: int = 6
    context_max_tokens: int = 6000
    refuse_threshold: float = 0.3
    hnsw_ef_search: int = 100
    recent_days: int = 30
    gmail_credentials: str = "~/.config/ragllm/credentials.json"
    gmail_token: str = "~/.config/ragllm/token.json"
    gmail_query: str = "newer_than:3y -category:promotions -in:spam -in:trash"
    use_vlm: bool = True
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "Settings":
        _load_dotenv()
        s = cls()
        for name in s.__dataclass_fields__:
            if name != "extra":
                setattr(s, name, _env(name.upper(), getattr(s, name)))
        return s


settings = Settings.load()
