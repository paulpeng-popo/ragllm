from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Hit:
    source: str
    score: float
    date: str = ""


@dataclass
class Result:
    hits: list[Hit] = field(default_factory=list)
    refused: bool = False      # 系統判定「資料不足」
    latency_ms: float = 0.0


class Retriever(Protocol):
    name: str

    def retrieve(self, question: str, k: int) -> Result: ...
