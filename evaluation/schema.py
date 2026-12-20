"""評估題目格式。一行一題，存成 JSON Lines。"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

# kind 決定用哪些指標：
#   general      一般內容題
#   latest       「上次」「現在」：第一名必須是最新的那份來源
#   range        「最近」「去年」：答案來源要落在日期範圍內
#   evolution    「歷次」「之前 vs 現在」：要涵蓋各時間點的來源
#   unanswerable 資料裡沒有，應該拒答
KINDS = ("general", "latest", "range", "evolution", "unanswerable")


@dataclass
class Question:
    id: str
    question: str
    kind: str = "general"
    lang: str = "zh"                      # zh / en / mixed
    gold_sources: list[str] = field(default_factory=list)  # 檔名或 Gmail message id；latest 題第一個是最新的
    gold_dates: list[str] = field(default_factory=list)    # ISO 日期，與 gold_sources 一一對應（可省略）
    reference_answer: str = ""
    slices: list[str] = field(default_factory=list)        # 例：table、image、model_number
    origin: str = "manual"                                  # manual / synthetic / questions.json

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"{self.id}: kind 必須是 {KINDS} 之一，收到 {self.kind!r}")
        if self.kind != "unanswerable" and not self.gold_sources:
            raise ValueError(f"{self.id}: 需要至少一個 gold_sources")
        if self.gold_dates and len(self.gold_dates) != len(self.gold_sources):
            raise ValueError(f"{self.id}: gold_dates 與 gold_sources 數量不同")


def load(path: str | Path) -> list[Question]:
    questions = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                questions.append(Question(**json.loads(line)))
            except (TypeError, ValueError) as e:
                raise ValueError(f"{path}:{n}: {e}") from e
    ids = [q.id for q in questions]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"{path}: id 重複：{sorted(dup)}")
    return questions


def dump(questions: list[Question], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")
