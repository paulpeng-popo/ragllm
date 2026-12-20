"""從 JSON 檔重播檢索結果，給測試和離線比較用。
格式：{"<question id>": {"hits": ["來源A", "來源B"], "refused": false}}"""
from __future__ import annotations

import json

from .base import Hit, Result


class Replay:
    name = "replay"

    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            self.data = json.load(f)
        self.current_id = ""

    def retrieve(self, question: str, k: int) -> Result:
        row = self.data.get(self.current_id, {})
        hits = [Hit(s, 1.0 - i * 0.01) for i, s in enumerate(row.get("hits", []))][:k]
        return Result(hits=hits, refused=bool(row.get("refused", False)))
