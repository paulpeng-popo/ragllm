from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Block:
    """解析器的輸出單位。kind: heading / text / table / image / slide。"""
    kind: str
    text: str
    page: int | None = None
    level: int = 0                       # heading 層級 1..6
    meta: dict = field(default_factory=dict)


@dataclass
class ParsedDoc:
    filename: str                        # 檔案：相對 data_dir 的路徑；信件：主旨
    mime: str
    blocks: list[Block]
    source: str = "file"                 # file / gmail
    external_id: str = ""                # 信件：RFC Message-ID
    thread_key: str = ""
    sent_at: str = ""                    # ISO 8601；檔案用 frontmatter date 或修改時間
    page_count: int | None = None
    raw_bytes: bytes | None = None       # 計算 sha256 用
