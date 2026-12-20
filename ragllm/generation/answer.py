"""組 context、呼叫 Ollama、檢查引用。"""
from __future__ import annotations

import json
import re
import urllib.request
from datetime import datetime
from typing import Iterator

from ..config import settings

SYSTEM = """你是使用者的個人資料助理。只根據提供的資料回答，用繁體中文（問題是英文就用英文）。
規則：
- 每個事實句後面標出處 [n]，n 是資料編號。
- 資料不足就說「資料不足」，不要猜。
- 今天是 {today}。資料都附日期，回答要寫出依據的日期，例如「根據 2026-11-03 的信」。
{intent_rule}"""

INTENT_RULES = {
    "latest": "- 問的是最新狀況：以日期最新的資料為準；若舊資料不同，可一句帶過舊的說法。",
    "evolution": "- 問的是前後變化：依日期由舊到新列出每個時間點的狀況，最後一句說明現在與之前的差別。",
    "range": "- 只使用落在問題時間範圍內的資料。",
    "none": "",
}


def build_context(cands, parents: dict[int, dict], max_parents: int, max_tokens: int, count) -> list[dict]:
    """依候選順序取不重複的 parent；超過 token 上限就停。回傳編號好的資料。"""
    out, seen, used = [], set(), 0
    for c in cands:
        key = c.parent_id or ("chunk", c.chunk_id)
        if key in seen:
            continue
        text = parents.get(c.parent_id, {}).get("text", c.text) if c.parent_id else c.text
        n = count(text)
        if out and used + n > max_tokens:
            break
        seen.add(key)
        used += n
        out.append({"n": len(out) + 1, "document_id": c.document_id, "filename": c.filename,
                    "source_key": c.source_key, "page": c.page, "kind": c.kind,
                    "date": (c.sent_at or "")[:10], "score": round(c.rerank, 3), "text": text})
        if len(out) >= max_parents:
            break
    return out


def messages(question: str, sources: list[dict], intent: str, today: datetime) -> list[dict]:
    docs = "\n\n".join(f"[{s['n']}] {s['filename']}（{s['date'] or '無日期'}"
                       f"{'，p.' + str(s['page']) if s['page'] else ''}）\n{s['text']}" for s in sources)
    return [{"role": "system", "content": SYSTEM.format(today=today.date().isoformat(),
                                                       intent_rule=INTENT_RULES.get(intent, ""))},
            {"role": "user", "content": f"資料：\n\n{docs}\n\n問題：{question}"}]


_CITE = re.compile(r"\[(\d+)\]")


def clean_citations(answer: str, n_sources: int) -> tuple[str, list[int]]:
    """移除超出範圍的 [n]，回傳 (清理後答案, 有用到的編號)。"""
    used = sorted({int(x) for x in _CITE.findall(answer) if 1 <= int(x) <= n_sources})
    cleaned = _CITE.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= n_sources else "", answer)
    return cleaned, used


def chat_stream(msgs: list[dict], model: str | None = None) -> Iterator[str]:
    body = json.dumps({"model": model or settings.llm_model, "messages": msgs, "stream": True,
                       "options": {"temperature": 0, "num_ctx": 8192}}).encode()
    req = urllib.request.Request(f"{settings.ollama_url}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if line.strip():
                d = json.loads(line)
                if d.get("message", {}).get("content"):
                    yield d["message"]["content"]
                if d.get("done"):
                    break
