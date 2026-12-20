"""從本機資料產生「候選題」，再用 label.py 人工確認。全部在本機跑，用本機 Ollama。

  python -m evaluation.draft_questions --data-dir ~/ragllm-data --n 60 \
      --out evaluation/datasets/candidates.jsonl

會產生三種候選：
  general   隨機抽文件段落，請 LLM 出一題中文、一題英文
  latest    同一主旨有 2 封以上的信，問最新那封的內容（gold = 最新一封）
  evolution 同一主旨有 3 封以上的信，問前後怎麼變（gold = 依時間排序的各封）
"""
from __future__ import annotations

import argparse
import json
import random
import urllib.request
from collections import defaultdict

from .corpus import Doc, iter_docs

PROMPT_GENERAL = """以下是一段資料。請出一個只靠這段資料就能回答的問題，並給出簡短答案。
問題用{lang}寫，像使用者平常會問的口吻，不要提到「這段資料」。
只輸出 JSON：{{"question": "...", "answer": "..."}}

資料：
{text}"""

PROMPT_LATEST = """以下是同一件事依時間排列的幾封信，最後一封最新。
請出一個問「最新狀況」的問題（用「上次」「現在」「最新」這類說法），答案要以最後一封為準。
只輸出 JSON：{{"question": "...", "answer": "..."}}

{text}"""

PROMPT_EVOLUTION = """以下是同一件事依時間排列的幾封信。
請出一個問「前後怎麼變」的問題（例如「之前是怎樣、現在是怎樣」「歷次的變化」），答案要列出各時間點。
只輸出 JSON：{{"question": "...", "answer": "..."}}

{text}"""


def ask(prompt: str, model: str, host: str) -> dict | None:
    body = json.dumps({"model": model, "prompt": prompt, "stream": False, "format": "json",
                       "options": {"temperature": 0.3}}).encode()
    req = urllib.request.Request(f"{host}/api/generate", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(json.loads(r.read())["response"])
        return data if data.get("question") else None
    except Exception as e:
        print("  略過：", e)
        return None


def _thread_text(msgs: list[Doc], limit: int = 1200) -> str:
    return "\n\n---\n\n".join(m.text[:limit] for m in msgs)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/ragllm-data")
    ap.add_argument("--n", type=int, default=60, help="general 候選數")
    ap.add_argument("--threads", type=int, default=20, help="latest / evolution 各取幾個信串")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--out", default="evaluation/datasets/candidates.jsonl")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    rnd = random.Random(args.seed)

    docs = list(iter_docs(args.data_dir))
    print(f"讀到 {len(docs)} 份文件／信件")
    cands = []

    pool = [d for d in docs if len(d.text) > 200]
    for i, d in enumerate(rnd.sample(pool, min(args.n, len(pool)))):
        start = rnd.randrange(0, max(1, len(d.text) - 1500))
        lang = "中文" if i % 3 else "英文"
        r = ask(PROMPT_GENERAL.format(lang=lang, text=d.text[start:start + 1500]), args.model, args.host)
        if r:
            cands.append({"kind": "general", "lang": "zh" if lang == "中文" else "en",
                          "question": r["question"], "reference_answer": r.get("answer", ""),
                          "gold_sources": [d.source], "gold_dates": [d.date] if d.date else []})

    threads = defaultdict(list)
    for d in docs:
        if d.kind == "mail" and d.thread and d.date:
            threads[d.thread].append(d)
    multi = [sorted(v, key=lambda m: m.date) for v in threads.values() if len(v) >= 2]
    rnd.shuffle(multi)
    for msgs in multi[: args.threads]:
        r = ask(PROMPT_LATEST.format(text=_thread_text(msgs[-4:])), args.model, args.host)
        if r:
            newest = msgs[-1]
            cands.append({"kind": "latest", "lang": "zh", "question": r["question"],
                          "reference_answer": r.get("answer", ""),
                          "gold_sources": [newest.source], "gold_dates": [newest.date]})
    for msgs in [m for m in multi if len(m) >= 3][: args.threads]:
        r = ask(PROMPT_EVOLUTION.format(text=_thread_text(msgs[-5:], 800)), args.model, args.host)
        if r:
            picked = msgs[-5:]
            cands.append({"kind": "evolution", "lang": "zh", "question": r["question"],
                          "reference_answer": r.get("answer", ""),
                          "gold_sources": [m.source for m in reversed(picked)],
                          "gold_dates": [m.date for m in reversed(picked)]})

    with open(args.out, "w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(c | {"origin": "synthetic"}, ensure_ascii=False) + "\n")
    print(f"寫出 {len(cands)} 題候選到 {args.out}，接著跑 python -m evaluation.label")


if __name__ == "__main__":
    main()
