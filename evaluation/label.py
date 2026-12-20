"""逐題確認候選題，通過的寫進正式題庫。

  python -m evaluation.label --candidates evaluation/datasets/candidates.jsonl \
      --out evaluation/datasets/questions.jsonl

按鍵：y 收、e 改題目再收、k 改題型（general/latest/range/evolution）、n 丟掉、q 存檔離開
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .schema import Question, dump, load


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="evaluation/datasets/candidates.jsonl")
    ap.add_argument("--out", default="evaluation/datasets/questions.jsonl")
    args = ap.parse_args(argv)

    out = Path(args.out)
    kept = load(out) if out.exists() else []
    seen = {q.question for q in kept}
    next_id = len(kept) + 1
    cands = [json.loads(l) for l in open(args.candidates, encoding="utf-8") if l.strip()]
    todo = [c for c in cands if c["question"] not in seen]
    print(f"已收 {len(kept)} 題，待看 {len(todo)} 題")

    for c in todo:
        print("\n" + "=" * 60)
        print(f"[{c['kind']}] {c['question']}")
        print(f"參考答案：{c.get('reference_answer', '')}")
        for s, d in zip(c["gold_sources"], c.get("gold_dates") or [""] * len(c["gold_sources"])):
            print(f"  來源：{s}  {d}")
        key = input("y/e/k/n/q > ").strip().lower()
        if key == "q":
            break
        if key == "n":
            continue
        if key == "e":
            c["question"] = input("新題目：").strip() or c["question"]
        if key == "k":
            c["kind"] = input("題型：").strip() or c["kind"]
        kept.append(Question(id=f"q{next_id:03d}", **{k: v for k, v in c.items() if k != "id"}))
        next_id += 1
    dump(kept, out)
    print(f"共 {len(kept)} 題，存到 {out}")


if __name__ == "__main__":
    main()
