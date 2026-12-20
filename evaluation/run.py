"""跑評估並產生報表。

  python -m evaluation.run --dataset evaluation/datasets/questions.jsonl \
      --retriever naive_dense --data-dir ~/ragllm-data
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from . import metrics as M
from .schema import Question, load


def build(name: str, args):
    if name == "naive_dense":
        from .adapters.naive_dense import NaiveDense
        return NaiveDense(args.data_dir, as_is=not args.topk)
    if name == "ragllm":
        from .adapters.ragllm_adapter import Ragllm
        return Ragllm()
    if name == "replay":
        from .adapters.replay import Replay
        return Replay(args.replay)
    raise SystemExit(f"未知的 retriever：{name}")


def score_one(q: Question, hits: list[str], refused: bool) -> dict[str, float]:
    if q.kind == "unanswerable":
        return {}
    s = {
        "recall@5": M.recall_at_k(hits, q.gold_sources, 5),
        "recall@10": M.recall_at_k(hits, q.gold_sources, 10),
        "mrr@10": M.mrr_at_k(hits, q.gold_sources, 10),
        "ndcg@5": M.ndcg_at_k(hits, q.gold_sources, 5),
    }
    if q.kind == "latest":
        s["latest_top1"] = M.latest_top1(hits, q.gold_sources)
    if q.kind == "evolution":
        s["coverage@10"] = M.coverage_at_k(hits, q.gold_sources, 10)
    return s


def evaluate(questions: list[Question], retriever, k: int = 10) -> dict:
    rows, refusals, latencies = [], [], []
    for q in questions:
        if hasattr(retriever, "current_id"):
            retriever.current_id = q.id
        r = retriever.retrieve(q.question, k)
        hits = [h.source for h in r.hits]
        latencies.append(r.latency_ms)
        refusals.append((q.kind == "unanswerable", r.refused))
        rows.append({"id": q.id, "kind": q.kind, "lang": q.lang, "hits": hits[:k],
                     "refused": r.refused, "scores": score_one(q, hits, r.refused)})

    def agg(group: list[dict]) -> dict[str, float]:
        acc = defaultdict(list)
        for row in group:
            for m, v in row["scores"].items():
                acc[m].append(v)
        return {m: round(sum(v) / len(v), 3) for m, v in acc.items()} | {"n": len(group)}

    by = lambda key: {v: agg([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
    lat = sorted(latencies)
    return {
        "overall": agg([r for r in rows if r["kind"] != "unanswerable"]),
        "by_kind": by("kind"),
        "by_lang": by("lang"),
        "refusal": M.refusal_scores(refusals),
        "latency_ms": {"p50": round(statistics.median(lat), 1) if lat else 0,
                       "p95": round(lat[int(0.95 * (len(lat) - 1))], 1) if lat else 0},
        "rows": rows,
    }


def to_markdown(name: str, report: dict) -> str:
    cols = ["n", "recall@5", "recall@10", "mrr@10", "ndcg@5", "latest_top1", "coverage@10"]
    out = [f"# 評估報表：{name}", "", f"產生時間：{datetime.now().isoformat(timespec='seconds')}", ""]
    out += ["| 分組 | " + " | ".join(cols) + " |", "|" + " --- |" * (len(cols) + 1)]

    def line(label, d):
        return f"| {label} | " + " | ".join(str(d.get(c, "")) for c in cols) + " |"

    out.append(line("全部", report["overall"]))
    for k, d in report["by_kind"].items():
        out.append(line(f"kind={k}", d))
    for k, d in report["by_lang"].items():
        out.append(line(f"lang={k}", d))
    r = report["refusal"]
    out += ["", f"拒答 precision {r['refusal_precision']:.2f}、recall {r['refusal_recall']:.2f}",
            f"檢索延遲 p50 {report['latency_ms']['p50']} ms、p95 {report['latency_ms']['p95']} ms"]
    return "\n".join(out) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--retriever", default="naive_dense")
    ap.add_argument("--data-dir", default="~/ragllm-data")
    ap.add_argument("--replay", help="replay 用的 JSON")
    ap.add_argument("--topk", action="store_true", help="naive_dense 不套門檻、取滿 k 筆")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="evaluation/reports")
    args = ap.parse_args(argv)

    questions = load(args.dataset)
    retriever = build(args.retriever, args)
    report = evaluate(questions, retriever, args.k)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y%m%d_%H%M}_{retriever.name}"
    (out / f"{stem}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    md = to_markdown(retriever.name, report)
    (out / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
