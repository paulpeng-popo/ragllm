"""檢索指標。hits 是排序好的來源名稱清單（第 0 個最相關）。"""
from __future__ import annotations

import math


def _dedupe(hits: list[str]) -> list[str]:
    seen, out = set(), []
    for h in hits:
        if h not in seen:
            seen.add(h)
            out.append(h)
    return out


def recall_at_k(hits: list[str], gold: list[str], k: int) -> float:
    """前 k 名是否出現任一正確來源（0 或 1）。"""
    return float(bool(set(_dedupe(hits)[:k]) & set(gold)))


def mrr_at_k(hits: list[str], gold: list[str], k: int) -> float:
    for rank, h in enumerate(_dedupe(hits)[:k], 1):
        if h in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(hits: list[str], gold: list[str], k: int) -> float:
    gold_set = set(gold)
    ranked = _dedupe(hits)[:k]
    dcg = sum(1.0 / math.log2(i + 2) for i, h in enumerate(ranked) if h in gold_set)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold_set), k)))
    return dcg / ideal if ideal else 0.0


def latest_top1(hits: list[str], gold: list[str]) -> float:
    """latest 題：第一名必須是最新的來源（gold 的第一個）。"""
    ranked = _dedupe(hits)
    return float(bool(ranked) and bool(gold) and ranked[0] == gold[0])


def coverage_at_k(hits: list[str], gold: list[str], k: int) -> float:
    """evolution 題：前 k 名涵蓋了多少比例的正確來源（各時間點）。"""
    if not gold:
        return 0.0
    return len(set(_dedupe(hits)[:k]) & set(gold)) / len(set(gold))


def refusal_scores(pairs: list[tuple[bool, bool]]) -> dict[str, float]:
    """pairs = [(應該拒答, 系統有拒答)]，回傳拒答的 precision / recall。"""
    tp = sum(1 for should, did in pairs if should and did)
    fp = sum(1 for should, did in pairs if not should and did)
    fn = sum(1 for should, did in pairs if should and not did)
    return {
        "refusal_precision": tp / (tp + fp) if tp + fp else 0.0,
        "refusal_recall": tp / (tp + fn) if tp + fn else 0.0,
    }
