# 評估（第 1 階段）

用一組固定題目量檢索品質，之後每個改動都跑一次比較。題庫和報表含個人資料，已在 .gitignore，只留在本機。

## 準備

1. 資料放在 `~/ragllm-data`：Markdown / 純文字 / PDF，Gmail 用 Google Takeout 匯出的 `.mbox` 也放這裡。
2. 安裝：`pip install sentence-transformers numpy pdfplumber`，並開著 Ollama（`ollama pull qwen2.5:7b`）。

## 步驟

```bash
# 1. 產生候選題（本機 Ollama 出題，資料不會送出去）
python -m evaluation.draft_questions --data-dir ~/ragllm-data --n 60 --threads 20

# 2. 逐題確認，收進正式題庫（目標 100 題：一般 70、時間題 30）
python -m evaluation.label

# 3. 自己補幾題「不可答」與「去年／最近」這類 range 題，直接編輯 evaluation/datasets/questions.jsonl

# 4. 量現況基準（重現舊版：1000 字切塊、只用 dense、門檻 0.4、取前 4）
python -m evaluation.run --dataset evaluation/datasets/questions.jsonl --retriever naive_dense

#    同樣做法但不套門檻、取滿 10 筆，看問題出在門檻還是排序
python -m evaluation.run --dataset evaluation/datasets/questions.jsonl --retriever naive_dense --topk
```

報表在 `evaluation/reports/`，有 markdown 和 JSON。

## 題型與指標

| kind | 用來測 | 主要指標 |
| --- | --- | --- |
| general | 一般內容題 | recall@5、mrr@10、ndcg@5 |
| latest | 「上次」「現在」 | latest_top1（第一名是最新那封） |
| range | 「最近」「去年」 | recall@5 |
| evolution | 「歷次」「之前 vs 現在」 | coverage@10（各時間點涵蓋比例） |
| unanswerable | 資料裡沒有 | 拒答 precision / recall |

題目格式見 `datasets/example.jsonl`。latest 題的 `gold_sources` 第一個必須是最新的來源。

## 測試

```bash
python -m unittest discover -s tests
```
