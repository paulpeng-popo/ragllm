# ragllm v2：個人知識庫 + Gmail 搜尋

舊版程式（rag_engine.py、pages/ 等）先保留，確認新版達標後再刪。

## 在 MacBook Pro M1 上啟動

```bash
# 1. 環境
uv venv && source .venv/bin/activate
uv pip install -e ".[mac,gmail,eval]"
ollama pull qwen2.5:7b && ollama pull qwen2.5vl:7b
export OLLAMA_MAX_LOADED_MODELS=1        # 匯入跑視覺模型時自動卸下 7B

# 2. 資料庫（只有這個用 Docker）
echo "RAGLLM_DB_PASSWORD=換成你的密碼" >> .env
echo "RAGLLM_DATABASE_URL=postgresql://ragllm:換成你的密碼@localhost:5432/ragllm" >> .env
docker compose -f compose.ragllm.yaml up -d
ragllm db init

# 3. 匯入 ~/ragllm-data（筆記、PDF、Word、PPT、Excel、圖片、Gmail 匯出的 .mbox）
ragllm ingest ~/ragllm-data --collection personal

# 4. Gmail 增量同步（要先在 Google Cloud 建桌面版 OAuth 用戶端，credentials.json 放 ~/.config/ragllm/）
ragllm gmail sync

# 5. 問答
ragllm ask "上次網路帳單是多少？"
uvicorn ragllm.api.main:app --host 127.0.0.1 --port 8000
ragllm worker                 # 另開視窗，處理網頁上傳
streamlit run ui/app.py       # 另開視窗
```

## 量測

```bash
python -m evaluation.run --dataset evaluation/datasets/questions.jsonl --retriever naive_dense   # 舊做法基準
python -m evaluation.run --dataset evaluation/datasets/questions.jsonl --retriever ragllm        # 新系統
```

## 結構

| 目錄 | 內容 |
| --- | --- |
| ragllm/ingest | 解析（parsers/）、切塊（chunker.py）、信件（mail.py）、匯入流程（pipeline.py） |
| ragllm/retrieval | 時間解析（timeparse.py）、三路檢索 + rerank + 最新／時間線（search.py） |
| ragllm/generation | context、prompt、引用檢查、Ollama 串流 |
| ragllm/db | schema（migrations/）與存取（store.py） |
| ragllm/api | FastAPI |
| ui | Streamlit，只呼叫 API |
| evaluation | 題庫、指標、基準 |

## 測試

```bash
python -m unittest discover -s tests -t .
```
