# ragllm

用 RAG（檢索增強生成）做的文件問答系統：上傳 PDF、Word、PowerPoint、Excel 等文件，切段後存進向量資料庫，再用本機 LLM（Ollama）根據文件內容回答問題。介面用 Streamlit。

開發過程的討論紀錄在 [HackMD](https://hackmd.io/@mi2s/pdfllm)。

## 架構

- **rag_app**：Streamlit 介面（`rag_engine.py`、`pages/`），負責登入、上傳文件、問答與回饋
- **chromadb**：向量資料庫，存文件切段後的向量（embedding 用 `BAAI/bge-m3`，需要 CUDA）
- **database**：MySQL，存文件清單、問答與回饋紀錄（`databaseAPI.py`）
- **phpmyadmin**：管理 MySQL 用的網頁，<http://localhost:8505>
- **graph_rag**：Neo4j，給圖譜檢索用
- **LLM**：Ollama 上的 `qwen2:7b`、`llama3.1:8b` 或 `llama3:8b`（`tools/llms.py`），需另外安裝並先 `ollama pull`

## 執行方式

1. 複製設定檔，填入你自己的密碼：

   ```bash
   cp .env.example .env
   ```

2. 用 Docker 啟動全部服務：

   ```bash
   docker compose up -d
   ```

   介面在 <http://localhost:8501>。

3. 或是只用 Docker 跑資料庫，在本機跑介面：

   ```bash
   python3.11 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   docker compose up -d chromadb database
   bash start.sh
   ```

登入帳號在 `config.yaml`，預設是示範用的帳號，正式使用前請改掉。

## 設定

| 變數 | 用途 | 預設 |
| --- | --- | --- |
| `MYSQL_ROOT_PASSWORD` | MySQL root 密碼，也是程式連線用的密碼 | 必填 |
| `MYSQL_USER` / `MYSQL_PASSWORD` | MySQL 一般帳號 | `mi2s` / 必填 |
| `NEO4J_PASSWORD` | Neo4j 密碼 | 必填 |
| `DB_HOST` / `DB_PORT` | MySQL 位址 | `localhost` / `3306` |
| `CHROMA_HOST` / `CHROMA_PORT` | ChromaDB 位址 | `localhost` / `8000` |

`chromadb/chroma` 的映像檔固定在 1.5.9，和 `requirements.txt` 的 `chromadb` 版本對齊，避免新版伺服器和舊版用戶端不相容。

資料庫類服務（ChromaDB、MySQL、phpMyAdmin、Neo4j）的連接埠只開在本機 `127.0.0.1`，其他機器連不到；介面的 8501 仍對外開放。需要 Python 3.11 以上。
