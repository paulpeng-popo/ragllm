"""FastAPI：uvicorn ragllm.api.main:app --port 8000（只綁 127.0.0.1）。"""
from __future__ import annotations

import json
import shutil
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from ..config import settings

app = FastAPI(title="ragllm", version="2.0")


@lru_cache(maxsize=1)
def get_store():
    from ..db.store import Store
    return Store()


@lru_cache(maxsize=1)
def get_qa():
    from ..service import QA
    return QA(get_store())


class QueryIn(BaseModel):
    question: str
    collections: list[str] | None = None
    stream: bool = True


class CollectionIn(BaseModel):
    name: str
    description: str | None = None


class FeedbackIn(BaseModel):
    query_log_id: int
    rating: int
    comment: str | None = None
    corrected_answer: str | None = None


def err(status: int, code: str, message: str):
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


@app.post("/v1/query")
def query(body: QueryIn, qa=Depends(get_qa)):
    if not body.question.strip():
        return err(400, "empty_question", "問題是空的")
    events = qa.stream(body.question, body.collections)
    if not body.stream:
        out = {}
        for ev, data in events:
            if ev != "token":
                out[ev] = data
        return out["done"] | {"sources": out["sources"], "route": out["route"]}

    def sse():
        for ev, data in events:
            payload = {"text": data} if ev == "token" else data
            yield f"event: {ev}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
    return StreamingResponse(sse(), media_type="text/event-stream")


@app.get("/v1/collections")
def collections(store=Depends(get_store)):
    return store.collections()


@app.post("/v1/collections")
def create_collection(body: CollectionIn, store=Depends(get_store)):
    return {"id": store.collection_id(body.name), "name": body.name}


@app.post("/v1/collections/{name}/documents", status_code=202)
def upload(name: str, file: UploadFile = File(...), store=Depends(get_store)):
    dest_dir = Path(settings.storage_dir).expanduser() / name
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / Path(file.filename or "upload").name
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"job_id": store.enqueue(str(dest), name), "path": str(dest)}


@app.get("/v1/documents")
def documents(collection_id: str | None = None, store=Depends(get_store)):
    return store.documents(collection_id)


@app.get("/v1/documents/{doc_id}/file")
def document_file(doc_id: str, store=Depends(get_store)):
    d = store.document(doc_id)
    root = Path(settings.data_dir).expanduser()
    path = Path(d["storage_path"]) if d and d["storage_path"] else (root / d["filename"] if d else None)
    if not d or not path or not path.exists():
        raise HTTPException(404, "找不到原檔")
    return FileResponse(path, media_type=d["mime"], filename=path.name)


@app.delete("/v1/documents/{doc_id}")
def delete_document(doc_id: str, store=Depends(get_store)):
    if not store.delete_document(doc_id):
        return err(404, "not_found", "找不到文件")
    return {"deleted": doc_id}


@app.get("/v1/jobs/{job_id}")
def job(job_id: int, store=Depends(get_store)):
    j = store.job(job_id)
    return j or err(404, "not_found", "找不到工作")


@app.post("/v1/feedback")
def feedback(body: FeedbackIn, store=Depends(get_store)):
    if body.rating not in (-1, 1):
        return err(400, "bad_rating", "rating 只能是 1 或 -1")
    fid = store.add_feedback(body.query_log_id, body.rating, body.comment, body.corrected_answer)
    if body.rating == 1 or body.corrected_answer:
        from ..ingest.pipeline import Ingestor
        from ..service import feedback_to_chunk
        feedback_to_chunk(store, Ingestor(store, table_summaries=False), body.query_log_id, body.corrected_answer)
    return {"id": fid}


@app.get("/v1/health")
def health():
    import urllib.request
    ok = {"db": False, "ollama": False}
    try:
        get_store().conn.execute("SELECT 1")
        ok["db"] = True
    except Exception:
        pass
    try:
        urllib.request.urlopen(f"{settings.ollama_url}/api/tags", timeout=3)
        ok["ollama"] = True
    except Exception:
        pass
    return ok
