"""Postgres 存取。舊信件只新增不更新；同一份檔案內容變了才整份重建（單一 transaction）。"""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..config import settings
from ..models import SPARSE_DIM

MIGRATIONS = Path(__file__).parent / "migrations"


@dataclass
class Row:
    chunk_id: int
    parent_id: int | None
    document_id: str
    filename: str
    external_id: str | None
    thread_key: str | None
    source: str
    kind: str
    page: int | None
    sent_at: str | None
    header: str
    text: str
    score: float


class Store:
    def __init__(self, url: str | None = None):
        import psycopg
        from pgvector.psycopg import register_vector

        self.conn = psycopg.connect(url or settings.database_url, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)

    # ---------- schema ----------
    def migrate(self) -> None:
        for f in sorted(MIGRATIONS.glob("*.sql")):
            self.conn.execute(f.read_text(encoding="utf-8"))

    @contextmanager
    def tx(self):
        with self.conn.transaction():
            yield self.conn

    # ---------- collections / documents ----------
    def collection_id(self, name: str) -> str:
        row = self.conn.execute(
            "INSERT INTO collections(name) VALUES (%s) ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name "
            "RETURNING id", (name,)).fetchone()
        return str(row[0])

    def collections(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT c.id, c.name, c.description, count(d.id) FROM collections c "
            "LEFT JOIN documents d ON d.collection_id = c.id GROUP BY c.id ORDER BY c.name").fetchall()
        return [{"id": str(r[0]), "name": r[1], "description": r[2], "documents": r[3]} for r in rows]

    def find_document(self, coll: str, sha: str, filename: str, external_id: str | None):
        if external_id:
            row = self.conn.execute("SELECT id, sha256 FROM documents WHERE collection_id=%s AND external_id=%s",
                                    (coll, external_id)).fetchone()
        else:
            row = self.conn.execute(
                "SELECT id, sha256 FROM documents WHERE collection_id=%s AND source='file' AND filename=%s",
                (coll, filename)).fetchone()
        if row is None:
            row = self.conn.execute("SELECT id, sha256 FROM documents WHERE collection_id=%s AND sha256=%s",
                                    (coll, sha)).fetchone()
        return (str(row[0]), row[1].strip()) if row else None

    def documents(self, coll: str | None = None) -> list[dict]:
        q = ("SELECT id, collection_id, source, filename, external_id, sent_at, status, error, updated_at "
             "FROM documents" + (" WHERE collection_id=%s" if coll else "") + " ORDER BY updated_at DESC")
        rows = self.conn.execute(q, (coll,) if coll else ()).fetchall()
        keys = ["id", "collection_id", "source", "filename", "external_id", "sent_at", "status", "error", "updated_at"]
        return [{k: (str(v) if v is not None and k in ("id", "collection_id", "sent_at", "updated_at") else v)
                 for k, v in zip(keys, r)} for r in rows]

    def document(self, doc_id: str) -> dict | None:
        r = self.conn.execute("SELECT id, filename, storage_path, mime FROM documents WHERE id=%s",
                              (doc_id,)).fetchone()
        return {"id": str(r[0]), "filename": r[1], "storage_path": r[2], "mime": r[3]} if r else None

    def delete_document(self, doc_id: str) -> bool:
        return self.conn.execute("DELETE FROM documents WHERE id=%s", (doc_id,)).rowcount > 0

    def write_document(self, coll: str, doc, sha: str, parents: list, rows: list[dict],
                       existing_id: str | None = None) -> str:
        """rows: 每個 chunk 的 dict（parent_index, kind, page, lang, text, text_norm, header,
        tokens, dense, sparse, meta）。parent_index 為 None 表示 doc_card。"""
        from pgvector import HalfVector, SparseVector

        with self.tx() as c:
            if existing_id:
                c.execute("DELETE FROM parents WHERE document_id=%s", (existing_id,))
                c.execute("DELETE FROM chunks WHERE document_id=%s", (existing_id,))
                c.execute("UPDATE documents SET sha256=%s, sent_at=%s, mime=%s, page_count=%s, "
                          "status='indexed', error=NULL, updated_at=now() WHERE id=%s",
                          (sha, doc.sent_at or None, doc.mime, doc.page_count, existing_id))
                doc_id = existing_id
            else:
                doc_id = str(c.execute(
                    "INSERT INTO documents(collection_id, source, filename, external_id, thread_key, sent_at, "
                    "storage_path, mime, sha256, status, page_count) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'indexed',%s) RETURNING id",
                    (coll, doc.source, doc.filename, doc.external_id or None, doc.thread_key or None,
                     doc.sent_at or None, getattr(doc, "storage_path", "") or "", doc.mime, sha,
                     doc.page_count)).fetchone()[0])
            pids = []
            for i, p in enumerate(parents):
                pids.append(c.execute(
                    "INSERT INTO parents(document_id, ord, kind, heading_path, page_start, page_end, text, tokens) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                    (doc_id, i, p.kind, p.heading_path, p.page_start, p.page_end, p.text, p.tokens)).fetchone()[0])
            with c.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks(parent_id, document_id, collection_id, kind, page, lang, sent_at, text, "
                    "text_norm, header, tokens, dense, sparse, meta) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    [(pids[r["parent_index"]] if r["parent_index"] is not None else None, doc_id, coll,
                      r["kind"], r["page"], r["lang"], doc.sent_at or None, r["text"], r["text_norm"],
                      r["header"], r["tokens"], HalfVector(r["dense"]),
                      SparseVector(r["sparse"], SPARSE_DIM), json.dumps(r["meta"], ensure_ascii=False))
                     for r in rows])
        return doc_id

    def mark_failed(self, coll: str, doc, sha: str, error: str) -> None:
        self.conn.execute(
            "INSERT INTO documents(collection_id, source, filename, external_id, mime, sha256, status, error) "
            "VALUES (%s,%s,%s,%s,%s,%s,'failed',%s) ON CONFLICT DO NOTHING",
            (coll, doc.source, doc.filename, doc.external_id or None, doc.mime, sha, error[:2000]))

    # ---------- search ----------
    _COLS = ("c.id, c.parent_id, c.document_id, d.filename, d.external_id, d.thread_key, d.source, c.kind, "
             "c.page, c.sent_at, c.header, c.text")

    def _where(self, colls, date_from, date_to, kinds_exclude=("doc_card",)):
        cond, args = ["c.kind <> ALL(%s)"], [list(kinds_exclude)]
        if colls:
            cond.append("c.collection_id = ANY(%s::uuid[])")
            args.append(list(colls))
        if date_from:
            cond.append("c.sent_at >= %s")
            args.append(date_from)
        if date_to:
            cond.append("c.sent_at < %s")
            args.append(date_to)
        return " AND ".join(cond), args

    def _search(self, order_sql: str, qvec, k: int, colls, date_from, date_to) -> list[Row]:
        where, args = self._where(colls, date_from, date_to)
        sql = (f"SELECT {self._COLS}, {order_sql} AS dist FROM chunks c JOIN documents d ON d.id = c.document_id "
               f"WHERE {where} ORDER BY {order_sql} LIMIT %s")
        with self.tx() as c:
            c.execute(f"SET LOCAL hnsw.ef_search = {int(settings.hnsw_ef_search)}")
            c.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            rows = c.execute(sql.replace("%Q", "%s", 2), [qvec, *args, qvec, k]).fetchall()
        return [self._row(r, -float(r[-1])) for r in rows]

    def search_dense(self, dense, k, colls=None, date_from=None, date_to=None) -> list[Row]:
        from pgvector import HalfVector
        return self._search("c.dense <=> %Q", HalfVector(dense), k, colls, date_from, date_to)

    def search_sparse(self, sparse: dict[int, float], k, colls=None, date_from=None, date_to=None) -> list[Row]:
        from pgvector import SparseVector
        return self._search("c.sparse <#> %Q", SparseVector(sparse, SPARSE_DIM), k, colls, date_from, date_to)

    def search_exact(self, terms: list[str], k, colls=None, date_from=None, date_to=None) -> list[Row]:
        if not terms:
            return []
        where, args = self._where(colls, date_from, date_to)
        like = " OR ".join(["c.text_norm ILIKE %s"] * len(terms))
        sql = (f"SELECT {self._COLS}, 0 FROM chunks c JOIN documents d ON d.id = c.document_id "
               f"WHERE {where} AND ({like}) ORDER BY c.sent_at DESC NULLS LAST LIMIT %s")
        rows = self.conn.execute(sql, [*args, *[f"%{t}%" for t in terms], k]).fetchall()
        return [self._row(r, 0.0) for r in rows]

    def parents_by_id(self, ids: list[int]) -> dict[int, dict]:
        if not ids:
            return {}
        rows = self.conn.execute("SELECT id, text, heading_path, page_start FROM parents WHERE id = ANY(%s)",
                                 (ids,)).fetchall()
        return {r[0]: {"text": r[1], "heading_path": r[2], "page": r[3]} for r in rows}

    @staticmethod
    def _row(r, score) -> Row:
        return Row(int(r[0]), r[1], str(r[2]), r[3], r[4], r[5], r[6], r[7], r[8],
                   r[9].isoformat() if r[9] else None, r[10], r[11], score)

    # ---------- logs / feedback / jobs / sync ----------
    def log_query(self, **kw) -> int:
        return self.conn.execute(
            "INSERT INTO query_logs(question, question_norm, intent, date_from, date_to, candidates, answer, "
            "citations, model, timings_ms) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
            (kw["question"], kw["question_norm"], kw["intent"], kw.get("date_from"), kw.get("date_to"),
             json.dumps(kw.get("candidates", []), ensure_ascii=False), kw.get("answer"),
             json.dumps(kw.get("citations", []), ensure_ascii=False), kw.get("model"),
             json.dumps(kw.get("timings_ms", {})))).fetchone()[0]

    def add_feedback(self, query_log_id: int, rating: int, comment: str | None,
                     corrected: str | None) -> int:
        return self.conn.execute(
            "INSERT INTO feedback(query_log_id, rating, comment, corrected_answer) VALUES (%s,%s,%s,%s) "
            "RETURNING id", (query_log_id, rating, comment, corrected)).fetchone()[0]

    def query_log(self, qid: int) -> dict | None:
        r = self.conn.execute("SELECT question, answer FROM query_logs WHERE id=%s", (qid,)).fetchone()
        return {"question": r[0], "answer": r[1]} if r else None

    def enqueue(self, path: str, collection: str) -> int:
        return self.conn.execute("INSERT INTO ingest_jobs(path, collection) VALUES (%s,%s) RETURNING id",
                                 (path, collection)).fetchone()[0]

    def next_job(self):
        with self.tx() as c:
            r = c.execute("SELECT id, path, collection FROM ingest_jobs WHERE status='queued' "
                          "ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1").fetchone()
            if r:
                c.execute("UPDATE ingest_jobs SET status='running', started_at=now(), attempts=attempts+1 "
                          "WHERE id=%s", (r[0],))
        return r

    def finish_job(self, job_id: int, error: str | None = None, document_id: str | None = None) -> None:
        self.conn.execute("UPDATE ingest_jobs SET status=%s, error=%s, document_id=%s, finished_at=now() "
                          "WHERE id=%s", ("failed" if error else "done", error, document_id, job_id))

    def job(self, job_id: int) -> dict | None:
        r = self.conn.execute("SELECT id, status, error, document_id FROM ingest_jobs WHERE id=%s",
                              (job_id,)).fetchone()
        return {"id": r[0], "status": r[1], "error": r[2], "document_id": str(r[3]) if r[3] else None} if r else None

    def get_state(self, name: str) -> str | None:
        r = self.conn.execute("SELECT value FROM sync_state WHERE name=%s", (name,)).fetchone()
        return r[0] if r else None

    def set_state(self, name: str, value: str) -> None:
        self.conn.execute("INSERT INTO sync_state(name, value) VALUES (%s,%s) ON CONFLICT (name) "
                          "DO UPDATE SET value=EXCLUDED.value, updated_at=now()", (name, value))
