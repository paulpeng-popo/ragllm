"""ragllm 指令：
  ragllm db init                       建表
  ragllm ingest [資料夾] [--collection 名稱]
  ragllm worker                        處理 API 上傳的匯入工作
  ragllm gmail sync                    Gmail 唯讀同步（需先完成 OAuth）
  ragllm ask "問題"                    命令列問答
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from .config import settings


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="ragllm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    db = sub.add_parser("db")
    db.add_argument("action", choices=["init"])
    ing = sub.add_parser("ingest")
    ing.add_argument("folder", nargs="?", default=settings.data_dir)
    ing.add_argument("--collection", default="default")
    ing.add_argument("--no-table-summary", action="store_true")
    sub.add_parser("worker")
    gm = sub.add_parser("gmail")
    gm.add_argument("action", choices=["sync"])
    gm.add_argument("--collection", default="gmail")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--collection", action="append")
    args = ap.parse_args(argv)

    from .db.store import Store
    store = Store()
    if args.cmd == "db":
        store.migrate()
        print("資料表已建立")
    elif args.cmd == "ingest":
        from .ingest.pipeline import Ingestor
        stats = Ingestor(store, table_summaries=not args.no_table_summary).ingest_folder(args.folder, args.collection)
        print(json.dumps(stats, ensure_ascii=False))
    elif args.cmd == "worker":
        from .ingest.pipeline import Ingestor
        ing = Ingestor(store)
        while True:
            job = store.next_job()
            if not job:
                time.sleep(2)
                continue
            jid, path, coll = job
            p = Path(path)
            try:
                res = ing.ingest_path(p, p.parent, coll)
                failed = [r for r in res if r[0] == "failed"]
                store.finish_job(jid, error=failed[0][1] if failed else None,
                                 document_id=res[0][1] if res and res[0][1] and not failed else None)
            except Exception as e:
                store.finish_job(jid, error=str(e))
    elif args.cmd == "gmail":
        from .gmail import sync
        print(json.dumps(sync(store, args.collection), ensure_ascii=False))
    elif args.cmd == "ask":
        from .service import QA
        qa = QA(store)
        out = qa.answer(args.question, collections=args.collection)
        print(out["answer"])
        for s in out["sources"]:
            print(f"[{s['n']}] {s['filename']} {s.get('date') or ''}")


if __name__ == "__main__":
    main()
