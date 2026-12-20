"""Gmail 唯讀同步（第 3 階段）。

第一次：在 Google Cloud 建「桌面應用程式」OAuth 用戶端，下載 credentials.json 放到
~/.config/ragllm/credentials.json，執行 `ragllm gmail sync` 會開瀏覽器請你授權（只要 gmail.readonly）。
之後每次只抓新信（historyId 增量）；舊信不更新、不刪除。
需要：pip install google-api-python-client google-auth-oauthlib
"""
from __future__ import annotations

import base64
import email.utils
import logging
from datetime import timezone
from pathlib import Path

from .config import settings
from .ingest.mail import Mail, strip_quoted, thread_key
from .ingest.parsers import SUPPORTED, parse_file
from .ingest.pipeline import Ingestor, mail_to_doc

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
log = logging.getLogger("ragllm.gmail")


def service():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    token = Path(settings.gmail_token).expanduser()
    creds = Credentials.from_authorized_user_file(str(token), SCOPES) if token.exists() else None
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(Path(settings.gmail_credentials).expanduser()), SCOPES)
            creds = flow.run_local_server(port=0)
        token.parent.mkdir(parents=True, exist_ok=True)
        token.write_text(creds.to_json())
    return build("gmail", "v1", credentials=creds, cache_discovery=False)


def _walk(part):
    yield part
    for p in part.get("parts", []) or []:
        yield from _walk(p)


def _decode(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def to_mail(msg: dict) -> tuple[Mail, list[tuple[str, str]]]:
    """Gmail API 的 message（format=full）→ Mail 與附件清單 [(檔名, attachmentId)]。"""
    headers = {h["name"].lower(): h["value"] for h in msg["payload"].get("headers", [])}
    subject = headers.get("subject", "")
    try:
        date = email.utils.parsedate_to_datetime(headers["date"]).astimezone(timezone.utc).isoformat()
    except Exception:
        from datetime import datetime
        date = datetime.fromtimestamp(int(msg.get("internalDate", 0)) / 1000, tz=timezone.utc).isoformat()
    body, attachments = "", []
    for part in _walk(msg["payload"]):
        fn = part.get("filename")
        b = part.get("body", {})
        if fn and b.get("attachmentId"):
            attachments.append((fn, b["attachmentId"]))
        elif part.get("mimeType") == "text/plain" and b.get("data") and not body:
            body = _decode(b["data"]).decode("utf-8", errors="replace")
    mid = headers.get("message-id", f"<gmail-{msg['id']}>").strip()
    m = Mail(source=mid, text="", title=subject, date=date, thread=thread_key(subject),
             sender=headers.get("from", ""), body=strip_quoted(body))
    return m, attachments


def sync(store, collection: str = "gmail", ingestor: Ingestor | None = None, svc=None) -> dict[str, int]:
    svc = svc or service()
    ing = ingestor or Ingestor(store)
    users = svc.users()
    last = store.get_state("gmail_history")
    ids: list[str] = []
    if last:
        req = users.history().list(userId="me", startHistoryId=last, historyTypes=["messageAdded"])
        while req is not None:
            res = req.execute()
            for h in res.get("history", []):
                ids += [a["message"]["id"] for a in h.get("messagesAdded", [])]
            req = users.history().list_next(req, res)
    else:
        req = users.messages().list(userId="me", q=settings.gmail_query, maxResults=500)
        while req is not None:
            res = req.execute()
            ids += [m["id"] for m in res.get("messages", [])]
            req = users.messages().list_next(req, res)
    stats: dict[str, int] = {}
    tmp = Path(settings.storage_dir).expanduser() / "gmail"
    newest = last
    for mid in dict.fromkeys(ids):
        msg = users.messages().get(userId="me", id=mid, format="full").execute()
        if set(msg.get("labelIds", [])) & {"SPAM", "TRASH", "CATEGORY_PROMOTIONS"}:
            continue
        newest = max(newest or "0", msg.get("historyId", "0"), key=int)
        mail, atts = to_mail(msg)
        status, _ = ing.ingest_doc(mail_to_doc(mail), collection)
        stats[status] = stats.get(status, 0) + 1
        if status != "new":
            continue
        for fn, att_id in atts:                       # 附件走一般檔案解析
            if Path(fn).suffix.lower() not in SUPPORTED:
                continue
            data = users.messages().attachments().get(userId="me", messageId=mid, id=att_id).execute()
            p = tmp / msg["id"] / Path(fn).name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(_decode(data["data"]))
            doc = parse_file(p, f"{mail.title} / {Path(fn).name}")
            if doc:
                doc.sent_at, doc.thread_key = mail.date, mail.thread
                st, _ = ing.ingest_doc(doc, collection)
                stats["attachment_" + st] = stats.get("attachment_" + st, 0) + 1
    if not last:
        newest = users.getProfile(userId="me").execute()["historyId"]
    if newest:
        store.set_state("gmail_history", str(newest))
    return stats
