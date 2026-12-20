"""Gmail 匯出的 mbox 與單封信件處理。eval 與正式匯入共用。"""
from __future__ import annotations

import email.utils
import mailbox
import re
from dataclasses import dataclass
from datetime import timezone
from email.header import decode_header, make_header
from pathlib import Path
from typing import Iterator

_SUBJ_PREFIX = re.compile(r"^\s*((re|fw|fwd|回覆|轉寄)\s*[:：]\s*)+", re.I)


@dataclass
class Mail:
    source: str          # RFC Message-ID
    text: str
    title: str = ""
    date: str = ""
    thread: str = ""
    kind: str = "mail"
    sender: str = ""
    body: str = ""


def thread_key(subject: str) -> str:
    return _SUBJ_PREFIX.sub("", subject).strip().lower()


def _hdr(value) -> str:
    if value is None:
        return ""
    try:
        return str(make_header(decode_header(str(value))))
    except Exception:
        return str(value)


def _body(msg) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and not part.get_filename():
                payload = part.get_payload(decode=True) or b""
                return payload.decode(part.get_content_charset() or "utf-8", errors="replace")
        return ""
    payload = msg.get_payload(decode=True) or b""
    return payload.decode(msg.get_content_charset() or "utf-8", errors="replace")


def strip_quoted(body: str) -> str:
    """去掉回信裡引用的舊內容（> 開頭的行、On ... wrote: 之後）。"""
    lines = []
    for line in body.splitlines():
        if re.match(r"^\s*(On .+wrote:|.+於 .+寫道[:：])\s*$", line):
            break
        if line.lstrip().startswith(">"):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def read_mbox(p: Path) -> Iterator[Mail]:
    box = mailbox.mbox(p)
    try:
        msgs = list(box)
    finally:
        box.close()
    for i, msg in enumerate(msgs):
        subject = _hdr(msg["subject"])
        try:
            date = email.utils.parsedate_to_datetime(msg["date"]).astimezone(timezone.utc).isoformat()
        except Exception:
            date = ""
        mid = (msg["message-id"] or f"{p.name}#{i}").strip()
        text = f"主旨：{subject}\n寄件者：{_hdr(msg['from'])}\n日期：{date}\n\n{strip_quoted(_body(msg))}"
        body = strip_quoted(_body(msg))
        yield Mail(source=mid, text=text, title=subject, date=date, thread=thread_key(subject),
                   sender=_hdr(msg['from']), body=body)


