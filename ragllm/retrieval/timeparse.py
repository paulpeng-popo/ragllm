"""把問題裡的時間說法轉成意圖與日期範圍（台北時間）。
intent：latest（上次、現在、最新）、range（最近、去年、3 月…）、evolution（歷次、之前 vs 現在）、none。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

TZ = timezone(timedelta(hours=8))

_EVOLUTION = re.compile(r"歷次|歷年|歷史|演變|變化|怎麼變|改過|之前.*現在|以前.*現在|前後|history|changed|over time", re.I)
_LATEST = re.compile(r"上次|上一次|最後一次|最新|最近一次|現在|目前|latest|last time|current", re.I)
_NUM = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
        "十一": 11, "十二": 12}


@dataclass
class TimeQuery:
    intent: str = "none"
    date_from: datetime | None = None
    date_to: datetime | None = None

    @property
    def has_range(self) -> bool:
        return self.date_from is not None or self.date_to is not None


def _d(y, m, d) -> datetime:
    return datetime(y, m, d, tzinfo=TZ)


def _month_start(y, m) -> datetime:
    y, m = (y + (m - 1) // 12, (m - 1) % 12 + 1)
    return _d(y, m, 1)


def _num(s: str) -> int:
    return int(s) if s.isdigit() else _NUM.get(s, 0)


def parse(question: str, now: datetime | None = None, recent_days: int = 30) -> TimeQuery:
    now = (now or datetime.now(TZ)).astimezone(TZ)
    today = _d(now.year, now.month, now.day)
    q = question
    tq = TimeQuery()
    if _EVOLUTION.search(q):
        tq.intent = "evolution"
    elif _LATEST.search(q):
        tq.intent = "latest"

    def rng(a, b):
        tq.date_from, tq.date_to = a, b
        if tq.intent == "none":
            tq.intent = "range"

    if m := re.search(r"(\d{4})\s*年\s*(\d{1,2}|[一二三四五六七八九十]+)\s*月", q):
        y, mo = int(m.group(1)), _num(m.group(2))
        rng(_month_start(y, mo), _month_start(y, mo + 1))
    elif m := re.search(r"(\d{4})\s*年", q):
        y = int(m.group(1))
        rng(_d(y, 1, 1), _d(y + 1, 1, 1))
    elif re.search(r"前年", q):
        rng(_d(now.year - 2, 1, 1), _d(now.year - 1, 1, 1))
    elif re.search(r"去年|last year", q, re.I):
        rng(_d(now.year - 1, 1, 1), _d(now.year, 1, 1))
    elif re.search(r"今年|this year", q, re.I):
        rng(_d(now.year, 1, 1), today + timedelta(days=1))
    elif re.search(r"上個月|上月|last month", q, re.I):
        rng(_month_start(now.year, now.month - 1), _month_start(now.year, now.month))
    elif re.search(r"這個月|本月|this month", q, re.I):
        rng(_month_start(now.year, now.month), today + timedelta(days=1))
    elif re.search(r"上週|上星期|上禮拜|last week", q, re.I):
        start = today - timedelta(days=today.weekday() + 7)
        rng(start, start + timedelta(days=7))
    elif re.search(r"這週|本週|這星期|這禮拜|this week", q, re.I):
        rng(today - timedelta(days=today.weekday()), today + timedelta(days=1))
    elif m := re.search(r"(近|過去|最近)\s*(\d+|[一二三四五六七八九十]+)\s*(天|日|週|星期|個月|月|年)", q):
        n, unit = _num(m.group(2)), m.group(3)
        days = n * {"天": 1, "日": 1, "週": 7, "星期": 7, "個月": 30, "月": 30, "年": 365}[unit]
        rng(today - timedelta(days=days), today + timedelta(days=1))
    elif m := re.search(r"(?<![\d年])(\d{1,2}|十一|十二|[一二三四五六七八九十])\s*月(?!份?\s*\d)", q):
        mo = _num(m.group(1))
        if 1 <= mo <= 12:
            y = now.year if mo <= now.month else now.year - 1       # 最近一個 X 月
            rng(_month_start(y, mo), _month_start(y, mo + 1))
    elif re.search(r"最近|近期|recently|lately", q, re.I) and tq.intent != "latest":
        rng(today - timedelta(days=recent_days), today + timedelta(days=1))
    return tq
