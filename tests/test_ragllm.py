import base64
import unittest
from datetime import datetime
from types import SimpleNamespace as NS

from ragllm.generation.answer import build_context, clean_citations, messages
from ragllm.ingest.chunker import Chunker, sentences, table_rows_split
from ragllm.ingest.mail import Mail
from ragllm.ingest.parsers import markdown_blocks
from ragllm.ingest.pipeline import mail_to_doc
from ragllm.retrieval.search import Candidate, exact_terms, pick_latest, recency_adjust, rrf, timeline
from ragllm.retrieval.timeparse import TZ, parse
from ragllm.text import Tokenizer, lang_of, normalize

NOW = datetime(2026, 12, 20, 10, 0, tzinfo=TZ)
TOK = Tokenizer()


def cand(i, rerank, date=None, source="gmail", parent=None):
    return Candidate(i, parent, f"d{i}", f"f{i}", f"<m{i}>", source, "mail", None, date, "", "t", rerank)


class TimeParseTest(unittest.TestCase):
    def test_intents(self):
        self.assertEqual(parse("上次網路帳單多少？", NOW).intent, "latest")
        self.assertEqual(parse("網路方案之前是什麼、現在是什麼？", NOW).intent, "evolution")
        self.assertEqual(parse("電費的歷次金額", NOW).intent, "evolution")
        self.assertEqual(parse("Obsidian 同步怎麼設定", NOW).intent, "none")

    def test_ranges(self):
        t = parse("去年的電費", NOW)
        self.assertEqual((t.intent, t.date_from.year, t.date_to.year), ("range", 2025, 2026))
        t = parse("最近有誰寄信給我", NOW)
        self.assertEqual((NOW - t.date_from).days, 30)
        t = parse("3 月的旅遊訂單", NOW)
        self.assertEqual((t.date_from.year, t.date_from.month), (2026, 3))
        t = parse("十二月的帳單", datetime(2026, 5, 1, tzinfo=TZ))
        self.assertEqual((t.date_from.year, t.date_from.month), (2025, 12))   # 最近一個 12 月是去年
        t = parse("2024年10月的合約", NOW)
        self.assertEqual((t.date_from.month, t.date_to.month), (10, 11))
        t = parse("上個月", NOW)
        self.assertEqual(t.date_from.month, 11)
        t = parse("近 2 週", NOW)
        self.assertEqual((NOW - t.date_from).days, 14)


class TextTest(unittest.TestCase):
    def test_normalize_fullwidth(self):
        self.assertIn("lma", normalize("駝人ＬＭＡ　產品目錄"))

    def test_lang(self):
        self.assertEqual(lang_of("這是中文"), "zh")
        self.assertEqual(lang_of("plain english"), "en")


class ChunkerTest(unittest.TestCase):
    def test_sentences_keep_punct(self):
        self.assertEqual(sentences("第一句。第二句！Third. Fourth"), ["第一句。", "第二句！", "Third.", "Fourth"])

    def test_parents_and_children(self):
        md = "# 安裝\n\n" + "這是安裝步驟。" * 200 + "\n\n## 型號\n\nRota-Trach 7.5 規格。\n\n| a | b |\n| --- | --- |\n| 1 | 2 |"
        ch = Chunker(TOK, child_tokens=60, child_max=90, overlap=10, parent_max=1500, min_child=5)
        parents = ch.parents(markdown_blocks(md))
        self.assertEqual(parents[0].heading_path, ["安裝"])
        self.assertTrue(any(p.kind == "table" for p in parents))
        kids = ch.children(parents)
        self.assertTrue(all(k.tokens <= 90 for k in kids if k.kind == "text"))
        self.assertTrue(any("Rota-Trach 7.5" in k.text for k in kids))

    def test_table_split_repeats_header(self):
        md = "| h1 | h2 |\n| --- | --- |\n" + "\n".join(f"| {i} | x |" for i in range(50))
        parts = table_rows_split(md)
        self.assertEqual(len(parts), 3)
        self.assertTrue(all(p.startswith("| h1 | h2 |") for p in parts))


class RetrievalTest(unittest.TestCase):
    def test_rrf(self):
        a, b, c = NS(chunk_id=1), NS(chunk_id=2), NS(chunk_id=3)
        self.assertEqual([x.chunk_id for x in rrf([[a, b], [b, c]])], [2, 1, 3])

    def test_exact_terms(self):
        self.assertIn("rota-trach", exact_terms(normalize("Rota-Trach 7.5 庫存")))
        self.assertIn("bge-m3", exact_terms("bge-m3 怎麼用"))

    def test_latest_prefers_newest_relevant(self):
        cs = [cand(1, 0.9, "2025-01-01T00:00:00+00:00"), cand(2, 0.8, "2026-11-01T00:00:00+00:00"),
              cand(3, 0.2, "2026-12-01T00:00:00+00:00")]
        self.assertEqual(pick_latest(cs)[0].chunk_id, 2)       # 3 太不相關

    def test_timeline_keeps_ends(self):
        cs = [cand(i, 0.5 + i / 100, f"20{10 + i}-01-01T00:00:00+00:00") for i in range(10)]
        tl = timeline(cs, 0.3, max_items=4)
        self.assertEqual([c.chunk_id for c in (tl[0], tl[-1])], [0, 9])
        self.assertEqual(tl, sorted(tl, key=lambda c: c.sent_at))

    def test_recency_only_mail(self):
        old_mail = cand(1, 0.8, "2024-12-20T00:00:00+00:00")
        note = cand(2, 0.8, "2024-12-20T00:00:00+00:00", source="file")
        recency_adjust([old_mail, note], NOW)
        self.assertLess(old_mail.final, note.final)


class GenerationTest(unittest.TestCase):
    def test_context_dedupes_parents(self):
        cs = [cand(1, 0.9, parent=10), cand(2, 0.8, parent=10), cand(3, 0.7, parent=11)]
        src = build_context(cs, {10: {"text": "A"}, 11: {"text": "B"}}, 6, 6000, TOK.count)
        self.assertEqual([s["text"] for s in src], ["A", "B"])

    def test_clean_citations(self):
        self.assertEqual(clean_citations("甲[1]乙[3]丙[2]", 2), ("甲[1]乙丙[2]", [1, 2]))

    def test_messages_include_dates_and_rule(self):
        m = messages("之前 vs 現在", [{"n": 1, "filename": "f", "date": "2026-01-01", "page": None, "text": "x"}],
                     "evolution", NOW)
        self.assertIn("2026-12-20", m[0]["content"])
        self.assertIn("由舊到新", m[0]["content"])
        self.assertIn("2026-01-01", m[1]["content"])


class MailTest(unittest.TestCase):
    def test_mail_to_doc(self):
        d = mail_to_doc(Mail(source="<a@x>", text="", title="帳單", date="2026-01-01T00:00:00+00:00",
                             thread="帳單", sender="isp", body="金額 500"))
        self.assertEqual((d.source, d.external_id, d.thread_key), ("gmail", "<a@x>", "帳單"))

    def test_gmail_to_mail(self):
        try:
            from ragllm.gmail import to_mail
        except ImportError:
            self.skipTest("gmail 依賴未安裝")
        enc = base64.urlsafe_b64encode("新內容\n> 舊內容".encode()).decode()
        msg = {"id": "1", "internalDate": "0", "payload": {
            "headers": [{"name": "Subject", "value": "Re: 方案"}, {"name": "Message-ID", "value": "<x@y>"},
                        {"name": "Date", "value": "Mon, 01 Dec 2025 10:00:00 +0800"}],
            "parts": [{"mimeType": "text/plain", "body": {"data": enc}},
                      {"filename": "a.pdf", "body": {"attachmentId": "att"}}]}}
        m, atts = to_mail(msg)
        self.assertEqual((m.source, m.thread, m.body), ("<x@y>", "方案", "新內容"))
        self.assertEqual(atts, [("a.pdf", "att")])


class ServiceAndApiTest(unittest.TestCase):
    def _qa(self, refused=False):
        from ragllm.retrieval.search import SearchResult
        from ragllm.retrieval.timeparse import TimeQuery
        from ragllm.service import QA

        class FakeStore:
            def collection_id(self, n): return n
            def parents_by_id(self, ids): return {10: {"text": "網路方案 500 元"}}
            def log_query(self, **kw): self.logged = kw; return 7

        class FakeSearcher:
            def search(self, q, colls, now):
                return SearchResult(q, q, TimeQuery("latest"), [cand(1, 0.9, "2026-11-01", parent=10)], refused, {})

        store = FakeStore()
        return QA(store, FakeSearcher(), chat=lambda msgs: iter(["是 500 元", "[1][9]"]), tok=TOK), store

    def test_stream_events(self):
        qa, store = self._qa()
        events = list(qa.stream("上次方案多少"))
        self.assertEqual([e for e, _ in events][:2], ["route", "sources"])
        done = events[-1][1]
        self.assertEqual((done["answer"], done["citations"], done["query_log_id"]), ("是 500 元[1]", [1], 7))

    def test_refused_skips_llm(self):
        qa, store = self._qa(refused=True)
        done = list(qa.stream("我的護照號碼"))[-1][1]
        self.assertTrue(done["answer"].startswith("資料不足"))
        self.assertEqual(store.logged["intent"], "refused")

    def test_api_query(self):
        try:
            from fastapi.testclient import TestClient
            from ragllm.api.main import app, get_qa
        except ImportError:
            self.skipTest("fastapi 未安裝")
        qa, _ = self._qa()
        app.dependency_overrides[get_qa] = lambda: qa
        c = TestClient(app)
        r = c.post("/v1/query", json={"question": "上次方案多少", "stream": False})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["citations"], [1])
        r = c.post("/v1/query", json={"question": "x", "stream": True})
        self.assertIn("event: sources", r.text)
        self.assertEqual(c.post("/v1/query", json={"question": " "}).status_code, 400)
        app.dependency_overrides.clear()


if __name__ == "__main__":
    unittest.main()
