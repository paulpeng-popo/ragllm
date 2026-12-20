import json
import mailbox
import tempfile
import unittest
from email.message import EmailMessage
from pathlib import Path

from evaluation import metrics as M
from evaluation.adapters.replay import Replay
from evaluation.corpus import iter_docs, strip_quoted
from evaluation.run import evaluate
from evaluation.schema import Question, dump, load

EXAMPLE = Path(__file__).resolve().parents[1] / "evaluation" / "datasets" / "example.jsonl"


class MetricsTest(unittest.TestCase):
    def test_recall_mrr_ndcg(self):
        hits = ["a", "b", "a", "c"]
        self.assertEqual(M.recall_at_k(hits, ["c"], 2), 0.0)
        self.assertEqual(M.recall_at_k(hits, ["c"], 3), 1.0)  # 重複的 a 不佔名次
        self.assertAlmostEqual(M.mrr_at_k(hits, ["b"], 10), 0.5)
        self.assertAlmostEqual(M.ndcg_at_k(["x", "a"], ["a"], 5), 1 / 1.5849625, places=4)
        self.assertEqual(M.ndcg_at_k(["a", "b"], ["a", "b"], 5), 1.0)

    def test_latest_and_coverage(self):
        self.assertEqual(M.latest_top1(["new", "old"], ["new", "old"]), 1.0)
        self.assertEqual(M.latest_top1(["old", "new"], ["new", "old"]), 0.0)
        self.assertAlmostEqual(M.coverage_at_k(["a", "x", "c"], ["a", "b", "c"], 10), 2 / 3)

    def test_refusal(self):
        r = M.refusal_scores([(True, True), (True, False), (False, True), (False, False)])
        self.assertEqual(r, {"refusal_precision": 0.5, "refusal_recall": 0.5})


class SchemaTest(unittest.TestCase):
    def test_example_loads_and_roundtrips(self):
        qs = load(EXAMPLE)
        self.assertEqual({q.kind for q in qs}, {"general", "latest", "evolution", "range", "unanswerable"})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "q.jsonl"
            dump(qs, p)
            self.assertEqual([q.id for q in load(p)], [q.id for q in qs])

    def test_validation(self):
        with self.assertRaises(ValueError):
            Question(id="x", question="?", kind="nope", gold_sources=["a"])
        with self.assertRaises(ValueError):
            Question(id="x", question="?", kind="general")
        with self.assertRaises(ValueError):
            Question(id="x", question="?", gold_sources=["a"], gold_dates=["2026-01-01", "2026-01-02"])


class RunTest(unittest.TestCase):
    def test_evaluate_with_replay(self):
        qs = load(EXAMPLE)
        replay = {
            "ex001": {"hits": ["notes/obsidian-sync.md"]},
            "ex002": {"hits": ["<msg-b@example.com>", "<msg-c@example.com>"]},  # 最新的排第二：latest 失敗
            "ex003": {"hits": ["<msg-z@example.com>", "<msg-x@example.com>"]},
            "ex004": {"hits": []},
            "ex005": {"hits": [], "refused": True},
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(replay, f)
        rep = evaluate(qs, Replay(f.name), k=10)
        self.assertEqual(rep["by_kind"]["latest"]["latest_top1"], 0.0)
        self.assertEqual(rep["by_kind"]["general"]["recall@5"], 1.0)
        self.assertAlmostEqual(rep["by_kind"]["evolution"]["coverage@10"], 0.667, places=3)
        self.assertEqual(rep["refusal"]["refusal_recall"], 1.0)
        self.assertEqual(rep["overall"]["n"], 4)


class CorpusTest(unittest.TestCase):
    def test_reads_markdown_and_mbox(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "note.md").write_text("---\ndate: 2026-03-04\n---\n# 標題\n內容", encoding="utf-8")
            box = mailbox.mbox(root / "mail.mbox")
            for i, subj in enumerate(["方案通知", "Re: 方案通知"]):
                m = EmailMessage()
                m["Subject"], m["From"] = subj, "isp@example.com"
                m["Date"] = f"Mon, 0{i + 1} Dec 2025 10:00:00 +0800"
                m["Message-ID"] = f"<m{i}@example.com>"
                m.set_content(f"第 {i} 封\n> 引用舊內容")
                box.add(m)
            box.close()
            docs = list(iter_docs(root))
        note = next(x for x in docs if x.kind == "file")
        self.assertEqual(note.date, "2026-03-04")
        mails = [x for x in docs if x.kind == "mail"]
        self.assertEqual({m.thread for m in mails}, {"方案通知"})
        self.assertNotIn("引用舊內容", mails[0].text)

    def test_strip_quoted(self):
        self.assertEqual(strip_quoted("新內容\nOn Mon, Bob wrote:\n> 舊"), "新內容")


if __name__ == "__main__":
    unittest.main()
