"""Regression checks for explicit states, score gating, and grounded generation."""

from dataclasses import replace
import unittest
from unittest.mock import Mock

from campus_qa.answers import AnswerState, assemble_answer
from campus_qa.evaluation import conflict_benchmark, load_benchmark
from campus_qa.generation import LocalModel, generate
from campus_qa.notices import conflicting_keys, load_notices
from campus_qa.pdf_study import approved_pdf, dates, page_chunks
from campus_qa.retrieval import rerank
from campus_qa.telemetry import Timings


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.passages = load_notices()
        cls.by_id = {passage.id: passage for passage in cls.passages}

    def test_manifest_and_benchmark_labels(self):
        rows = load_benchmark(self.passages)
        self.assertTrue(60 <= len(rows) <= 100)
        self.assertEqual(len([row for row in rows if row["split"] == "development"]), 26)

    def test_state_priority_and_score_gate(self):
        passage = self.by_id["N16-P01"]
        conflict = conflicting_keys(self.passages)
        self.assertEqual(assemble_answer("Where is the volunteer fair?", (), conflict).state, AnswerState.CONFLICTING)
        self.assertEqual(assemble_answer("Where are campus lockers?", (), conflict).state, AnswerState.NOT_IN_NOTICES)
        question = "What is the volunteer fair deadline and where is the fair?"
        answer = assemble_answer(question, (passage,), conflict)
        self.assertEqual(answer.state, AnswerState.PARTIAL)
        self.assertTrue(answer.has_conflict)
        low = assemble_answer(
            "What is the volunteer fair deadline?", (passage,), conflict,
            scores={passage.id: .29}, threshold=.3,
        )
        self.assertEqual(low.state, AnswerState.NOT_IN_NOTICES)
        self.assertTrue(low.missing[0].low_score)
        equal = assemble_answer(
            "What is the volunteer fair deadline?", (passage,), conflict,
            scores={passage.id: .3}, threshold=.3,
        )
        self.assertEqual(equal.state, AnswerState.ANSWERABLE)

    def test_reranker_promotes_distinct_fact_keys(self):
        candidates = tuple(self.by_id[id_] for id_ in ("N01-P02", "N02-P01", "N01-P01"))
        result = rerank("When does hostel registration close and what paperwork do I need?", candidates)
        self.assertEqual([p.id for p in result], ["N02-P01", "N01-P01", "N01-P02"])

    def test_formatting_difference_is_not_a_conflict(self):
        passage = self.by_id["N01-P01"]
        duplicate = replace(passage, excerpt=passage.excerpt.upper().rstrip("."))
        self.assertEqual(conflicting_keys((passage, duplicate)), frozenset())
        study = conflict_benchmark(self.passages)
        self.assertEqual(study["tp"] + study["fn"], 24)
        self.assertEqual(len(study["cases"]), 51)

    def test_telemetry_emits_stage_durations(self):
        timings = Timings()
        with timings.stage("retrieval"):
            pass
        with self.assertLogs("atrisi.latency", level="INFO") as captured:
            timings.log()
        self.assertRegex(captured.output[0], r'notice_latency_ms \{"retrieval": [0-9.]+\}')


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.passage = next(passage for passage in load_notices() if passage.id == "N07-P02")
        self.model = Mock(spec=LocalModel)

    def draft(self, text, citation=None):
        return {"claims": [{"citation": citation or self.passage.id, "text": text}]}

    def test_rejects_unknown_citation_and_invented_quantity(self):
        for draft in (
            self.draft(self.passage.excerpt, "N99-P01"),
            self.draft("The pass costs INR 500 per month."),
        ):
            self.model.reset_mock()
            self.model.complete.return_value = draft
            result = generate("How much is a bus pass?", (self.passage,), self.model, Timings())
            self.assertFalse(result.verified)
            self.assertEqual(self.model.complete.call_count, 1)

    def test_paraphrase_requires_verifier_approval(self):
        draft = self.draft("A pass costs INR 600 monthly.")
        for decision in (False, True):
            self.model.reset_mock()
            self.model.complete.side_effect = [draft, {"entailed": decision}]
            result = generate("How much is a bus pass?", (self.passage,), self.model, Timings())
            self.assertEqual(result.verified, decision)
            self.assertEqual(self.model.complete.call_count, 2)


class PDFStudyTests(unittest.TestCase):
    def test_day_first_and_named_dates_preserve_valid_calendar_values(self):
        self.assertEqual(dates("8th Aug 2025; 08.08.2025; 31/02/2025"), {"2025-08-08"})

    def test_pdf_sources_and_bounded_overlapping_chunks(self):
        self.assertTrue(approved_pdf("https://www.du.ac.in/uploads/circular.pdf"))
        self.assertFalse(approved_pdf("https://www.du.ac.in.evil.test/uploads/circular.pdf"))
        self.assertFalse(approved_pdf("https://www.du.ac.in/uploads/circular.pdf?redirect=true"))
        spans = list(page_chunks(" ".join(str(i) for i in range(201))))
        self.assertEqual(len(spans[0].split()), 180)
        self.assertEqual(spans[0].split()[-30:], spans[1].split()[:30])


if __name__ == "__main__":
    unittest.main()
