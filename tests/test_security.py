"""Regression tests for inputs, literal display, and evidence boundaries."""

from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from campus_qa.answers import assemble_answer
from campus_qa.notices import (
    CORPUS_PATH,
    MAX_CORPUS_BYTES,
    MAX_NOTICES,
    MAX_PASSAGES_PER_NOTICE,
    InvalidCorpus,
    approved_source_url,
    conflicting_keys,
    load_notices,
)
from campus_qa.questions import MAX_QUERY_LENGTH, InvalidQuestion, clean_question
from campus_qa.retrieval import CANDIDATE_DEPTH, BM25Retriever

ROOT = CORPUS_PATH.parents[1]


class InputSecurityTests(unittest.TestCase):
    def test_query_validation_and_length_at_retrieval_boundary(self):
        retriever = BM25Retriever(load_notices())
        for value in ("", " \t\n", "????", "\x00hostel", " " * MAX_QUERY_LENGTH + "hostel"):
            with self.subTest(value=value), self.assertRaises(InvalidQuestion):
                retriever.search(value)
        self.assertEqual(clean_question("A" * MAX_QUERY_LENGTH), "A" * MAX_QUERY_LENGTH)
        self.assertEqual(clean_question("  Hostel   deadline?  "), "Hostel deadline?")

    def test_retrieval_depth_bound(self):
        retriever = BM25Retriever(load_notices())
        for value in (0, CANDIDATE_DEPTH + 1, True, 2.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                retriever.search("hostel deadline", limit=value)

    def test_only_exact_approved_https_sources_pass(self):
        approved = "https://notices.example.edu/registration"
        invalid = (
            "http://notices.example.edu/registration",
            "https://notices.example.edu:443/registration",
            "https://person@notices.example.edu/registration",
            "https://notices.example.edu\\@example.net/registration",
            "https://notices.example.edu/registration#fragment",
            "https://notices.example.edu/regis\ntration",
            "javascript:example",
        )
        self.assertIsNone(approved_source_url(approved))
        with patch("campus_qa.notices.APPROVED_SOURCE_URLS", frozenset((approved, *invalid))):
            self.assertEqual(approved_source_url(approved), approved)
            for value in (*invalid, approved + "?other=1", "https://example.net/registration", 123, None):
                with self.subTest(value=value):
                    self.assertIsNone(approved_source_url(value))

    def test_corpus_size_and_malformed_records(self):
        notice = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))[0]
        cases = (
            b" " * (MAX_CORPUS_BYTES + 1),
            b"{",
            json.dumps([notice] * (MAX_NOTICES + 1)).encode(),
            json.dumps([notice, notice]).encode(),
            json.dumps([{**notice, "date": "2026-99-99"}]).encode(),
            json.dumps([{**notice, "topic": []}]).encode(),
            json.dumps([{**notice, "source_url": "http://example.edu/notice"}]).encode(),
            json.dumps([{**notice, "passages": [notice["passages"][0]] * (MAX_PASSAGES_PER_NOTICE + 1)}]).encode(),
            json.dumps([{**notice, "passages": [{"id": "N33-P01", "kind": "fee", "excerpt": "Text"}]}]).encode(),
        )
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "notices.json"
            for index, raw in enumerate(cases):
                with self.subTest(case=index), self.assertRaises(InvalidCorpus):
                    path.write_bytes(raw)
                    load_notices(path)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        passages = load_notices()
        self.by_id = {passage.id: passage for passage in passages}
        self.conflicts = conflicting_keys(passages)

    def test_each_claim_is_an_exact_returned_passage(self):
        hits = tuple(self.by_id[passage_id] for passage_id in ("N01-P01", "N18-P02", "N02-P01"))
        question = "When does hostel registration close, and what documents do I need?"
        answer = assemble_answer(question, hits, self.conflicts)
        self.assertEqual(answer.status, "answered")
        self.assertEqual([passage.id for passage in answer.claims], ["N01-P01", "N02-P01"])
        self.assertTrue(all(any(claim is hit for hit in hits) for claim in answer.claims))

    def test_support_outside_retrieved_results_is_unavailable(self):
        question = "When does hostel registration close, and what documents do I need?"
        hits = (self.by_id["N01-P01"], self.by_id["N03-P02"])
        answer = assemble_answer(question, hits, self.conflicts)
        self.assertEqual(answer.status, "partial")
        self.assertEqual([passage.id for passage in answer.claims], ["N01-P01"])
        self.assertEqual(len(answer.missing), 1)
        self.assertIn("what documents", answer.missing[0].wording)

    def test_unsupported_qualifier_has_no_citation(self):
        hits = (self.by_id["N05-P01"],)
        answer = assemble_answer("What documents does the merit scholarship require for international applicants?", hits, self.conflicts)
        self.assertEqual(answer.status, "abstained")
        self.assertEqual(answer.claims, ())
        self.assertFalse(answer.missing[0].conflicting)

    def test_conflict_is_reported_even_when_only_one_variant_is_retrieved(self):
        answer = assemble_answer("Where is the volunteer fair?", (self.by_id["N16-P02"],), self.conflicts)
        self.assertEqual(answer.status, "abstained")
        self.assertEqual(answer.claims, ())
        self.assertTrue(answer.missing[0].conflicting)

    def test_compound_question_reports_conflict_for_a_shortened_topic(self):
        hits = (self.by_id["N16-P01"], self.by_id["N16-P02"])
        question = "When does volunteer fair registration close and where is the fair?"
        answer = assemble_answer(question, hits, self.conflicts)
        self.assertEqual(answer.status, "partial")
        self.assertTrue(answer.missing[0].conflicting)

    def test_ui_emits_question_claim_and_excerpt_as_literal_text(self):
        question = "<b>Question</b> [text](https://example.edu)"
        excerpt = "<em>Sample excerpt</em> **literal**"
        original = self.by_id["N01-P01"]
        app = AppTest.from_string(f'''
from dataclasses import replace
from app import show_answer
from campus_qa.answers import Answer
from campus_qa.notices import load_notices

passage = replace(load_notices()[0], excerpt={excerpt!r})
show_answer({question!r}, Answer((passage,), ()))
''').run()
        self.assertFalse(list(app.exception))
        values = [element.value for element in app.text]
        self.assertIn(question, values)
        self.assertIn(f"{excerpt} [{original.id}]", values)
        self.assertIn(excerpt, values)
        self.assertFalse(list(app.markdown))
        self.assertFalse(app.get("html"))

    def test_ui_handles_empty_input_and_invalid_corpus(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        app.button[0].click().run()
        self.assertIn("Enter a question", app.warning[0].value)
        with patch("campus_qa.notices.load_notices", side_effect=InvalidCorpus("internal details")):
            app.text_input[0].set_value("What is the hostel deadline?")
            app.button[0].click().run()
        self.assertEqual(app.error[0].value, "The notice collection is temporarily unavailable.")
        self.assertFalse(list(app.exception))


if __name__ == "__main__":
    unittest.main()
