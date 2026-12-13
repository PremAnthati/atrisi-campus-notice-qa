"""Regression checks for the clause search budget and evidence merge."""

import unittest
from unittest.mock import Mock, call

from campus_qa.notices import load_notices
from campus_qa.retrieval import MAX_CLAUSE_SEARCHES, TOP_K, BM25Retriever, clause_search


class ClauseSearchTests(unittest.TestCase):
    def test_inherits_topic_and_promotes_matching_hits_without_duplicates(self):
        passages = {passage.id: passage for passage in load_notices()}
        deadline = passages["N01-P01"]
        documents = passages["N02-P01"]
        distractor = passages["N03-P02"]
        ranker = Mock(spec=BM25Retriever)
        ranker.search.side_effect = [
            (distractor, deadline),
            (distractor, documents),
            (documents, distractor, passages["N01-P02"], passages["N03-P03"], passages["N04-P01"]),
        ]
        question = "When does student housing registration close and what should I submit?"
        results = clause_search(question, ranker, dense=None)

        self.assertEqual(len(results), TOP_K)
        self.assertEqual(len({passage.id for passage in results}), TOP_K)
        self.assertEqual(results[:2], (deadline, documents))
        self.assertEqual(ranker.search.call_args_list, [
            call("hostel deadline When does student housing registration close", TOP_K),
            call("hostel documents what should I submit", TOP_K),
            call(question, TOP_K),
        ])

    def test_does_one_search_for_a_single_request(self):
        ranker = Mock(spec=BM25Retriever)
        ranker.search.return_value = ()
        question = "What is the hostel deadline?"
        self.assertEqual(clause_search(question, ranker, dense=None), ())
        ranker.search.assert_called_once_with(question, TOP_K)

    def test_caps_extra_searches_for_long_compound_questions(self):
        ranker = Mock(spec=BM25Retriever)
        ranker.search.return_value = ()
        question = (
            "What is the hostel deadline and what is the bus pass deadline and where is orientation "
            "and what is the transcript fee and where are the sports trials and what is the library card deadline?"
        )
        self.assertEqual(clause_search(question, ranker, dense=None), ())
        self.assertEqual(ranker.search.call_count, MAX_CLAUSE_SEARCHES + 1)
        self.assertEqual(ranker.search.call_args, call(question, TOP_K))


if __name__ == "__main__":
    unittest.main()
