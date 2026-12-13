"""Rank validated passages with BM25, cosine similarity, or rank fusion."""

from collections.abc import Iterable
from itertools import repeat
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from campus_qa.embedding import MiniLM
from campus_qa.notices import Passage
from campus_qa.questions import MAX_QUERY_LENGTH, clean_question, parse_requests
from campus_qa.telemetry import Timings

TOP_K = 5
CANDIDATE_DEPTH = 12
RRF_CONSTANT = 60
MAX_CLAUSE_SEARCHES = 4
LEXICAL_WEIGHT = 0.5


# Adapted from PremAnthati's Hybrid Query Expansion RAG retrieval modules.
def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def _passage_text(passage: Passage) -> str:
    return f"{passage.title}\n{passage.excerpt}"


def _check_limit(limit: int) -> None:
    if type(limit) is not int or not 1 <= limit <= CANDIDATE_DEPTH:
        raise ValueError("Retrieval depth is out of bounds.")


class BM25Retriever:
    def __init__(self, passages: tuple[Passage, ...]) -> None:
        self.passages = passages
        self.index = BM25Okapi([_tokenize(_passage_text(passage)) for passage in passages])

    def search(self, question: str, limit: int = TOP_K) -> tuple[Passage, ...]:
        _check_limit(limit)
        scores = self.index.get_scores(_tokenize(clean_question(question)))
        ranked = sorted(
            ((passage, score) for passage, score in zip(self.passages, scores, strict=True) if score > 0),
            key=lambda pair: (-pair[1], pair[0].id),
        )
        return tuple(passage for passage, _ in ranked[:limit])


class DenseRetriever:
    def __init__(self, passages: tuple[Passage, ...], model: MiniLM) -> None:
        self.passages = passages
        self.rows = {passage.id: row for row, passage in enumerate(passages)}
        self.model = model
        vectors = model.encode([_passage_text(passage) for passage in passages])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, question: str, limit: int = TOP_K) -> tuple[Passage, ...]:
        _check_limit(limit)
        return self.search_vector(self.model.encode([clean_question(question)]), limit)

    def search_vector(self, vector: np.ndarray, limit: int) -> tuple[Passage, ...]:
        _check_limit(limit)
        scores, rows = self.index.search(vector, min(limit, len(self.passages)))
        ranked = sorted(
            ((self.passages[row], score) for row, score in zip(rows[0], scores[0], strict=True) if row >= 0),
            key=lambda pair: (-pair[1], pair[0].id),
        )
        return tuple(passage for passage, _ in ranked)

    def similarities(self, vector: np.ndarray, hits: tuple[Passage, ...]) -> dict[str, float]:
        return {
            hit.id: float(self.index.reconstruct(self.rows[hit.id]) @ vector[0])
            for hit in hits
        }


def reciprocal_rank_fusion(
    rankings: Iterable[tuple[Passage, ...]], limit: int = TOP_K, *,
    weights: tuple[float, ...] | None = None,
) -> tuple[Passage, ...]:
    _check_limit(limit)
    scores: dict[str, float] = {}
    passages: dict[str, Passage] = {}
    weighted_rankings = zip(rankings, repeat(1.0)) if weights is None else zip(rankings, weights, strict=True)
    for ranking, weight in weighted_rankings:
        for rank, passage in enumerate(ranking[:CANDIDATE_DEPTH], start=1):
            scores[passage.id] = scores.get(passage.id, 0.0) + weight / (RRF_CONSTANT + rank)
            passages[passage.id] = passage
    ranked_ids = sorted(scores, key=lambda passage_id: (-scores[passage_id], passage_id))
    return tuple(passages[passage_id] for passage_id in ranked_ids[:limit])


def hybrid_search(
    question: str, bm25: BM25Retriever, dense: DenseRetriever, limit: int = TOP_K,
) -> tuple[Passage, ...]:
    _check_limit(limit)
    return reciprocal_rank_fusion(
        (bm25.search(question, CANDIDATE_DEPTH), dense.search(question, CANDIDATE_DEPTH)),
        limit,
    )


def fused_candidates(
    lexical: tuple[Passage, ...], semantic: tuple[Passage, ...], lexical_weight: float,
    limit: int = CANDIDATE_DEPTH,
) -> tuple[Passage, ...]:
    return reciprocal_rank_fusion(
        (lexical, semantic), limit, weights=(lexical_weight, 1 - lexical_weight),
    )


def rerank(question: str, candidates: tuple[Passage, ...]) -> tuple[Passage, ...]:
    """Promote one candidate per requested fact, preserving fusion order within each tier."""
    keys = {request.key for request in parse_requests(question)}
    promoted = {}
    for passage in candidates:
        if passage.key in keys:
            promoted.setdefault(passage.key, passage)
    selected = set(promoted.values())
    supported = tuple(passage for passage in candidates if passage in selected)
    remaining = tuple(passage for passage in candidates if passage not in selected)
    return supported + remaining


def ranked_search(
    question: str, bm25: BM25Retriever, dense: DenseRetriever | None, timings: Timings,
    *, lexical_weight: float = LEXICAL_WEIGHT,
) -> tuple[dict[str, tuple[Passage, ...]], dict[str, float] | None]:
    """Run retrieval legs once so the ablations and live app share the same ranking path."""
    question = clean_question(question)
    with timings.stage("bm25"):
        lexical = bm25.search(question, CANDIDATE_DEPTH)
    if dense is None:
        with timings.stage("rerank"):
            better = rerank(question, lexical)
        return {"bm25": lexical, "hybrid_reranked": better}, None
    with timings.stage("embedding"):
        vector = dense.model.encode([question])
    with timings.stage("semantic_search"):
        semantic = dense.search_vector(vector, CANDIDATE_DEPTH)
    with timings.stage("fusion"):
        hybrid = fused_candidates(lexical, semantic, lexical_weight)
    with timings.stage("rerank"):
        better = rerank(question, hybrid)
    with timings.stage("confidence_scoring"):
        scores = dense.similarities(vector, better[:TOP_K])
    return {"bm25": lexical, "semantic": semantic, "hybrid": hybrid, "hybrid_reranked": better}, scores


def clause_search(
    question: str, bm25: BM25Retriever, dense: DenseRetriever | None, limit: int = TOP_K,
) -> tuple[Passage, ...]:
    """Reserve one matching hit per recognized clause, then fill from the whole question."""
    _check_limit(limit)
    question = clean_question(question)

    def rank(query: str) -> tuple[Passage, ...]:
        if dense is None:
            return bm25.search(query, limit)
        return hybrid_search(query, bm25, dense, limit)

    requests = parse_requests(question)
    if len(requests) < 2:
        return rank(question)

    selected: dict[str, Passage] = {}
    searched = set()
    for request in requests:
        if not request.topic or not request.kind or request.key in searched:
            continue
        searched.add(request.key)
        contextual_query = f"{request.topic} {request.kind} {request.wording}"[:MAX_QUERY_LENGTH]
        hit = next((passage for passage in rank(contextual_query) if passage.key == request.key), None)
        if hit:
            selected[hit.id] = hit
        if len(selected) == limit or len(searched) == MAX_CLAUSE_SEARCHES:
            break

    if len(selected) < limit:
        for passage in rank(question):
            selected.setdefault(passage.id, passage)
    return tuple(selected.values())[:limit]
