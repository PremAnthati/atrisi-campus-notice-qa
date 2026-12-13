"""Reproduce the labeled retrieval, abstention, conflict and latency benchmarks."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import mean, median, quantiles

from campus_qa.answers import Answer, AnswerState, assemble_answer
from campus_qa.embedding import MODEL_REVISION, MiniLM
from campus_qa.generation import LocalModel, generate
from campus_qa.notices import CORPUS_PATH, Passage, conflicting_keys, load_notices
from campus_qa.questions import clean_question
from campus_qa.retrieval import (
    CANDIDATE_DEPTH, RRF_CONSTANT, TOP_K, BM25Retriever, DenseRetriever,
    clause_search, fused_candidates, ranked_search, rerank,
)
from campus_qa.telemetry import Timings

BENCHMARK = CORPUS_PATH.with_name("evaluation.json")
SETTINGS_PATH = CORPUS_PATH.with_name("retrieval_settings.json")
METHODS = ("bm25", "semantic", "hybrid", "hybrid_reranked", "clause_hybrid")
TYPES = {"single-fact", "multi-part", "conflicting", "unanswerable", "paraphrased"}
THRESHOLDS = tuple(i / 20 for i in range(14))
WEIGHTS = (0.25, 0.5, 0.75)
SEEDS = (
    ("N01-P01", "When does hostel registration close?", "14 August", "16 August", "2:00 p.m."),
    ("N03-P01", "What is the library card deadline?", "21 August", "22 August", "3:00 p.m."),
    ("N04-P01", "When does the merit scholarship close?", "28 August", "30 August", "10:59 p.m."),
    ("N06-P01", "When does bus pass registration close?", "19 August", "18 August", "5:30 p.m."),
    ("N07-P02", "How much is a bus pass?", "600", "650", "750"),
    ("N11-P02", "What is the exam retake fee?", "350", "300", "400"),
    ("N13-P01", "How much is ID replacement?", "200", "250", "300"),
    ("N18-P02", "How much does an official transcript cost?", "150", "180", "120"),
    ("N02-P01", "What documents do I need for hostel registration?", "two passport-size photographs", "one passport-size photograph", "three photographs"),
    ("N03-P02", "What documents do I need for a library card?", "student ID", "admission letter", "enrollment slip"),
    ("N10-P01", "What paperwork do I bring for the sports trials?", "signed fitness declaration", "medical clearance certificate", "signed sports waiver"),
    ("N13-P02", "What documents are needed for ID replacement?", "government-issued photo ID", "student enrollment slip", "campus access card"),
)
PARAPHRASE_CONTROLS = (
    ("N01-P01", "When does hostel registration close?", "For August intake, register for the hostel by 5:00 p.m. IST on 14 August 2026."),
    ("N07-P02", "How much is a bus pass?", "The monthly campus bus pass fee is INR 600."),
    ("N03-P02", "What documents do I need for a library card?", "A recent passport-size photograph and your student ID are required for a library card application."),
)


def load_benchmark(passages: tuple[Passage, ...], blind_path: Path | None = None) -> list[dict]:
    rows = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    if blind_path:
        blind = json.loads(blind_path.read_text(encoding="utf-8"))
        if not 15 <= len(blind) <= 20:
            raise ValueError("The independent question set must contain 15 to 20 labeled questions.")
        rows += [{**row, "split": "external", "author": "independent"} for row in blind]
    known = {passage.id: passage for passage in passages}
    seen_ids, seen_questions = set(), set()
    for row in rows:
        question = clean_question(row["question"])
        support = row["support"]
        conflicts = row.get("conflict_evidence", [])
        gaps = row.get("gaps", [])
        state = AnswerState(row["state"])
        if (
            row["id"] in seen_ids or question.casefold() in seen_questions
            or row["type"] not in TYPES or row["split"] not in {"development", "test", "external"}
            or len(set(support + conflicts)) != len(support + conflicts)
            or not set(support + conflicts) <= known.keys()
            or (state in {AnswerState.ANSWERABLE, AnswerState.PARTIAL}) != bool(support)
            or (state is AnswerState.ANSWERABLE and gaps)
            or (state is AnswerState.PARTIAL and not gaps)
            or (state is AnswerState.CONFLICTING and not conflicts)
            or bool(conflicts) != any(gap["reason"] == "conflict" for gap in gaps)
        ):
            raise ValueError(f"Inconsistent benchmark row {row['id']}.")
        if conflicts and (
            len({known[id_].key for id_ in conflicts}) != 1
            or len({known[id_].excerpt for id_ in conflicts}) < 2
        ):
            raise ValueError(f"Conflict evidence must contain disagreeing variants in {row['id']}.")
        for gap in gaps:
            if gap["reason"] not in {"missing", "conflict"} or gap["contains"].casefold() not in question.casefold():
                raise ValueError(f"Invalid gap label for {row['id']}.")
        seen_ids.add(row["id"])
        seen_questions.add(question.casefold())
    return rows


def rank_metrics(row: dict, candidates: tuple[Passage, ...]) -> dict:
    ids = [candidate.id for candidate in candidates]
    gold = set(row["support"] + row.get("conflict_evidence", []))
    return {
        "ids": ids,
        "recall_at_3": len(gold.intersection(ids[:3])) / len(gold) if gold else None,
        "reciprocal_rank": next((1 / rank for rank, id_ in enumerate(ids, 1) if id_ in gold), 0) if gold else None,
    }


def answer_metrics(row: dict, answer: Answer) -> dict:
    citations = [passage.id for passage in answer.claims]
    gaps = row.get("gaps", [])
    gaps_match = (
        bool(answer.missing) if row["state"] == AnswerState.NOT_IN_NOTICES and not gaps
        else len(gaps) == len(answer.missing) and all(
            any(
                goal["contains"].casefold() in detail.wording.casefold()
                and (goal["reason"] == "conflict") == detail.conflicting
                for detail in answer.missing
            )
            for goal in gaps
        )
    )
    return {
        "state": answer.state,
        "citations": citations,
        "missing": [asdict(detail) for detail in answer.missing],
        "has_conflict": answer.has_conflict,
        "exact": answer.state == row["state"] and set(citations) == set(row["support"]) and gaps_match,
    }


def rate(values) -> float | None:
    values = list(values)
    return mean(values) if values else None


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {}
    abstain = [row for row in rows if not row["support"]]
    with_evidence = [row for row in rows if row["support"] or row.get("conflict_evidence")]
    return {
        "questions": len(rows),
        "with_gold_evidence": len(with_evidence),
        "must_abstain": len(abstain),
        "types": dict(Counter(row["type"] for row in rows)),
        "states": dict(Counter(row["state"] for row in rows)),
        "ablation": {
            method: {
                "recall_at_3": rate(row["methods"][method]["recall_at_3"] for row in with_evidence),
                "mrr_at_12": rate(row["methods"][method]["reciprocal_rank"] for row in with_evidence),
                "correctly_abstained": rate(not row["methods"][method]["answer"]["citations"] for row in abstain),
                "exact_answer": rate(row["methods"][method]["answer"]["exact"] for row in rows),
            }
            for method in METHODS
        },
        "live_exact_answer": rate(row["live_answer"]["exact"] for row in rows),
        "live_correctly_abstained": rate(not row["live_answer"]["citations"] for row in abstain),
        "live_state_confusion": {
            state: dict(Counter(row["live_answer"]["state"] for row in rows if row["state"] == state))
            for state in AnswerState
        },
    }


def tune(rows: list[dict], bm25: BM25Retriever, dense: DenseRetriever, conflicts: frozenset) -> dict:
    legs = [
        (row, bm25.search(row["question"], CANDIDATE_DEPTH), dense.search(row["question"], CANDIDATE_DEPTH))
        for row in rows
    ]
    rank_grid = []
    for weight in WEIGHTS:
        metrics = []
        for row, lexical, semantic in legs:
            question = row["question"]
            candidates = rerank(question, fused_candidates(lexical, semantic, weight))
            metrics.append(rank_metrics(row, candidates))
        rank_grid.append({
            "lexical_weight": weight,
            "recall_at_3": rate(m["recall_at_3"] for m in metrics if m["recall_at_3"] is not None),
            "mrr_at_12": rate(m["reciprocal_rank"] for m in metrics if m["reciprocal_rank"] is not None),
        })
    weight = max(rank_grid, key=lambda row: (
        row["recall_at_3"], row["mrr_at_12"], -abs(row["lexical_weight"] - 0.5),
    ))["lexical_weight"]

    ranked = [ranked_search(row["question"], bm25, dense, Timings(), lexical_weight=weight) for row in rows]
    confidence_grid = []
    for threshold in THRESHOLDS:
        answers = [
            answer_metrics(row, assemble_answer(
                row["question"], rankings["hybrid_reranked"][:TOP_K],
                conflicts, scores=scores, threshold=threshold,
            ))
            for row, (rankings, scores) in zip(rows, ranked, strict=True)
        ]
        confidence_grid.append({
            "threshold": threshold,
            "exact_answer": rate(answer["exact"] for answer in answers),
            "correctly_abstained": rate(not answer["citations"] for row, answer in zip(rows, answers, strict=True) if not row["support"]),
            "claims": sum(len(answer["citations"]) for answer in answers),
        })
    selected = max(confidence_grid, key=lambda row: (row["exact_answer"], row["correctly_abstained"], row["threshold"]))
    return {
        "lexical_weight": weight, "confidence_threshold": selected["threshold"],
        "development_questions": len(rows), "fusion_grid": rank_grid, "confidence_grid": confidence_grid,
    }


def conflict_benchmark(passages: tuple[Passage, ...]) -> dict:
    by_id = {passage.id: passage for passage in passages}
    cases = []

    def record(passage, question, variant, altered, expected):
        extra = replace(passage, id="N99-P01", notice_id="N99", excerpt=altered)
        conflicts = conflicting_keys((*passages, extra))
        predicted = assemble_answer(question, (passage,), conflicts).has_conflict
        cases.append({
            "question": question, "target": passage.id, "kind": passage.kind, "variant": variant,
            "expected": expected, "predicted": predicted, "contradictory_excerpt": altered,
        })

    for id_, question, original, changed, alternate in SEEDS:
        passage = by_id[id_]
        if original not in passage.excerpt:
            raise ValueError(f"Invalid contradiction seed {id_}.")
        for variant in ("duplicate", "formatting variant", "contradiction", "second contradiction"):
            altered = passage.excerpt
            if variant == "formatting variant":
                altered = altered.upper()
            if variant == "contradiction":
                altered = altered.replace(original, changed, 1)
            if variant == "second contradiction":
                if passage.kind == "deadline":
                    altered = altered.replace(next(t for t in ("5:00 p.m.", "4:00 p.m.", "11:59 p.m.", "6:00 p.m.") if t in altered), alternate)
                else:
                    altered = altered.replace(original, alternate, 1)
            record(passage, question, variant, altered, "contradiction" in variant)
    for id_, question, alternate in PARAPHRASE_CONTROLS:
        record(by_id[id_], question, "equivalent paraphrase", alternate, False)
    tp = sum(case["expected"] and case["predicted"] for case in cases)
    fp = sum(not case["expected"] and case["predicted"] for case in cases)
    fn = sum(case["expected"] and not case["predicted"] for case in cases)
    return {
        "cases": cases, "tp": tp, "fp": fp, "fn": fn, "tn": len(cases) - tp - fp - fn,
        "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
    }


def latency(rows: list[dict]) -> dict:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        for stage, ms in row.items():
            grouped.setdefault(stage, []).append(ms)
    return {
        stage: {
            "samples": len(times), "p50_ms": round(median(times), 3),
            "p95_ms": round(quantiles(times, n=20, method="inclusive")[18] if len(times) > 1 else times[0], 3),
        }
        for stage, times in grouped.items()
    }


def evaluate(blind: Path | None = None, generation_port: int | None = None, generation_limit: int = 20) -> dict:
    passages = load_notices()
    rows = load_benchmark(passages, blind)
    bm25 = BM25Retriever(passages)
    dense = DenseRetriever(passages, MiniLM())
    conflicts = conflicting_keys(passages)
    settings = tune([row for row in rows if row["split"] == "development"], bm25, dense, conflicts)
    results, generated = [], []
    model = LocalModel(generation_port) if generation_port is not None else None
    for row in rows:
        question = row["question"]
        timings = Timings()
        with timings.stage("warm_request"):
            rankings, scores = ranked_search(question, bm25, dense, timings, lexical_weight=settings["lexical_weight"])
            with timings.stage("assembly"):
                live = assemble_answer(
                    question, rankings["hybrid_reranked"][:TOP_K], conflicts, scores=scores,
                    threshold=settings["confidence_threshold"],
                )
        rankings["clause_hybrid"] = clause_search(question, bm25, dense, CANDIDATE_DEPTH)
        result = {
            **row, "methods": {
                method: {
                    **rank_metrics(row, candidates),
                    "answer": answer_metrics(row, assemble_answer(question, candidates[:TOP_K], conflicts)),
                }
                for method, candidates in rankings.items()
            },
            "live_answer": answer_metrics(row, live), "similarity": scores, "latency_ms": timings.ms,
        }
        results.append(result)
        if not model or row["split"] != "test" or not live.claims or len(generated) >= generation_limit:
            continue
        model_times = Timings()
        draft = generate(question, live.claims, model, model_times)
        generated.append({
            "id": row["id"], "question": question,
            "evidence": {passage.id: passage.excerpt for passage in live.claims},
            **asdict(draft), "latency_ms": model_times.ms,
        })
    return {
        "questions": len(results), "passages": len(passages), "candidate_depth": CANDIDATE_DEPTH,
        "rrf_constant": RRF_CONSTANT, "answer_evidence_limit": TOP_K, "embedding_revision": MODEL_REVISION,
        "calibration": settings,
        **{split: summarize([row for row in results if row["split"] == split]) for split in ("development", "test", "external")},
        "latency": latency([row["latency_ms"] for row in results if row["split"] == "test"]),
        "conflicts": conflict_benchmark(passages),
        "generation": {
            "enabled": model is not None, "cases": generated,
            "verified": sum(row["verified"] for row in generated),
            "fallbacks": sum(not row["verified"] for row in generated),
            "api_cost_usd_per_query": 0 if generated else None,
            "latency": latency([row["latency_ms"] for row in generated]),
        },
        "rows": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--blind", type=Path, help="Independently authored questions, labeled after collection")
    parser.add_argument("--generation-port", type=int, help="Local llama.cpp server port")
    parser.add_argument("--generation-limit", type=int, default=20)
    parser.add_argument("--write-settings", action="store_true", help="Save settings tuned on development only")
    args = parser.parse_args()
    report = evaluate(args.blind, args.generation_port, args.generation_limit)
    if args.write_settings:
        settings = {key: report["calibration"][key] for key in ("lexical_weight", "confidence_threshold")}
        SETTINGS_PATH.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "questions": report["questions"], "test": report["test"], "calibration": report["calibration"],
        "latency": report["latency"], "conflicts": {k: v for k, v in report["conflicts"].items() if k != "cases"},
        "generation": {k: v for k, v in report["generation"].items() if k != "cases"},
    }, indent=2))


if __name__ == "__main__":
    main()
