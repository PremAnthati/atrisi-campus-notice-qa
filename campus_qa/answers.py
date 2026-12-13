"""Use retrieved, fact-typed passages as verbatim evidence."""

from dataclasses import dataclass
from enum import StrEnum

from campus_qa.notices import Passage, conflicting_keys
from campus_qa.questions import Request, clean_question, parse_requests


@dataclass(frozen=True)
class MissingDetail:
    wording: str
    kind: str | None
    conflicting: bool = False
    low_score: bool = False


class AnswerState(StrEnum):
    ANSWERABLE = "answerable"
    PARTIAL = "partially answerable"
    CONFLICTING = "conflicting"
    NOT_IN_NOTICES = "not in notices"


@dataclass(frozen=True)
class Answer:
    claims: tuple[Passage, ...]
    missing: tuple[MissingDetail, ...]

    @property
    def state(self) -> AnswerState:
        if self.claims:
            return AnswerState.PARTIAL if self.missing else AnswerState.ANSWERABLE
        if self.has_conflict:
            return AnswerState.CONFLICTING
        return AnswerState.NOT_IN_NOTICES

    @property
    def has_conflict(self) -> bool:
        return any(detail.conflicting for detail in self.missing)

    @property
    def status(self) -> str:
        if not self.claims:
            return "abstained"
        return "partial" if self.missing else "answered"


def assemble_answer(
    question: str,
    retrieved: tuple[Passage, ...],
    conflicts: frozenset[tuple[str, str]],
    *,
    scores: dict[str, float] | None = None,
    threshold: float = 0.0,
) -> Answer:
    return assemble_requests(
        parse_requests(clean_question(question)), retrieved, conflicts, scores=scores, threshold=threshold,
    )


def assemble_requests(
    requests: tuple[Request, ...],
    retrieved: tuple[Passage, ...],
    conflicts: frozenset[tuple[str, str]],
    *,
    scores: dict[str, float] | None = None,
    threshold: float = 0.0,
) -> Answer:
    claims: dict[str, Passage] = {}
    missing = []
    conflicts = conflicts | conflicting_keys(retrieved)
    for request in requests:
        matches = [passage for passage in retrieved if passage.key == request.key]
        conflicting = request.key in conflicts
        if conflicting or not matches:
            missing.append(MissingDetail(request.wording, request.kind, conflicting))
        else:
            passage = matches[0]
            if scores is not None and scores[passage.id] < threshold:
                missing.append(MissingDetail(request.wording, request.kind, low_score=True))
            else:
                claims[passage.id] = passage
    return Answer(tuple(claims.values()), tuple(missing))
