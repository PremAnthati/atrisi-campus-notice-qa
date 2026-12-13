"""Bounds and conservative English question parsing for the extractive answerer."""

from dataclasses import dataclass
import re

MAX_QUERY_LENGTH = 300

TOPIC_ALIASES = {
    "hostel": r"hostels?|student housing|dorms?|dormitory|dormitories",
    "library card": r"library (?:membership cards?|cards?|membership)",
    "merit scholarship": r"merit scholarships?|merit awards?",
    "bus pass": r"(?:campus )?(?:bus|transport) pass(?:es)?",
    "elective add/drop": r"elective add[/ -]drop|elective changes?|add[/ -]drop|electives?",
    "sports trials": r"sports trials?|athletic tryouts?|sports tryouts?",
    "exam retake": r"exam retakes?|resit exams?|exam resits?|retake exams?",
    "project showcase": r"project showcase|project exhibition",
    "id replacement": r"(?:student )?id replacement|replacement (?:student )?(?:id|card)|lost student id",
    "orientation": r"(?:welcome )?orientation",
    "lab safety induction": r"(?:lab )?safety induction|lab induction",
    "volunteer fair": r"volunteer fair",
    "transcript": r"(?:one )?(?:official )?transcripts?",
}

INTENT_PATTERNS = {
    "deadline": r"deadline|cutoff|cut-off|closing (?:date|time)|last (?:day|date)|due|closes?|ends?|until when|by when",
    "documents": r"documents?|documentation|paperwork|attachments?|checklist|what (?:should|must|do) i (?:need to )?(?:bring|provide|submit)",
    "steps": r"how (?:do i|can i|to|should i) (?:sign up|register|enroll|apply|book|reserve|request|enter|change|replace)|steps|process",
    "location": r"where|locations?|venues?|pick[- ]?up point",
    "fee": r"fees?|costs?|prices?|how much|charges?|charged",
    "date": r"when|what (?:day|date|time)|start time",
}

_TOPIC_PATTERNS = {
    key: re.compile(r"\b(?:" + expression + r")\b") for key, expression in TOPIC_ALIASES.items()
}
_INTENT_PATTERNS = {
    key: re.compile(r"\b(?:" + expression + r")\b") for key, expression in INTENT_PATTERNS.items()
}

# Any words left over after recognizing a topic and intent may limit the scope.
# These are the generic question and registration words that carry no such constraint.
_GENERIC_WORDS = frozenset("""
    a an the i me my we our us it its you your they their
    and or as at by do does for from in is of on to are be can could
    should would will must need needed have has please tell know want what
    which that this there about somebody anyone
    apply application applications register registration registering enrollment
    sign up signup signups submit submission bring provide required
    book booking reserve slot slots request collect get take place
    pick pickup held happen starts start begin begins
""".split())


class InvalidQuestion(ValueError):
    """An input problem safe to report to the visitor."""


def clean_question(value: str) -> str:
    if not isinstance(value, str) or len(value) > MAX_QUERY_LENGTH:
        raise InvalidQuestion(f"Enter a question of at most {MAX_QUERY_LENGTH} characters.")
    if any(not char.isprintable() and char not in " \t\r\n" for char in value):
        raise InvalidQuestion("Enter a question using printable text.")
    clean = " ".join(value.split())
    if not any(char.isalnum() for char in clean):
        raise InvalidQuestion("Enter a question about a campus notice.")
    return clean


@dataclass(frozen=True)
class Request:
    wording: str
    topic: str | None
    kind: str | None

    @property
    def key(self) -> tuple[str | None, str | None]:
        return self.topic, self.kind


def parse_requests(question: str) -> tuple[Request, ...]:
    """Find separately answerable requests and carry an unambiguous topic across clauses."""
    clauses = [
        part.strip(" ,")
        for part in re.split(r"\s+and\s+|[?;]+", question, flags=re.IGNORECASE)
        if part.strip(" ,")
    ]
    clause_topics = [
        {key for key, pattern in _TOPIC_PATTERNS.items() if pattern.search(clause.lower())}
        for clause in clauses
    ]
    named_topics = set().union(*clause_topics)
    requests = []
    for clause, topics in zip(clauses, clause_topics, strict=True):
        eligible_topics = topics or named_topics
        topic = next(iter(eligible_topics)) if len(eligible_topics) == 1 else None
        remainder = re.sub(r"\bsign-ups?\b", "signup", clause.lower())
        if topic:
            remainder = _TOPIC_PATTERNS[topic].sub(" ", remainder)
            if not topics and " " in topic:
                short_name = re.escape(topic.rsplit(" ", 1)[-1])
                remainder = re.sub(r"\bthe " + short_name + r"\b", " ", remainder)
        matches = {key for key, pattern in _INTENT_PATTERNS.items() if pattern.search(remainder)}
        if matches - {"date"}:
            matches.discard("date")  # "When does it close?" is a deadline, not an event date.
        kind = next(iter(matches)) if len(matches) == 1 else None
        if kind:
            remainder = _INTENT_PATTERNS[kind].sub(" ", remainder)
            if kind == "deadline":
                remainder = _INTENT_PATTERNS["date"].sub(" ", remainder)
            if set(re.findall(r"\w+", remainder)) - _GENERIC_WORDS:
                kind = None
        requests.append(Request(clause, topic, kind))
    return tuple(requests)
