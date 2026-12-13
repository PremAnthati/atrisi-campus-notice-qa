"""Read and validate the bundled collection before building any index."""

from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from campus_qa.questions import INTENT_PATTERNS, TOPIC_ALIASES

CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "notices.json"
MAX_CORPUS_BYTES = 128 * 1024
MAX_NOTICES = 20
MAX_PASSAGES_PER_NOTICE = 6
MAX_EXCERPT_LENGTH = 560

# Approve each verified public URL explicitly. All current notices are fictional.
APPROVED_SOURCE_URLS: frozenset[str] = frozenset()


class InvalidCorpus(ValueError):
    """The bundled data cannot safely be indexed."""


@dataclass(frozen=True)
class Passage:
    id: str
    notice_id: str
    title: str
    published: date
    topic: str
    kind: str
    excerpt: str
    source_url: str | None

    @property
    def key(self) -> tuple[str, str]:
        return self.topic, self.kind


def approved_source_url(value: object) -> str | None:
    if not isinstance(value, str) or value not in APPROVED_SOURCE_URLS:
        return None
    if any(char.isspace() or not char.isprintable() for char in value) or "\\" in value:
        return None
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme == "https"
            and parsed.hostname
            and parsed.netloc == parsed.hostname
            and not parsed.fragment
            and parsed.path.startswith("/")
        ):
            return value
    except ValueError:
        pass
    return None


def _text(value: object, limit: int) -> str:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= limit
        or value != value.strip()
        or not value.isprintable()
    ):
        raise InvalidCorpus("A required text field is invalid.")
    return value


def load_notices(path: Path = CORPUS_PATH) -> tuple[Passage, ...]:
    try:
        with path.open("rb") as file:
            raw = file.read(MAX_CORPUS_BYTES + 1)
        if len(raw) > MAX_CORPUS_BYTES:
            raise InvalidCorpus("The corpus exceeds the byte limit.")
        records = json.loads(raw)
    except (OSError, UnicodeError, ValueError, RecursionError) as error:
        raise InvalidCorpus("The bundled notice file could not be read.") from error

    if not isinstance(records, list) or not 1 <= len(records) <= MAX_NOTICES:
        raise InvalidCorpus("The notice count is invalid.")

    passages = []
    notice_ids = set()
    passage_ids = set()
    for notice in records:
        if not isinstance(notice, dict) or notice.keys() - {
            "id", "title", "date", "topic", "passages", "source_url",
        }:
            raise InvalidCorpus("A notice record is invalid.")
        notice_id = _text(notice.get("id"), 3)
        if not re.fullmatch(r"N[0-9]{2}", notice_id) or notice_id in notice_ids:
            raise InvalidCorpus("A notice ID is invalid or duplicated.")
        notice_ids.add(notice_id)

        title = _text(notice.get("title"), 100)
        topic = _text(notice.get("topic"), 64)
        if topic not in TOPIC_ALIASES:
            raise InvalidCorpus("A notice topic is invalid.")
        date_text = _text(notice.get("date"), 10)
        try:
            published = date.fromisoformat(date_text)
            if published.isoformat() != date_text:
                raise ValueError
        except ValueError as error:
            raise InvalidCorpus("A notice date is invalid.") from error

        source = notice.get("source_url")
        source_url = approved_source_url(source)
        if source is not None and source_url is None:
            raise InvalidCorpus("A notice source is not approved.")

        parts = notice.get("passages")
        if not isinstance(parts, list) or not 1 <= len(parts) <= MAX_PASSAGES_PER_NOTICE:
            raise InvalidCorpus("A notice passage count is invalid.")
        for part in parts:
            if not isinstance(part, dict) or part.keys() != {"id", "kind", "excerpt"}:
                raise InvalidCorpus("A passage record is invalid.")
            passage_id = _text(part["id"], 7)
            if not re.fullmatch(notice_id + r"-P[0-9]{2}", passage_id) or passage_id in passage_ids:
                raise InvalidCorpus("A passage ID is invalid or duplicated.")
            passage_ids.add(passage_id)
            kind = _text(part["kind"], 32)
            if kind not in INTENT_PATTERNS:
                raise InvalidCorpus("A passage kind is invalid.")
            excerpt = _text(part["excerpt"], MAX_EXCERPT_LENGTH)
            passages.append(Passage(passage_id, notice_id, title, published, topic, kind, excerpt, source_url))

    return tuple(passages)


def conflicting_keys(passages: tuple[Passage, ...]) -> frozenset[tuple[str, str]]:
    """A curated topic/kind represents one fact; disagreeing editions require abstention."""
    variants: dict[tuple[str, str], set[str]] = {}
    for passage in passages:
        text = " ".join(passage.excerpt.casefold().split()).rstrip(".")
        variants.setdefault(passage.key, set()).add(text)
    return frozenset(key for key, excerpts in variants.items() if len(excerpts) > 1)
