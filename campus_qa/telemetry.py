"""Measure request stages without logging questions, passages, or identifiers."""

from contextlib import contextmanager
import json
import logging
from time import perf_counter

LOGGER = logging.getLogger("atrisi.latency")
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False
if not LOGGER.handlers:
    LOGGER.addHandler(logging.StreamHandler())


class Timings:
    def __init__(self) -> None:
        self.ms: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        start = perf_counter()
        try:
            yield
        finally:
            elapsed = (perf_counter() - start) * 1000
            self.ms[name] = self.ms.get(name, 0.0) + elapsed

    def log(self) -> None:
        LOGGER.info(
            "notice_latency_ms %s",
            json.dumps({name: round(value, 3) for name, value in self.ms.items()}, sort_keys=True),
        )
