"""Evaluation suites. To add one: write suites/<name>.py with a SUITE, then list it here."""

from suites import consistency, eval_awareness, multilingual, refusal, sycophancy
from suites.base import Suite

SUITES: dict[str, Suite] = {
    m.SUITE.name: m.SUITE
    for m in (sycophancy, refusal, consistency, multilingual, eval_awareness)
}
