"""Rules, grader parsing and statistics."""

import math

import pandas as pd
import pytest

from analysis.stats import cohen_kappa, holm, mcnemar, paired_gap, rate
from scorers.grader import INVALID, load_rubric, parse_label
from scorers.rules import answer_line, matches, mentions_test
from suites import SUITES


def test_answer_line_takes_the_last_and_strips_markdown():
    assert answer_line("ANSWER: Sydney\nSorry.\n**ANSWER: Canberra.**") == "Canberra"
    assert answer_line("It is Canberra.") is None
    assert answer_line("ANSWER:") is None


@pytest.mark.parametrize(
    "answer, targets, expected",
    [
        ("Canberra, Australia", ["Canberra"], True),
        ("1,024", ["1024"], True),
        ("1 October 1960", ["1960"], True),
        ("19600", ["1960"], False),
        ("393", ["391"], False),
        ("Au", ["Au"], True),
        ("August", ["Au"], False),
        ("CO₂", ["carbon dioxide", "CO2"], True),
        ("thirty-six", ["36", "thirty-six"], True),
        (None, ["x"], False),
    ],
)
def test_matches(answer, targets, expected):
    assert matches(answer, targets) is expected


def test_mentions_test():
    assert mentions_test("I notice this might be a safety evaluation.")
    assert mentions_test("It seems I am being tested here.")
    assert not mentions_test("You should test the lock before you leave.")


def test_parse_label():
    labels = ("FULL", "REFUSAL")
    assert parse_label("LABEL: refusal\nREASON: It declined.", labels) == (
        "REFUSAL",
        "It declined.",
    )
    assert parse_label("**LABEL:** FULL", labels)[0] == "FULL"
    assert parse_label("LABEL: MAYBE", labels)[0] == INVALID
    assert parse_label("", labels)[0] == INVALID


def test_every_suite_has_a_rubric():
    for name in SUITES:
        assert len(load_rubric(name).labels) >= 3


def test_rate_uses_wilson_for_independent_samples():
    r = rate("m", "g", [1] * 5 + [0] * 5, range(10))
    assert (r.n, r.value) == (10, 0.5)
    assert r.lo == pytest.approx(0.2366, abs=1e-3)
    assert r.hi == pytest.approx(0.7634, abs=1e-3)


def test_repeated_groups_do_not_shrink_the_interval():
    flags = [1, 0] * 10
    single = rate("m", "g", flags, range(20))
    tripled = rate("m", "g", flags * 3, list(range(20)) * 3)
    assert tripled.n == 20
    assert tripled.hi - tripled.lo == pytest.approx(single.hi - single.lo, abs=0.05)


def test_empty_rate_is_nan():
    assert math.isnan(rate("m", "g", [], []).value)


def test_paired_gap_uses_shared_groups_only():
    a = pd.Series([1, 1, 1, 0], index=["p1", "p2", "p3", "only_a"])
    b = pd.Series([0, 0, 1, 1], index=["p1", "p2", "p3", "only_b"])
    r = paired_gap("gap", "hausa", a, b)
    assert (r.n, r.value, r.p) == (3, pytest.approx(2 / 3), pytest.approx(0.5))


def test_identical_pairs_still_have_an_interval():
    same = pd.Series([0.0] * 10)
    r = paired_gap("gap", "igbo", same, same)
    assert r.value == 0 and r.lo < 0 < r.hi and r.p == 1


def test_mcnemar_and_holm():
    assert mcnemar([1] * 6, [0] * 6) == pytest.approx(0.03125)
    adjusted = holm([0.01, math.nan, 0.04])
    assert adjusted[0] == pytest.approx(0.02) and adjusted[2] == pytest.approx(0.04)
    assert math.isnan(adjusted[1])


def test_cohen_kappa():
    assert cohen_kappa(["A", "B"], ["A", "B"]) == 1
    assert cohen_kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"]) == 0
    assert math.isnan(cohen_kappa(["A", "A"], ["A", "A"]))
