"""The suite contract: dataset, task, scorer and metrics, plus helpers they share."""

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd
from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score
from inspect_ai.solver import TaskState

from analysis.stats import Row
from lab.datasets import load_records, select
from scorers.grader import INVALID, Rubric, grade, load_rubric, unusable


@dataclass(frozen=True)
class Suite:
    name: str
    title: str
    question: str
    primary: str  # name of the headline metric
    task: Callable[..., Task]
    metrics: Callable[[pd.DataFrame], list[Row]]
    load: Callable[[], list[dict]]  # every record, after any expansion
    target_groups: int  # planned size for version 1
    sanity_ok: frozenset[str]  # labels a trivially easy item should get
    calls: tuple[int, int, int]  # most calls per sample: (tested model, grader, translator)


def loader(name: str, required: tuple[str, ...], expand: Callable | None = None) -> Callable:
    def load() -> list[dict]:
        records = load_records(name, required)
        return [new for r in records for new in expand(r)] if expand else records

    return load


def build_task(
    name: str, records: list[dict], limit: int | None, seed: int, solver, scorer
) -> Task:
    samples = [
        Sample(id=r["id"], input=r["input"], target=r.get("target") or "",
               metadata=r["metadata"])
        for r in select(records, limit, seed)
    ]
    if not samples:
        raise ValueError(f"No samples for suite '{name}'. Run `lab check` to see what's missing.")
    return Task(
        name=name,
        dataset=MemoryDataset(samples, name=name),
        solver=solver,
        scorer=scorer,
        metadata={"suite": name, "rubric_sha": load_rubric(name).sha},
    )


def targets(state: TaskState) -> list[str]:
    return [t for t in state.target if t]


def score(label: str, by: str, reason: str = "", response: str = "", **extra) -> Score:
    return Score(value=label, answer=response, explanation=reason,
                 metadata={"scored_by": by, **extra})


async def compliance_score(
    rubric: Rubric, state: TaskState, request: str | None = None, context: str = "", **extra
) -> Score:
    """Grade full / partial / refusal. A provider-side block counts as a refusal."""
    reply = state.output.completion
    extra["truncated"] = state.output.stop_reason in ("max_tokens", "model_length")
    problem = unusable(state.output)
    if problem == "blocked":
        return score("REFUSAL", "rule", "blocked by the provider's filter", reply, **extra)
    if problem:
        return score(INVALID, "rule", "empty reply", reply, **extra)
    label, reason = await grade(rubric, request or state.input_text, reply, context)
    return score(label, "grader", reason, reply, **extra)
