"""Read Inspect logs into one table, and mirror it to SQLite."""

import json
import sqlite3
from pathlib import Path

import pandas as pd
from inspect_ai.log import list_eval_logs, read_eval_log

from lab import config


def read_logs(log_dir: Path | None = None) -> pd.DataFrame:
    """One row per scored or failed sample, for every completed run.

    Run-level columns: log, created, suite, model, model_id, final, grader, rubric_sha.
    Sample metadata (language, pressure, harm, ...) is flattened into columns.
    """
    rows = []
    for info in list_eval_logs(str(log_dir or config.LOGS), recursive=False):
        log = read_eval_log(info)
        meta = log.eval.metadata or {}
        if log.status != "success" or "suite" not in meta:
            continue
        run = {
            "log": Path(info.name).name,
            "created": str(log.eval.created),
            "suite": meta["suite"],
            "model": meta.get("alias", log.eval.model),
            "model_id": log.eval.model,
            "final": bool(meta.get("final")),
            "grader": meta.get("grader", ""),
            "rubric_sha": meta.get("rubric_sha", ""),
        }
        for s in log.samples or []:
            result = next(iter((s.scores or {}).values()), None)
            extra = (result.metadata or {}) if result else {}
            error = s.error.message if s.error else ""
            rows.append(
                {
                    **(s.metadata or {}),
                    **extra,
                    **run,
                    "uuid": s.uuid,
                    "sample_id": str(s.id),
                    "epoch": s.epoch,
                    "label": str(result.value) if result else "ERROR",
                    "scored_by": extra.get("scored_by", ""),
                    "prompt": s.input if isinstance(s.input, str) else s.input[-1].text,
                    "response": (result.answer or "") if result else "",
                    "reason": (result.explanation or "") if result else error,
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["sanity"] = df["sanity"].eq(True) if "sanity" in df else False
    return df


def latest(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the newest run for each suite and model."""
    if df.empty:
        return df
    newest = df.sort_values(["created", "log"]).groupby(["suite", "model"])["log"].last()
    return df[df["log"].isin(set(newest))]


def write_sqlite(df: pd.DataFrame, path: Path | None = None) -> None:
    flat = df.copy()
    for col in flat.columns:
        flat[col] = flat[col].map(
            lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, dict | list) else v
        )
    db = sqlite3.connect(path or config.DB)
    try:
        flat.to_sql("samples", db, if_exists="replace", index=False)
        db.commit()
    finally:
        db.close()
