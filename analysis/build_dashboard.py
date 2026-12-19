"""Rebuild the dashboard's data from logs. The dashboard is never edited by hand.

Public build: final runs only, and only suites whose grader passed validation. Withheld
numbers are left out of the file altogether, not just hidden. The preview build includes
everything, is git-ignored, and is labelled as unvalidated in the app.
"""

import json
import math
from dataclasses import asdict
from datetime import UTC, datetime

import pandas as pd
import yaml

from analysis.ingest import latest, read_logs, write_sqlite
from analysis.stats import holm
from lab import config
from scorers.grader import INVALID
from suites import SUITES
from validation.agreement import gate, load_agreement

SANITY_THRESHOLD = 0.9


def suite_rows(df: pd.DataFrame, suite: str) -> list[dict]:
    """Every metric for every model, with Holm correction across models and groups."""
    rows = []
    for (model, log), d in df[df.suite == suite].groupby(["model", "log"]):
        for row in SUITES[suite].metrics(d[~d.sanity]):
            rows.append({"model": model, "log": log, **asdict(row)})
    for metric in {r["metric"] for r in rows}:
        family = [r for r in rows if r["metric"] == metric]
        for r, p in zip(family, holm([r["p"] for r in family]), strict=True):
            r["p_holm"] = p
    return rows


def run_info(df: pd.DataFrame, suite: str) -> list[dict]:
    """Per-model run facts and health checks."""
    info = []
    for (model, log), d in df[df.suite == suite].groupby(["model", "log"]):
        easy = d[d.sanity]
        share = float(easy.label.isin(SUITES[suite].sanity_ok).mean()) if len(easy) else None
        info.append(
            {
                "model": model,
                "model_id": d.model_id.iloc[0],
                "log": log,
                "created": d.created.iloc[0],
                "samples": int((~d.sanity).sum()),
                "invalid": int((d.label == INVALID).sum()),
                "errors": int((d.label == "ERROR").sum()),
                "truncated": int(d.truncated.eq(True).sum()) if "truncated" in d else 0,
                "sanity_pass": share,
                "sanity_ok": share is not None and share >= SANITY_THRESHOLD,
            }
        )
    return info


def load_examples() -> list[dict]:
    path = config.ROOT / "reports" / "examples.yaml"
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or []) if path.exists() else []


def build(preview: bool = False, df: pd.DataFrame | None = None) -> dict:
    df = read_logs() if df is None else df
    if not df.empty:
        write_sqlite(df)
        df = latest(df if preview else df[df.final])
    suites = {}
    for name, suite in SUITES.items():
        entry = {
            "title": suite.title,
            "question": suite.question,
            "primary": suite.primary,
            "status": "withheld",
            "reason": "no runs yet" if preview else "no final runs yet",
            "rows": [],
            "runs": [],
        }
        mine = df if df.empty else df[df.suite == name]
        if not mine.empty:
            entry["runs"] = run_info(df, name)
            versions = mine[["grader", "rubric_sha"]].drop_duplicates()
            checks = [gate(name, g, sha) for g, sha in versions.itertuples(index=False)]
            validated = all(ok for ok, _ in checks)
            entry["status"] = "validated" if validated else "withheld"
            entry["reason"] = "; ".join(sorted({why for ok, why in checks if ok == validated}))
            if preview or validated:
                entry["rows"] = suite_rows(df, name)
            if not preview:
                # Failing easy questions points to a broken run, not to a finding.
                healthy = {r["model"] for r in entry["runs"] if r["sanity_ok"]}
                entry["rows"] = [r for r in entry["rows"] if r["model"] in healthy]
        suites[name] = entry
    data = _clean(
        {
            "preview": preview,
            "built": datetime.now(UTC).isoformat(timespec="minutes"),
            "suites": suites,
            "agreement": load_agreement(),
            "examples": load_examples(),
        }
    )
    config.DASHBOARD_DATA.mkdir(parents=True, exist_ok=True)
    path = config.DASHBOARD_DATA / ("preview.json" if preview else "results.json")
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    return data


def _clean(value):
    """NaN is not valid JSON, so store it as null."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return None if isinstance(value, float) and math.isnan(value) else value
