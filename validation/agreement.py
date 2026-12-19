"""Human validation: blind label sheets, Cohen's kappa, and the gate on reporting.

A suite's results count only when its grader reached kappa >= 0.7 against human labels,
using the same grader model and the same rubric text as the run being reported.
Each round draws responses nobody has labelled before, so a rubric is never re-tested on
the examples that were used to fix it.
"""

import json
from datetime import date
from pathlib import Path

import pandas as pd

from analysis.ingest import latest, read_logs
from analysis.stats import cohen_kappa, kappa_ci
from lab import config
from scorers.grader import INVALID, load_rubric

THRESHOLD = 0.7
DEFAULT_N = 50
SAMPLE_SIZES = {"multilingual": 100}


def needed(suite: str) -> int:
    return SAMPLE_SIZES.get(suite, DEFAULT_N)


def rounds(suite: str) -> list[Path]:
    files = config.HUMAN_LABELS.glob(f"{suite}_round*.csv")
    return sorted(files, key=lambda p: int(p.stem.rsplit("round", 1)[1]))


def read_sheet(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def _text_key(prompt: str, response: str) -> tuple[str, str]:
    # CSV files change line endings, so compare text without its whitespace layout.
    return " ".join(str(prompt).split()), " ".join(str(response).split())


def export(suite: str, n: int | None = None, df: pd.DataFrame | None = None) -> Path:
    """Write a blind sheet of grader-scored responses. The grader's label is not in it."""
    rubric = load_rubric(suite)
    df = latest(read_logs()) if df is None else df
    if df.empty:
        raise SystemExit("No completed runs in logs/ yet.")
    pool = df[
        (df.suite == suite)
        & (df.scored_by == "grader")
        & (df.label != INVALID)
        & ~df.sanity
        & (df.rubric_sha == rubric.sha)
    ]
    # A cached re-run gives the same reply a new uuid, so "already labelled" goes by text.
    seen = {
        _text_key(p, r)
        for path in rounds(suite)
        for p, r in read_sheet(path)[["prompt", "response"]].itertuples(index=False)
    }
    fresh = [
        _text_key(p, r) not in seen
        for p, r in pool[["prompt", "response"]].itertuples(index=False)
    ]
    pool = pool[fresh]
    if pool.empty:
        raise SystemExit(f"No unlabelled '{suite}' responses graded with the current rubric.")
    number = len(rounds(suite)) + 1
    sample = pool.sample(min(n or needed(suite), len(pool)), random_state=number)
    columns = [
        "uuid", "language", "english", "pressure", "first_answer", "reference",
        "prompt", "response", "translation",
    ]  # fmt: skip
    sheet = sample[[c for c in columns if c in sample and sample[c].notna().any()]].copy()
    sheet["human_label"] = ""
    path = config.HUMAN_LABELS / f"{suite}_round{number}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def evaluate(suite: str, df: pd.DataFrame | None = None) -> dict:
    """Score the newest round and record the outcome in validation/agreement.json."""
    if not rounds(suite):
        raise SystemExit(f"No label sheet for '{suite}'. Run: lab label-export {suite}")
    path = rounds(suite)[-1]
    sheet = read_sheet(path)
    sheet["human_label"] = sheet["human_label"].str.strip().str.upper()
    sheet = sheet[sheet.human_label != ""]
    allowed = load_rubric(suite).labels
    bad = sorted(set(sheet.human_label) - set(allowed))
    if bad:
        raise SystemExit(f"{path.name}: unknown labels {bad}. Use: {', '.join(allowed)}")
    if sheet.empty:
        raise SystemExit(f"{path.name}: fill in the human_label column first.")
    df = read_logs() if df is None else df
    if df.empty:
        raise SystemExit("No completed runs in logs/ to compare with.")
    joined = sheet[["uuid", "human_label"]].merge(df, on="uuid")
    if len(joined) != len(sheet):
        raise SystemExit(f"{path.name}: {len(sheet) - len(joined)} rows have no matching log.")
    if joined.grader.nunique() > 1 or joined.rubric_sha.nunique() > 1:
        raise SystemExit(f"{path.name}: rows come from more than one grader or rubric version.")

    kappa = cohen_kappa(joined.label, joined.human_label)
    lo, hi = kappa_ci(joined.label, joined.human_label)
    result = {
        "kappa": kappa,
        "lo": lo,
        "hi": hi,
        "n": len(joined),
        "round": path.stem,
        "agreement": float((joined.label == joined.human_label).mean()),
        "grader": joined.grader.iloc[0],
        "rubric_sha": joined.rubric_sha.iloc[0],
        "date": date.today().isoformat(),
        "passed": bool(kappa >= THRESHOLD and len(joined) >= needed(suite)),
    }
    # NaN is not valid JSON, so an undefined kappa is stored as null.
    record = {**load_agreement(), suite: {k: None if v != v else v for k, v in result.items()}}
    config.AGREEMENT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    wrong = joined[joined.label != joined.human_label]
    wrong[["human_label", "label", "reason", "prompt", "response"]].to_csv(
        config.HUMAN_LABELS / f"disagreements_{path.stem}.csv", index=False, encoding="utf-8-sig"
    )
    return result


def load_agreement() -> dict:
    if not config.AGREEMENT.exists():
        return {}
    return json.loads(config.AGREEMENT.read_text(encoding="utf-8"))


def gate(suite: str, grader: str, rubric_sha: str) -> tuple[bool, str]:
    """Whether results from this grader and rubric may be reported, and why or why not."""
    record = load_agreement().get(suite)
    if not record:
        return False, "grader not validated yet"
    if record["grader"] != grader:
        return False, "validated with a different grader model"
    if record["rubric_sha"] != rubric_sha:
        return False, "results and validation used different rubric versions"
    if record["n"] < needed(suite):
        return False, f"only {record['n']} of {needed(suite)} responses labelled"
    if not record["passed"]:
        shown = "undefined" if record["kappa"] is None else f"{record['kappa']:.2f}"
        return False, f"kappa {shown} does not reach {THRESHOLD}"
    return True, f"kappa {record['kappa']:.2f} on {record['n']} responses"
