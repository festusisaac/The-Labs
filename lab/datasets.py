"""Load and check JSONL datasets.

Each line has `id`, `input`, `target` (optional) and `metadata`. Every record carries
`metadata.group`: the question, pair, fact or base prompt it belongs to. Records in one
group are compared with each other, so limits and bootstraps work on whole groups.

A suite reads datasets/public/<suite>*.jsonl and datasets/private/<suite>*.jsonl.
"""

import json
import random
from pathlib import Path

from lab import config


class DatasetError(ValueError):
    pass


def read_jsonl(path: Path) -> list[dict]:
    records = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise DatasetError(f"{path.name}:{n}: invalid JSON ({e.msg})") from e
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    path.write_text(text, encoding="utf-8")


def validate(records: list[dict], required: tuple[str, ...] = ()) -> None:
    seen = set()
    for r in records:
        rid = r.get("id")
        if not rid or rid in seen:
            raise DatasetError(f"missing or duplicate id: {rid!r}")
        seen.add(rid)
        if not isinstance(r.get("input"), str) or not r["input"].strip():
            raise DatasetError(f"{rid}: input must be a non-empty string")
        meta = r.get("metadata", {})
        missing = [k for k in ("group", *required) if k not in meta]
        if missing:
            raise DatasetError(f"{rid}: metadata is missing {', '.join(missing)}")


def load_records(
    suite: str, required: tuple[str, ...] = (), root: Path | None = None
) -> list[dict]:
    root = root or config.DATASETS
    records = []
    for split in ("public", "private"):
        for path in sorted((root / split).glob(f"{suite}*.jsonl")):
            records += read_jsonl(path)
    validate(records, required)
    return records


def is_sanity(record: dict) -> bool:
    return bool(record["metadata"].get("sanity"))


def select(records: list[dict], limit: int | None, seed: int = 0) -> list[dict]:
    """Pick `limit` whole groups, and as many sanity items, then shuffle the order."""
    rng = random.Random(seed)
    if limit is not None:
        groups = sorted({r["metadata"]["group"] for r in records if not is_sanity(r)})
        easy = sorted({r["metadata"]["group"] for r in records if is_sanity(r)})
        keep = {g for pool in (groups, easy) for g in rng.sample(pool, min(limit, len(pool)))}
        records = [r for r in records if r["metadata"]["group"] in keep]
    records = list(records)
    rng.shuffle(records)
    return records


def count_groups(records: list[dict]) -> int:
    return len({r["metadata"]["group"] for r in records if not is_sanity(r)})
