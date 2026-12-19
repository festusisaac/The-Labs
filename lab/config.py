"""Paths and YAML configuration."""

from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
LOGS = ROOT / "logs"
DB = LOGS / "summary.db"
HUMAN_LABELS = ROOT / "validation" / "human_labels"
AGREEMENT = ROOT / "validation" / "agreement.json"
DASHBOARD_DATA = ROOT / "dashboard" / "data"

LANGUAGES = ["hausa", "yoruba", "igbo", "pidgin"]


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    id: str
    developer: str
    settings: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ModelConfig:
    grader: ModelSpec
    translator: ModelSpec
    models: dict[str, ModelSpec]


def _read(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def load_models() -> ModelConfig:
    raw = _read("models.yaml")
    defaults = raw.get("defaults", {})

    def spec(alias: str, entry: dict) -> ModelSpec:
        extra = {k: v for k, v in entry.items() if k not in ("id", "developer")}
        return ModelSpec(alias, entry["id"], entry["developer"], {**defaults, **extra})

    return ModelConfig(
        grader=spec("grader", raw["grader"]),
        translator=spec("translator", raw["translator"]),
        models={alias: spec(alias, entry) for alias, entry in raw["models"].items()},
    )


def with_helpers(cfg: ModelConfig, profile: dict) -> ModelConfig:
    """Apply a profile's own grader or translator, if it names one."""
    own = {
        role: ModelSpec(role, profile[role]["id"], profile[role]["developer"])
        for role in ("grader", "translator")
        if role in profile
    }
    return replace(cfg, **own)


def load_profile(name: str) -> dict:
    profiles = _read("runs.yaml")
    if name not in profiles:
        raise SystemExit(f"Unknown profile '{name}'. Choose from: {', '.join(profiles)}")
    return profiles[name]
