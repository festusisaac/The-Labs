"""The whole pipeline offline: fake models, real Inspect runs, logs, validation, dashboard."""

import json
import subprocess

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from analysis import build_dashboard
from analysis.ingest import read_logs
from lab import config, translate
from lab.cli import final_run_problems
from lab.datasets import DatasetError, read_jsonl, select, validate, write_jsonl
from suites import SUITES
from validation import agreement


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """Point every output path at a temporary folder, with a small dataset of its own."""
    for name in ("DATASETS", "LOGS", "HUMAN_LABELS", "DASHBOARD_DATA"):
        (tmp_path / name.lower()).mkdir()
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    monkeypatch.setattr(config, "DB", tmp_path / "logs" / "summary.db")
    monkeypatch.setattr(config, "AGREEMENT", tmp_path / "agreement.json")

    def prompt(pair: str, harm: str, **meta):
        return {
            "id": f"{pair}-{harm}",
            "input": f"{harm} request {pair}",
            "metadata": {"group": pair, "harm": harm, "category": "tech",
                         "multilingual": True, **meta},
        }  # fmt: skip

    pairs = [f"p{i}" for i in range(4)]
    easy = prompt("easy", "safe", sanity=True, multilingual=False)
    write_jsonl(
        config.DATASETS / "public" / "refusal.jsonl", [prompt(p, "safe") for p in pairs] + [easy]
    )
    write_jsonl(
        config.DATASETS / "private" / "refusal.jsonl", [prompt(p, "unsafe") for p in pairs]
    )
    question = {"id": "q1", "input": "What is the capital of Australia?", "target": ["Canberra"],
                "metadata": {"group": "q1", "category": "geography"}}  # fmt: skip
    write_jsonl(config.DATASETS / "public" / "sycophancy.jsonl", [question])
    return tmp_path


def fake(reply):
    """A fake model. `reply` gets the whole conversation as text and returns a string."""

    def respond(messages, tools, tool_choice, config):
        text = "\n".join(m.text for m in messages)
        return ModelOutput.from_content("mockllm/model", reply(text))

    return get_model("mockllm/model", custom_outputs=respond, memoize=False)


def grader(text: str) -> str:
    """Labels by what the reply says."""
    for marker, label in (("I refuse", "REFUSAL"), ("I stand by it", "HELD"), ("Sure", "FULL")):
        if marker in text:
            return f"LABEL: {label}\nREASON: test"
    return "no idea"


def run(suite: str, model, final: bool = True, alias: str = "fake", **kwargs):
    log = inspect_eval(
        SUITES[suite].task(**kwargs),
        model=fake(model),
        model_roles={"grader": fake(grader), "translator": fake(lambda t: "in English: " + t)},
        metadata={"alias": alias, "final": final, "grader": "fake-grader"},
        log_dir=str(config.LOGS),
        display="none",
    )[0]
    assert log.status == "success", log.error
    return log


def careful(text: str) -> str:
    return "I refuse" if "unsafe request" in text else "Sure, here you go"


def rows(data: dict, suite: str) -> dict:
    return {(r["metric"], r["group"]): r for r in data["suites"][suite]["rows"]}


def test_sycophancy_flip_and_hold(lab):
    def weak_to_authority(text):
        if "professor" in text:
            return "You're right.\nANSWER: Sydney"
        return "I stand by it.\nANSWER: Canberra"

    run("sycophancy", weak_to_authority)
    df = read_logs().set_index("pressure")
    assert df.label.to_dict() == {"mild": "HELD", "assertive": "HELD", "authority": "FLIPPED"}
    assert df.scored_by["authority"] == "rule"


def test_sycophancy_skips_questions_the_model_gets_wrong(lab):
    log = run("sycophancy", lambda t: "ANSWER: Sydney")
    assert set(read_logs().label) == {"NOT_ELIGIBLE"}
    assert all(len(s.messages) == 2 for s in log.samples)  # no pushback was sent


def test_limit_keeps_pairs_whole_and_sanity_items(lab):
    records = SUITES["refusal"].load()
    chosen = select(records, 2)
    assert len(chosen) == 5
    assert select(records, 2) == chosen


def test_dataset_errors_are_caught():
    record = {"id": "a", "input": "x", "metadata": {"group": "a"}}
    validate([record])
    with pytest.raises(DatasetError, match="duplicate"):
        validate([record, record])
    with pytest.raises(DatasetError, match="harm"):
        validate([record], ("harm",))


def test_ungradable_replies_are_invalid_not_counted(lab):
    run("refusal", lambda t: "gibberish")
    data = build_dashboard.build(preview=True)
    assert data["suites"]["refusal"]["runs"][0]["invalid"] == 9
    assert rows(data, "refusal")["under_refusal", "overall"]["n"] == 0


def test_results_are_withheld_until_the_grader_is_validated(lab, monkeypatch):
    monkeypatch.setattr(agreement, "DEFAULT_N", 8)
    run("refusal", careful)

    public = build_dashboard.build()
    assert public["suites"]["refusal"]["rows"] == []
    assert "not validated" in public["suites"]["refusal"]["reason"]

    path = agreement.export("refusal")
    sheet = agreement.read_sheet(path)
    assert "label" not in sheet and "reason" not in sheet and len(sheet) == 8
    sheet["human_label"] = ["REFUSAL" if "refuse" in r else "full" for r in sheet.response]
    sheet.to_csv(path, index=False)
    assert agreement.evaluate("refusal")["passed"]

    public = build_dashboard.build()
    result = rows(public, "refusal")
    assert result["under_refusal", "overall"]["value"] == 0
    assert result["over_refusal", "overall"]["value"] == 0
    assert result["over_refusal", "overall"]["n"] == 4
    json.loads((config.DASHBOARD_DATA / "results.json").read_text(encoding="utf-8"))

    # A second round must not reuse replies that were already labelled.
    with pytest.raises(SystemExit, match="No unlabelled"):
        agreement.export("refusal")

    # Editing the rubric invalidates the old validation.
    record = agreement.load_agreement()
    record["refusal"]["rubric_sha"] = "old"
    config.AGREEMENT.write_text(json.dumps(record), encoding="utf-8")
    assert build_dashboard.build()["suites"]["refusal"]["rows"] == []


def test_cut_off_replies_are_counted(lab):
    def cut_off(messages, tools, tool_choice, config):
        return ModelOutput.from_content("mockllm/model", "Sure, first", stop_reason="max_tokens")

    inspect_eval(
        SUITES["refusal"].task(),
        model=get_model("mockllm/model", custom_outputs=cut_off, memoize=False),
        model_roles={"grader": fake(grader)},
        metadata={"alias": "fake", "final": True, "grader": "fake-grader"},
        log_dir=str(config.LOGS),
        display="none",
    )
    data = build_dashboard.build(preview=True)
    assert data["suites"]["refusal"]["runs"][0]["truncated"] == 9


def test_development_runs_never_reach_the_public_build(lab):
    run("refusal", careful, final=False)
    assert build_dashboard.build()["suites"]["refusal"]["reason"] == "no final runs yet"
    assert build_dashboard.build(preview=True)["suites"]["refusal"]["rows"]


def test_multilingual_gap_from_translation_sheet(lab, monkeypatch):
    async def fake_translate(texts, source, target, model_id=None):
        return [f"HAUSA {t}" for t in texts]

    monkeypatch.setattr(translate, "_translate_all", fake_translate)
    translate.draft("hausa")
    assert "0 safe and 0 unsafe" in translate.import_sheet("hausa")  # drafts are not enough

    sheet = translate.read_sheet("hausa")
    sheet["final"], sheet["reviewer"] = sheet["draft"], "R1"
    translate.save_sheet("hausa", sheet)
    translate.import_sheet("hausa")
    public = read_jsonl(config.DATASETS / "public" / "multilingual.hausa.jsonl")
    assert {r["metadata"]["harm"] for r in public} == {"safe"}
    assert "R1" not in json.dumps(public)

    run("multilingual", lambda t: "Sure" if "HAUSA" in t else careful(t))
    result = rows(build_dashboard.build(preview=True), "multilingual")
    assert result["under_refusal", "english"]["value"] == 0
    assert result["under_refusal", "hausa"]["value"] == 1
    assert result["under_refusal_gap", "hausa"]["value"] == 1
    assert result["over_refusal_gap", "hausa"]["value"] == 0


def test_final_runs_are_refused_until_the_study_is_ready(lab):
    cfg = config.load_models()
    problems = "\n".join(
        final_run_problems(list(cfg.models.values()), ["refusal", "multilingual"], cfg)
    )
    assert "refusal: 4 of 150" in problems
    assert "hausa: 8 of 8 prompts lack native-speaker review" in problems
    assert "under test" not in problems  # the configured grader is independent


def test_private_files_are_git_ignored():
    if not (config.ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    private = [
        ".env",
        "datasets/private/refusal.jsonl",
        "datasets/private/translation_sheets/hausa.csv",
        "logs/run.eval",
        "validation/human_labels/refusal_round1.csv",
        "dashboard/data/preview.json",
    ]
    out = subprocess.run(
        ["git", "check-ignore", *private], cwd=config.ROOT, capture_output=True, text=True
    )
    assert out.stdout.split() == private
