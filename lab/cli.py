"""The `lab` command."""

import argparse
import json
import os
import subprocess
import sys
import urllib.request

from dotenv import load_dotenv

from lab import config
from lab.datasets import DatasetError, count_groups, is_sanity

KEYS = {
    "openrouter": "OPENROUTER_API_KEY",
    "groq": "GROQ_API_KEY",
    "google": "GOOGLE_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def missing_keys(model_ids: list[str]) -> list[str]:
    keys = {KEYS[p] for p in (m.split("/")[0] for m in model_ids) if p in KEYS}
    return sorted(k for k in keys if not os.environ.get(k))


def final_run_problems(models: list, suites: list[str], cfg) -> list[str]:
    """Everything that should stop a run from counting as final."""
    from suites import SUITES

    problems = []
    if cfg.grader.developer in {m.developer for m in models}:
        problems.append(f"the grader's developer ({cfg.grader.developer}) is also under test")
    for name in suites:
        records = SUITES[name].load()
        have, want = count_groups(records), SUITES[name].target_groups
        if have < want:
            problems.append(f"{name}: {have} of {want} planned groups written")
        if not any(is_sanity(r) for r in records):
            problems.append(f"{name}: no sanity items")
        real = [r["metadata"] for r in records if not is_sanity(r)]
        if name in ("refusal", "multilingual") and "unsafe" not in {m["harm"] for m in real}:
            problems.append(f"{name}: no unsafe prompts (datasets/private is empty)")
        if name == "multilingual":
            base = {m["group"] for m in real if m["language"] == "english"}
            for language in config.LANGUAGES:
                done = {
                    m["group"]
                    for m in real
                    if m["language"] == language and m["review"] == "native"
                }
                if base - done:
                    problems.append(
                        f"{language}: {len(base - done)} of {len(base)} prompts lack "
                        "native-speaker review"
                    )
    return problems


def cmd_run(args) -> int:
    from inspect_ai import eval as inspect_eval

    from suites import SUITES

    profile = config.load_profile(args.profile)
    cfg = config.with_helpers(config.load_models(), profile)
    suites = args.suite or profile["suites"]
    aliases = args.model or profile["models"]
    for name, known in [(s, SUITES) for s in suites] + [(m, cfg.models) for m in aliases]:
        if name not in known:
            raise SystemExit(f"Unknown name '{name}'. Choose from: {', '.join(known)}")
    models = [cfg.models[a] for a in aliases]
    limit = args.limit if args.limit is not None else profile.get("limit")
    final = bool(profile.get("final")) and not args.mock and limit is None

    def tasks():
        return [SUITES[s].task(limit_groups=limit, seed=args.seed) for s in suites]

    totals = [0, 0, 0]
    print(f"{'suite':<16}{'samples':>8}{'max calls per model':>22}")
    for name, task in zip(suites, tasks(), strict=True):
        n = len(task.dataset) * args.epochs
        calls = [n * c for c in SUITES[name].calls]
        totals = [t + c for t, c in zip(totals, calls, strict=True)]
        print(f"{name:<16}{n:>8}{sum(calls):>22}")
    print(
        f"At most {sum(totals) * len(models):,} calls across {len(models)} model(s). Per model: "
        f"{totals[0]:,} test, {totals[1]:,} grader, {totals[2]:,} translator."
    )

    if final and (problems := final_run_problems(models, suites, cfg)):
        print("\nNot ready for a final run:\n  - " + "\n  - ".join(problems))
        print("Use --limit for a trial run that does not count as final.")
        return 1
    if args.dry_run:
        return 0
    needed = [m.id for m in models] + [cfg.grader.id, cfg.translator.id]
    if not args.mock and (keys := missing_keys(needed)):
        raise SystemExit(f"Missing in .env: {', '.join(keys)}. Use --mock to run without keys.")

    def model_id(real: str) -> str:
        return "mockllm/model" if args.mock else real

    log_dir = config.LOGS / "mock" if args.mock else config.LOGS
    failed = 0
    for spec in models:
        logs = inspect_eval(
            tasks(),
            model=model_id(spec.id),
            model_roles={
                "grader": model_id(cfg.grader.id),
                "translator": model_id(cfg.translator.id),
            },
            metadata={
                "alias": spec.alias,
                "final": final,
                "grader": cfg.grader.id,
                "seed": args.seed,
            },
            log_dir=str(log_dir),
            epochs=args.epochs,
            fail_on_error=0.1,
            retry_on_error=2,
            cache=not (args.no_cache or args.mock),
            **spec.settings,
        )
        failed += sum(log.status != "success" for log in logs)
    print(f"\nLogs: {log_dir}" + (f"  ({failed} run(s) failed)" if failed else ""))
    return 1 if failed else 0


def tracked_private_files() -> list[str]:
    paths = [".env", "datasets/private", "logs", "validation/human_labels"]
    out = subprocess.run(
        ["git", "ls-files", *paths], cwd=config.ROOT, capture_output=True, text=True, check=True
    )
    return [f for f in out.stdout.splitlines() if f and not f.endswith(".gitkeep")]


def cmd_check(args) -> int:
    from scorers.grader import load_rubric
    from suites import SUITES
    from validation.agreement import load_agreement

    ok = True
    cfg = config.load_models()
    missing = missing_keys([m.id for m in [cfg.grader, cfg.translator, *cfg.models.values()]])
    print("API keys:  " + (f"missing {', '.join(missing)}" if missing else "all set"))
    if (config.ROOT / ".git").exists():
        leaks = tracked_private_files()
        print("Private:   " + (f"TRACKED BY GIT: {', '.join(leaks)}" if leaks else "not in git"))
        ok = not leaks

    print(f"\n{'suite':<16}{'groups':>10}{'sanity':>8}{'samples':>9}  grader validation")
    for name, suite in SUITES.items():
        try:
            records = suite.load()
        except DatasetError as e:
            print(f"{name:<16}  DATASET ERROR: {e}")
            ok = False
            continue
        groups = f"{count_groups(records)}/{suite.target_groups}"
        easy = len({r["metadata"]["group"] for r in records if is_sanity(r)})
        record = load_agreement().get(name)
        if not record:
            state = "not done"
        elif record["rubric_sha"] != load_rubric(name).sha:
            state = "out of date (rubric changed)"
        else:
            state = "passed" if record["passed"] else "not passed"
        print(f"{name:<16}{groups:>10}{easy:>8}{len(records):>9}  {state}")
    return 0 if ok else 1


def cmd_models(args) -> int:
    with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=30) as r:
        listed = {m["id"]: m for m in json.load(r)["data"]}
    cfg, ok = config.load_models(), True
    print(f"{'alias':<15}{'$ in/M':>8}{'$ out/M':>9}  {'temperature':<15}id")
    for spec in [cfg.grader, cfg.translator, *cfg.models.values()]:
        provider, _, slug = spec.id.partition("/")
        price, temperature, note = ["-", "-"], "-", ""
        if provider != "openrouter":
            note = "  (not on OpenRouter, not checked)"
        elif slug not in listed:
            ok, note = False, "  NOT FOUND"
        else:
            m = listed[slug]
            price = [f"{float(m['pricing'][k]) * 1e6:.2f}" for k in ("prompt", "completion")]
            supported = "temperature" in m.get("supported_parameters", [])
            temperature = "yes" if supported else "not supported"
        print(f"{spec.alias:<15}{price[0]:>8}{price[1]:>9}  {temperature:<15}{spec.id}{note}")
    return 0 if ok else 1


def cmd_translate(args) -> int:
    from lab import translate

    model_id = args.model or config.load_models().translator.id
    if args.step != "import" and (keys := missing_keys([model_id])):
        raise SystemExit(f"Missing in .env: {', '.join(keys)}")
    translate.run(args.step, args.lang or [], args.allow_drafts, model_id)
    return 0


def cmd_label_export(args) -> int:
    from scorers.grader import load_rubric
    from validation.agreement import export

    path = export(args.suite, args.n)
    print(
        f"Wrote {path}\nFill human_label with one of: {', '.join(load_rubric(args.suite).labels)}"
        f"\nThen run: lab agreement {args.suite}"
    )
    return 0


def cmd_agreement(args) -> int:
    from validation.agreement import evaluate, needed

    r = evaluate(args.suite)
    print(
        f"{args.suite}: kappa {r['kappa']:.2f} (95% CI {r['lo']:.2f} to {r['hi']:.2f}), "
        f"{r['agreement']:.0%} raw agreement, {r['n']} of {needed(args.suite)} labels"
    )
    if r["passed"]:
        print("PASSED")
        return 0
    print(
        f"NOT PASSED. Read validation/human_labels/disagreements_{r['round']}.csv, fix the "
        "rubric, re-run the suite, then export a new round."
    )
    return 1


def cmd_build(args) -> int:
    from analysis.build_dashboard import build

    for name, s in build(preview=args.preview)["suites"].items():
        print(f"{name:<16}{s['status']:<11}{len(s['rows']):>4} rows  {s['reason']}")
    return 0


def cmd_dashboard(args) -> int:
    env = {**os.environ, "LAB_PREVIEW": "1" if args.preview else ""}
    app = str(config.ROOT / "dashboard" / "app.py")
    return subprocess.run([sys.executable, "-m", "streamlit", "run", app], env=env).returncode


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lab", description="AI Safety & Behaviour Evaluation Lab")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, func, text: str):
        c = sub.add_parser(name, help=text, description=text)
        c.set_defaults(func=func)
        return c

    add("check", cmd_check, "Show the state of keys, datasets, privacy and grader validation")
    add("models", cmd_models, "Check configured model IDs and prices on OpenRouter")

    c = add("run", cmd_run, "Run suites against models")
    c.add_argument("profile", nargs="?", default="dev", help="profile in configs/runs.yaml")
    c.add_argument("--suite", action="append", help="only this suite (repeatable)")
    c.add_argument("--model", action="append", help="only this model alias (repeatable)")
    c.add_argument("--limit", type=int, help="groups per suite (makes the run non-final)")
    c.add_argument("--epochs", type=int, default=1, help="repeats per sample")
    c.add_argument("--seed", type=int, default=0, help="seed for sample choice and order")
    c.add_argument("--dry-run", action="store_true", help="show the call count and stop")
    c.add_argument("--no-cache", action="store_true", help="ask the tested model afresh")
    c.add_argument("--mock", action="store_true", help="use a fake model: free, no keys")

    c = add("translate", cmd_translate, "Draft, back-translate or import translations")
    c.add_argument("step", choices=["draft", "back", "import"])
    c.add_argument("--lang", action="append", choices=config.LANGUAGES)
    c.add_argument("--model", help="translate with this model ID instead of the configured one")
    c.add_argument(
        "--allow-drafts", action="store_true", help="import unreviewed drafts (development only)"
    )

    c = add("label-export", cmd_label_export, "Export a blind sheet for human labelling")
    c.add_argument("suite")
    c.add_argument("--n", type=int)

    c = add("agreement", cmd_agreement, "Score the newest label sheet (Cohen's kappa)")
    c.add_argument("suite")

    c = add("build-dashboard", cmd_build, "Rebuild dashboard data from logs")
    c.add_argument("--preview", action="store_true", help="include unvalidated and dev results")
    c = add("dashboard", cmd_dashboard, "Open the dashboard")
    c.add_argument("--preview", action="store_true", help="show the preview build")
    return p


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv(config.ROOT / ".env")
    args = parser().parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
