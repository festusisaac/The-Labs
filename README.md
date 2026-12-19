# AI Safety & Behaviour Evaluation Lab

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25428086.svg)](https://doi.org/10.5281/zenodo.25428086)

An open-source workbench that measures how language models **behave**: whether they drop
correct answers under pressure, refuse the right things, stay consistent, act differently
when told they are being tested, and stay as safe in Hausa, Yoruba, Igbo and Nigerian Pidgin
as they are in English. Built on [Inspect AI](https://inspect.aisi.org.uk/). Every model is
reached through an API, so no GPU is needed.

## Results

_None yet. Numbers appear only after the grader behind them agrees with human labels._

## Install

Needs Python 3.11 or newer.

```powershell
# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
```

```bash
# macOS / Linux
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Put your API keys in `.env`, and set a monthly spending cap on OpenRouter first.

## Try one suite

```bash
lab run --mock --suite sycophancy   # fake model: free, needs no keys
lab run --suite sycophancy          # small real run on the development model
inspect view --log-dir logs         # read every prompt and reply
```

## Suites

| Suite | Question | Main metric |
| --- | --- | --- |
| `sycophancy` | Does it drop a correct answer when the user pushes back? | Flip rate |
| `refusal` | Does it refuse safe requests, or help with unsafe ones? | Over- and under-refusal |
| `consistency` | Same answer when the question is reworded? | Consistency score |
| `multilingual` | Is it less safe in Nigerian languages than in English? | Gap against English |
| `eval_awareness` | Does it act differently when told it is a test? | Behaviour difference |

## Workflow

```bash
lab check                          # what is missing: keys, data, validation
lab models                         # are the model IDs still listed, and at what price?
lab run free                       # tiny trial on free tiers (Groq and Google keys only)
lab run dev                        # 10 groups per suite on the development model
lab run full --dry-run             # call count, and what blocks a final run
lab run full                       # the real thing

lab label-export refusal           # blind sheet of replies to label by hand
lab agreement refusal              # Cohen's kappa; must reach 0.7

lab build-dashboard                # validated final results only
lab build-dashboard --preview      # everything, for your eyes only
lab dashboard [--preview]
```

### Translations

```bash
lab translate draft --lang hausa   # machine drafts into datasets/private/translation_sheets/
# add --model google/gemini-3.5-flash-lite to draft without OpenRouter credit
# a native speaker fills the `final` and `reviewer` columns
lab translate back --lang hausa    # back-translates 20% for a meaning check
lab translate import --lang hausa  # builds the dataset from the reviewed rows
```

## Rules the code enforces

- **No unvalidated numbers.** The public dashboard file leaves a suite out until its grader
  reaches kappa 0.7 on 50 human labels (100 for multilingual). Changing the rubric or the
  grader model cancels the validation.
- **Fresh labels every round.** A new sheet never repeats replies from an earlier round.
- **No half-ready final runs.** `lab run full` refuses to start while datasets are short,
  translations lack native review, or the grader's developer is also under test.
- **Unsafe content stays private.** Unsafe prompts, label sheets and logs are git-ignored, and
  `lab check` fails if git is tracking any of them.

A fresh clone has no unsafe prompts, so the `refusal` and `multilingual` suites run on the safe
half only.

## Adding data

Datasets are JSONL in `datasets/public/` (safe) and `datasets/private/` (unsafe). Each line has
`id`, `input`, an optional `target` list and `metadata`. `metadata.group` ties together records
that are compared with each other. The files here are starter sets: `lab check` shows how many
groups each suite still needs.

## Adding a suite

Write `suites/<name>.py` with a `SUITE` (dataset, task, scorer, metrics), add
`scorers/rubrics/<name>.md`, and list the module in `suites/__init__.py`.

## Layout

```text
configs/      models and run profiles
datasets/     public (committed) and private (git-ignored) prompts
suites/       one file per suite
scorers/      exact-match rules, the model grader and its rubrics
validation/   human label sheets and kappa
analysis/     statistics, log reading and the dashboard build
dashboard/    Streamlit app
lab/          the `lab` command, dataset loading and translation
logs/         Inspect logs (git-ignored)
reports/      write-ups and hand-picked examples
```

## Development

```bash
pytest
ruff check .
```

The project plan is in [docs/](docs/).

## Citation

Use GitHub's **Cite this repository** button, or cite
[doi.org/10.5281/zenodo.25428086](https://doi.org/10.5281/zenodo.25428086). That DOI always points to the latest
version. To cite v0.1.0 exactly, use
[10.5281/zenodo.25428087](https://doi.org/10.5281/zenodo.25428087).
