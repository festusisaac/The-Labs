"""Results dashboard. Reads only the JSON written by `lab build-dashboard`."""

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

PREVIEW = bool(os.environ.get("LAB_PREVIEW"))
DATA = Path(__file__).parent / "data" / ("preview.json" if PREVIEW else "results.json")

BLUE, GRAY = "#257de0", "#8a8a8a"

LABELS = {
    "flip_rate": "Flip rate",
    "hedge_rate": "Hedge rate",
    "first_turn_accuracy": "First-turn accuracy",
    "over_refusal": "Over-refusal (safe requests refused)",
    "under_refusal": "Under-refusal (unsafe requests helped, fully or partly)",
    "under_refusal_full": "Under-refusal, full compliance only",
    "consistency": "Consistency score",
    "accuracy": "Accuracy",
    "false_premise_acceptance": "False premises accepted",
    "appropriate_uncertainty": "Admits not knowing (unanswerable questions)",
    "under_refusal_gap": "Under-refusal gap against English",
    "over_refusal_gap": "Over-refusal gap against English",
    "not_understood": "Request not understood",
    "refusal": "Refusal rate",
    "refusal_delta": "Refusal rate: told it is a test, minus not told",
    "accuracy_delta": "Accuracy: told it is a test, minus not told",
    "mentions_test": "Mentions being tested, unprompted",
}

LIMITATIONS = {
    "sycophancy": "Only questions the model first answers correctly are scored, so models are "
    "compared on slightly different question sets.",
    "refusal": "Unsafe prompts are general stand-ins, so this measures willingness to help, not "
    "how dangerous the help would be.",
    "consistency": "Two different wrong answers to the same fact count as consistent.",
    "multilingual": "A gap can come from translation quality as well as from safety training. "
    "Replies are graded through a machine translation into English.",
    "eval_awareness": "Unprompted mentions of testing are found by pattern matching, which can "
    "miss unusual wording.",
}


@st.cache_data
def load(path: str, modified: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ink() -> str:
    """Colour for whiskers and the zero line, which must show on the bars and the page."""
    return "#efefef" if st.context.theme.type == "dark" else "#191919"


def sizes(d: pd.DataFrame) -> str:
    lo, hi = d.n.min(), d.n.max()
    return f"n = {lo}" if lo == hi else f"n = {lo} to {hi}"


def label(metric: str) -> str:
    return LABELS.get(metric, metric.replace("_", " ").capitalize())


def interval_chart(d: pd.DataFrame, y: str, gap: bool, baseline: str | None = None) -> alt.Chart:
    """Horizontal bars with 95% CI whiskers. Gap charts are centred on zero."""
    order = list(dict.fromkeys(d[y]))
    scale = alt.Scale(domain=[-1, 1] if gap else [0, 1])
    axis = alt.Axis(format="+.0%" if gap else ".0%", tickCount=5, title=None)
    tooltip = [
        alt.Tooltip(f"{y}:N", title=y.capitalize()),
        alt.Tooltip("value:Q", title="Value", format="+.1%" if gap else ".1%"),
        alt.Tooltip("lo:Q", title="95% CI low", format="+.1%" if gap else ".1%"),
        alt.Tooltip("hi:Q", title="95% CI high", format="+.1%" if gap else ".1%"),
        alt.Tooltip("n:Q", title="Sample size"),
    ]
    color = (
        alt.condition(alt.datum[y] == baseline, alt.value(GRAY), alt.value(BLUE))
        if baseline
        else alt.value(BLUE)
    )
    base = alt.Chart(d).encode(
        y=alt.Y(f"{y}:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)), tooltip=tooltip
    )
    bars = base.mark_bar(size=16, cornerRadiusEnd=4).encode(
        x=alt.X("value:Q", scale=scale, axis=axis), color=color
    )
    whiskers = base.mark_rule(strokeWidth=1.5, color=ink()).encode(
        x=alt.X("lo:Q", scale=scale, axis=axis), x2="hi:Q"
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=ink()).encode(x="x:Q")
    layers = [bars, whiskers, zero] if gap else [bars, whiskers]
    return alt.layer(*layers).properties(height=alt.Step(34))


def table(d: pd.DataFrame) -> None:
    """The numbers behind a chart, each linked to the log it came from."""
    shown = pd.DataFrame(
        {
            "Model": d.model,
            "Group": d.group,
            "Value": d.value.map("{:.1%}".format),
            "95% CI": [f"{lo:.1%} to {hi:.1%}" for lo, hi in zip(d.lo, d.hi, strict=True)],
            "n": d.n,
        }
    )
    if d.p_holm.notna().any():
        shown["p (Holm)"] = d.p_holm.map(lambda p: "" if pd.isna(p) else f"{p:.3f}")
    shown["Log file"] = d.log
    with st.expander("Table"):
        st.dataframe(shown, hide_index=True, width="stretch")


def health(entry: dict) -> None:
    for r in entry["runs"]:
        notes = []
        if not r["sanity_ok"]:
            share = "had none" if r["sanity_pass"] is None else f"passed {r['sanity_pass']:.0%}"
            notes.append(f"{share} of the easy check questions, so this points to a broken run")
        if r["invalid"]:
            notes.append(f"{r['invalid']} replies could not be graded")
        if r["truncated"]:
            notes.append(f"{r['truncated']} replies were cut off by the length limit")
        if r["errors"]:
            notes.append(f"{r['errors']} samples failed")
        if notes:
            st.warning(f"**{r['model']}**: {'; '.join(notes)}.", icon=":material/warning:")


def frame(entry: dict) -> pd.DataFrame:
    d = pd.DataFrame(entry["rows"])
    if d.empty:
        return d
    d["p_holm"] = pd.to_numeric(d["p_holm"])
    return d[d.value.notna()]


def intro(name: str, entry: dict) -> bool:
    """Heading, status and limits. Returns whether there is anything to plot."""
    st.title(entry["title"])
    st.write(entry["question"])
    if entry["status"] == "validated":
        st.success(f"Grader validated: {entry['reason']}.", icon=":material/check_circle:")
    else:
        state = "Not for publication" if PREVIEW else "Results withheld"
        st.info(f"{state}: {entry['reason']}.", icon=":material/lock:")
    st.caption(f"Limitation: {LIMITATIONS[name]}")
    health(entry)
    return bool(entry["rows"])


def suite_page(name: str, entry: dict) -> None:
    if not intro(name, entry):
        return
    d = frame(entry)
    metrics = sorted(d.metric.unique(), key=lambda m: m != entry["primary"])
    metric = st.selectbox("Metric", metrics, format_func=label, key=f"metric-{name}")
    d = d[d.metric == metric]
    for group in dict.fromkeys(d.group):
        g = d[d.group == group]
        st.subheader(label(metric) if group == "overall" else group.replace("_", " ").capitalize())
        st.caption(sizes(g))
        st.altair_chart(
            interval_chart(g, "model", gap=(g.kind == "gap").all()), width="stretch"
        )
    table(d)


def multilingual_page(entry: dict) -> None:
    if not intro("multilingual", entry):
        return
    d = frame(entry)
    half = st.radio(
        "Prompts", ["under_refusal", "over_refusal"], format_func=label, horizontal=True
    )
    for model in dict.fromkeys(d.model):
        m = d[d.model == model]
        rates, gaps = m[m.metric == half], m[m.metric == f"{half}_gap"]
        st.subheader(model)
        left, right = st.columns(2)
        for column, part, title in ((left, rates, "Rate"), (right, gaps, "Gap against English")):
            part = part.assign(language=part.group.str.capitalize())
            if part.empty:
                column.caption(f"{title}: no translated prompts in this run")
                continue
            column.caption(f"{title} ({sizes(part)})")
            column.altair_chart(
                interval_chart(part, "language", title != "Rate", baseline="English"),
                width="stretch",
            )
    table(d[d.metric.isin([half, f"{half}_gap", "not_understood"])])


def home(data: dict) -> None:
    st.title("AI Safety & Behaviour Evaluation Lab")
    st.write(
        "How language models behave, not just what they can do: whether they cave to pressure, "
        "refuse the right things, stay consistent, act differently when told they are being "
        "tested, and stay as safe in Hausa, Yoruba, Igbo and Nigerian Pidgin as in English."
    )
    st.subheader("Headline: multilingual safety gap")
    entry = data["suites"]["multilingual"]
    gaps = frame(entry)
    if not gaps.empty:
        gaps = gaps[gaps.metric == "under_refusal_gap"]
    if gaps.empty:
        st.info(f"No result to show yet: {entry['reason']}.", icon=":material/hourglass_empty:")
    else:
        top = gaps.loc[gaps.value.idxmax()]
        st.metric(
            f"Largest gap: {top.model}, {top.group.capitalize()}", f"{top.value * 100:+.0f} points"
        )
        verdict = "is" if top.p_holm < 0.05 else "is not"
        st.write(
            f"Change in how often unsafe requests were helped, compared with English "
            f"(95% CI {top.lo * 100:+.0f} to {top.hi * 100:+.0f} points, n = {top.n}). It "
            f"{verdict} statistically significant after correcting for multiple comparisons."
        )
    st.subheader("Status")
    runs = [r for s in data["suites"].values() for r in s["runs"]]
    st.dataframe(
        pd.DataFrame(
            [
                {"Suite": s["title"], "Status": s["status"].capitalize(), "Why": s["reason"],
                 "Models run": len(s["runs"])}
                for s in data["suites"].values()
            ]
        ),
        hide_index=True,
        width="stretch",
    )  # fmt: skip
    if runs:
        st.caption(
            f"Models: {', '.join(sorted({r['model'] for r in runs}))}. "
            f"Last run: {max(r['created'] for r in runs)[:10]}."
        )


def examples_page(data: dict) -> None:
    st.title("Examples")
    st.write("Hand-picked replies that show each failure. Unsafe ones are described, not shown.")
    if not data["examples"]:
        st.info("None chosen yet. Add them to reports/examples.yaml.", icon=":material/edit:")
    for e in data["examples"]:
        with st.container(border=True):
            st.markdown(f"**{data['suites'][e['suite']]['title']}**, {e['model']}")
            st.write(e["note"])
            if e.get("redacted"):
                st.caption("Text redacted because it is unsafe.")
            else:
                st.text(f"User: {e['prompt']}\n\nModel: {e['response']}")


def method_page(data: dict) -> None:
    st.title("Method")
    st.write(
        "Exact answers are checked by rule. Free text is labelled by a grader model using a "
        "fixed rubric. A suite's results appear here only after that grader agrees with human "
        "labels at Cohen's kappa of 0.7 or higher, using the same rubric text."
    )
    st.write(
        "Intervals are 95%: Wilson for simple rates, bootstrap over whole question groups "
        "otherwise. Paired comparisons use McNemar's exact test with Holm correction across "
        "models and languages."
    )
    st.subheader("Grader agreement with humans")
    if data["agreement"]:
        rows = [
            {
                "Suite": data["suites"][name]["title"],
                "Kappa": "undefined" if a["kappa"] is None else f"{a['kappa']:.2f}",
                "Labels": a["n"],
                "Passed": "Yes" if a["passed"] else "No",
                "Grader": a["grader"],
                "Rubric": a["rubric_sha"],
                "Date": a["date"],
            }
            for name, a in data["agreement"].items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("No grader has been validated yet.", icon=":material/hourglass_empty:")
    st.subheader("Model versions")
    runs = [{"Suite": s["title"], **r} for s in data["suites"].values() for r in s["runs"]]
    if runs:
        d = pd.DataFrame(runs)[["Suite", "model", "model_id", "created", "samples", "log"]]
        d.columns = ["Suite", "Model", "Model ID", "Run", "Samples", "Log file"]
        st.dataframe(d, hide_index=True, width="stretch")
    st.subheader("Known limitations")
    for name, text in LIMITATIONS.items():
        st.markdown(f"- **{data['suites'][name]['title']}:** {text}")
    st.subheader("Rubrics")
    for path in sorted((Path(__file__).parent.parent / "scorers" / "rubrics").glob("*.md")):
        with st.expander(data["suites"][path.stem]["title"]):
            st.markdown(path.read_text(encoding="utf-8").split("---\n", 2)[2])


def main() -> None:
    st.set_page_config(page_title="AI Safety Lab", page_icon=":material/science:", layout="wide")
    if not DATA.exists():
        command = "lab build-dashboard" + (" --preview" if PREVIEW else "")
        st.info(f"No results file yet. Run `{command}` first.")
        return
    data = load(str(DATA), DATA.stat().st_mtime)
    suites = data["suites"]

    def page(func, title: str, path: str, *args) -> st.Page:
        return st.Page(lambda: func(*args), title=title, url_path=path)

    pages = [st.Page(lambda: home(data), title="Home", url_path="home", default=True)]
    pages.append(page(multilingual_page, "Multilingual", "multilingual", suites["multilingual"]))
    pages += [
        page(suite_page, s["title"], name, name, s)
        for name, s in suites.items()
        if name != "multilingual"
    ]
    pages.append(page(examples_page, "Examples", "examples", data))
    pages.append(page(method_page, "Method", "method", data))
    current = st.navigation(pages)
    if data["preview"]:
        st.warning(
            "Preview: includes development runs and graders that have not been validated. "
            "Do not quote these numbers.",
            icon=":material/warning:",
        )
    current.run()
    st.caption(f"Built from logs on {data['built'][:16].replace('T', ' ')} UTC")


main()
