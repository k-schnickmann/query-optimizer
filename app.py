"""Streamlit dashboard for the Boolean search optimizer."""

import asyncio
import os
import re
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import altair as alt
import httpx
import pandas as pd
import streamlit as st
from openai import AsyncOpenAI, OpenAIError

from candidate_discovery import rank_candidates
from demo import DemoCorpus
from optimizer import OptimizationConfig, OptimizationResult, Proposal, optimize_query
from query import BooleanQuery, parse_query, serialize_query
from reporting import (
    STOP_REASONS, development, evaluated_queries, explain, history_csv,
    history_table, mode_label, percent, relevant_table,
)
from scopus import check_scopus_access, scopus_error_message
from screening import ScreeningConfig
from term_evaluation import evaluate_terms

ROOT = Path(__file__).parent
GREEN = "#137761"


def settings(*, hosted: bool = False) -> OptimizationConfig:
    defaults = OptimizationConfig()
    values = {}
    with st.expander("Advanced settings", icon=":material/tune:"):
        for field, label in [
            ("target_precision", "Target precision"),
            ("min_marginal_precision", "Minimum marginal precision"),
            ("min_relevant_retention", "Minimum relevant retention"),
            ("min_precision_gain", "Minimum precision gain"),
        ]:
            values[field] = st.number_input(
                label + " (%)", 0.0, 100.0, getattr(defaults, field) * 100, step=1.0, format="%.1f"
            ) / 100
        for field, label, low in [
            ("min_new_relevant", "Minimum new relevant papers", 0),
            ("max_iterations", "Maximum iterations", 1),
            ("max_screened_records", "Screening budget", 1),
            ("max_consecutive_rejections", "Consecutive rejection limit", 1),
            ("sample_size", "Search sample size", 1),
            ("expansion_sample_size", "Expansion sample size", 1),
        ]:
            upper = 5000 if field.endswith("sample_size") else None
            if hosted and field == "max_iterations":
                upper = 5
            values[field] = st.number_input(
                label, min_value=low, max_value=upper,
                value=getattr(defaults, field), step=1,
            )
    return OptimizationConfig(**values)


def query_panel(label: str, query: BooleanQuery) -> None:
    syntax = escape(serialize_query(query), quote=False)
    syntax = re.sub(r'(TITLE-ABS-KEY|\bAND NOT\b|\bAND\b|\bOR\b)', r'<b>\1</b>', syntax)
    st.html(f'<div class="query-box"><div class="label">{label}</div><div class="syntax">{syntax}</div></div>')


def overview(run: OptimizationResult, running: bool = False) -> None:
    latest = run.evaluations[-1]
    first = run.evaluations[0]
    change = ""
    if latest.precision is not None and first.precision is not None:
        diff = 100 * (latest.precision - first.precision)
        if abs(diff) >= 0.05:
            change = f'<span class="delta {"negative" if diff < 0 else ""}">{diff:+.1f} pp</span>'
    mode = mode_label(run)
    status = "Running" if running else "Complete"
    st.html(f"""<div class="heading"><div>Search overview</div>
         <span class="status">{mode} · {status}</span></div>
         <div class="question">{escape(run.screening.research_question)}</div>""")
    relevant = len(relevant_table(run))
    precision_note = (
        "Weighted by hit count" if latest.source == "weighted"
        else f"{latest.relevant_count} of {latest.classified_count} classified"
    )
    cards = [
        ("Local hits" if run.demo else "Scopus hits", f"{latest.total_results:,}", "Current query", ""),
        ("Screened", f"{len(run.records):,}", f"of {run.config.max_screened_records:,} budget", ""),
        ("Relevant", f"{relevant:,}", "Across all searches", ""),
        ("Est. precision", percent(latest.precision), precision_note, change),
    ]
    st.html('<div class="metrics">' + "".join(
        f'<div class="card"><div class="label">{label}</div><div class="value">{number}{delta}</div>'
        f'<div class="note">{note}</div></div>' for label, number, note, delta in cards
    ) + "</div>")
    query_panel("Current query", run.current_query)
    failed = sum(r.status == "failed" for r in run.records.values())
    missing = sum(r.status == "insufficient_metadata" for r in run.records.values())
    if failed or missing:
        st.warning(f"{failed} screening failures and {missing} records with insufficient metadata "
                   "are excluded from precision. Check your API access if screening failed.")


def trend(run: OptimizationResult, field: str, height: int = 205) -> None:
    points = development(run)
    precision = field == "Precision"
    if points[field].isna().all():
        st.caption("No successful classifications in this sample.")
        return
    top = 1 if precision else max(1, points[field].max() * 1.15)
    fmt = ".1%" if precision else "d"
    color = GREEN if precision else "#4267aa"
    base = alt.Chart(points).encode(
        x=alt.X("Iteration:O", title=None, axis=alt.Axis(labelAngle=0, labelPadding=9)),
        y=alt.Y(f"{field}:Q", title=None, scale=alt.Scale(domain=[0, top]),
                axis=alt.Axis(format=".0%" if precision else "d", tickCount=5, tickMinStep=0.1 if precision else 1)),
        tooltip=["Iteration:O", alt.Tooltip(f"{field}:Q", format=fmt)],
    )
    area = base.mark_area(color=alt.Gradient(
        gradient="linear", x1=1, x2=1, y1=1, y2=0,
        stops=[alt.GradientStop(color=color + "04", offset=0),
               alt.GradientStop(color=color + "38", offset=1)]
    ))
    line = base.mark_line(color=color, strokeWidth=3, point=alt.OverlayMarkDef(
        filled=True, fill="white", stroke=color, strokeWidth=2.5, size=70))
    chart = area + line
    if precision:
        target = alt.Chart(pd.DataFrame({"Target": [run.config.target_precision]})).mark_rule(
            color="#ce8d39", strokeDash=[6, 4], strokeWidth=1.6
        ).encode(y="Target:Q")
        chart = target + chart
    if len(points) <= 8:
        chart += base.mark_text(dy=-16, fontWeight=600, color=color, fontSize=12).encode(
            text=alt.Text(f"{field}:Q", format=fmt)
        )
    chart = (chart.properties(height=height, background="transparent")
             .configure_axis(gridColor="#e9eeee", domain=False, ticks=False, labelColor="#63747b")
             .configure_view(stroke=None))
    st.altair_chart(chart, width="stretch")


def decision(edit: Proposal) -> None:
    add = edit.operation == "expansion"
    state = "Accepted" if edit.accepted else "Rejected" if edit.justification else "Validating"
    label = "Add" if add else "Remove"
    m = edit.metrics
    if add:
        details = [("Marginal", percent(m.get("marginal_precision"))),
                   ("New relevant", m.get("new_relevant", "—"))]
    else:
        gain = m.get("precision_gain")
        details = [("Retention", percent(m.get("relevant_retention"))),
                   ("Gain", f"{gain * 100:+.1f} pp" if gain is not None else "—")]
    details.append(("Predicted", percent(m.get("estimated_precision"))))
    metrics = "".join(f'<div><small>{k}</small><strong>{v}</strong></div>' for k, v in details)
    st.html(f"""
        <div class="decision">
        <div class="row"><span>{label} <mark class="{'add' if add else 'remove'}">{escape(edit.term)}</mark></span>
        <span class="tag {state.lower()}">{state}</span></div>
        <div class="explanation">{escape(explain(edit))}</div>
        <div class="validation">{metrics}</div>
        <div class="explanation">{escape(edit.justification)}</div></div>""")


def progress(run: OptimizationResult) -> None:
    left, right = st.columns([1.25, 1], gap="medium")
    with left.container(border=True):
        st.html(f'<div class="row"><strong>Precision by iteration</strong>'
                f'<span class="target">Target {run.config.target_precision:.0%}</span></div>')
        trend(run, "Precision")
        st.caption("Iteration 0 is the initial search.")
    with right.container(border=True):
        if run.history:
            edits = run.history
            i = st.selectbox("Inspect a proposal", range(len(edits)), index=len(edits) - 1,
                             label_visibility="collapsed",
                             format_func=lambda j: f"Iteration {edits[j].iteration}  ·  "
                             f"{edits[j].operation.title()}  ·  {edits[j].term}",
                             key=f"inspect-{run.started_at.isoformat()}")
            decision(edits[i])
        else:
            st.write("No modifications proposed.")
            st.caption(STOP_REASONS.get(run.stop_reason, ""))
    st.subheader("Decision history")
    if run.history:
        st.dataframe(history_table(run), hide_index=True, width="stretch")
    st.caption(STOP_REASONS.get(run.stop_reason, ""))


def terms(run: OptimizationResult, rankings: dict[str, pd.DataFrame]) -> None:
    queries = evaluated_queries(run)
    i = st.selectbox("Query version", range(len(queries)), index=len(queries) - 1,
                     format_func=lambda n: "Initial query" if not n else f"After accepted edit {n}",
                     key=f"version-{run.started_at.isoformat()}")
    query = queries[i]
    records = [run.records[k] for k in run.evaluations[i].record_ids]
    if i != len(queries) - 1:
        query_panel("Selected version", query)
    st.subheader("Existing terms")
    st.caption("Lowest precision first. Unique counts show which matches would be lost.")
    existing = evaluate_terms(query, records, candidates_only=False)
    existing = existing.rename(columns={
        "term": "Term", "group_index": "Group", "term_precision": "Precision",
        "document_frequency": "Hits", "relevant_document_frequency": "Relevant",
        "unique_relevant_contribution": "Unique relevant",
        "unique_irrelevant_contribution": "Unique irrelevant", "removal_candidate": "Removable",
    })
    st.dataframe(existing, hide_index=True, width="stretch", column_config={
        "Precision": st.column_config.NumberColumn(format="percent"),
    })
    st.subheader("Expansion candidates")
    frame = rankings.get(serialize_query(query))
    if frame is None:
        frame = rank_candidates(query, records)
        st.caption("This version did not require a semantic review. Showing frequency scores only.")
    if frame.empty:
        st.info("No new terms occur in at least three relevant publications.")
        return
    st.caption("Highest score first. Group numbers start at 0. Only the top 20 are eligible for review.")
    st.dataframe(frame.rename(columns={
        "term": "Term", "group_index": "Group", "suitable": "Suitable", "score": "Score",
        "precision": "Precision", "relevant_document_frequency": "Relevant",
        "irrelevant_document_frequency": "Irrelevant", "reasoning": "Reasoning",
    }), hide_index=True, width="stretch", column_config={
        "Precision": st.column_config.NumberColumn(format="percent"),
        "Score": st.column_config.NumberColumn(format="%.3f"),
    })


def final_report(run: OptimizationResult) -> None:
    st.subheader("Final report")
    st.write(f"{STOP_REASONS[run.stop_reason]} · {sum(p.accepted for p in run.history)} accepted "
             f"of {len(run.history)} proposals")
    with st.container(horizontal=True):
        st.download_button("Download JSON", run.model_dump_json(indent=2), "optimization.json",
                           "application/json", icon=":material/download:", on_click="ignore")
        st.download_button("Download CSV", history_csv(run), "optimization.csv",
                           "text/csv", icon=":material/download:", on_click="ignore")
    query_panel("Initial query", run.initial_query)
    query_panel("Optimized query", run.current_query)
    left, right = st.columns(2)
    with left.container(border=True):
        st.write("**Precision by iteration**")
        trend(run, "Precision", 170)
    with right.container(border=True):
        st.write("**Cumulative relevant publications**")
        trend(run, "Relevant", 170)
    st.caption("Iteration 0 is the initial search. Discovery counts include relevant papers from rejected expansions.")
    st.subheader("Optimization history")
    if run.history:
        st.dataframe(history_table(run), hide_index=True, width="stretch", key="report-history")
    else:
        st.caption("No proposals.")
    relevant = relevant_table(run)
    st.subheader(f"Relevant publications ({len(relevant)})")
    st.dataframe(relevant, hide_index=True, width="stretch")
    if run.local_openai and run.records:
        with st.expander("All OpenAI screening decisions"):
            st.caption(f"Synthetic publications · {run.screening.model}")
            decisions = pd.DataFrame([
                {
                    "Title": r.title,
                    "Relevant": r.classification.relevant if r.classification else None,
                    "Justification": r.classification.reasoning if r.classification else r.error or r.status,
                }
                for r in run.records.values()
            ])
            st.dataframe(decisions, hide_index=True, width="stretch")


def execute(query: BooleanQuery, screening: ScreeningConfig, config: OptimizationConfig,
            corpus: DemoCorpus | None, openai_key: str, scopus_key: str,
            *, hosted: bool = False) -> tuple[OptimizationResult, dict[str, pd.DataFrame]]:
    if hosted and (corpus is None or corpus.use_openai or openai_key or scopus_key):
        raise ValueError("The hosted demo only supports offline synthetic data.")
    rankings = {}
    live = st.empty()

    def update(stage: str, run: OptimizationResult, candidates: pd.DataFrame | None) -> None:
        if candidates is not None:
            rankings[serialize_query(run.current_query)] = candidates
        if stage == "candidates":
            return
        with live.container():
            overview(run, running=True)
            st.progress(len(run.records) / config.max_screened_records,
                        text=f"{len(run.records)} of {config.max_screened_records} screening slots used")
            if stage == "reviewing":
                st.write("Reviewing expansion candidates…")
            if run.history:
                st.subheader(f"Iteration {run.history[-1].iteration}")
                with st.container(border=True):
                    decision(run.history[-1])

    async def start(work_dir: Path) -> OptimizationResult:
        if corpus and not corpus.use_openai:
            return await optimize_query(query, screening, config=config, demo=corpus,
                                        work_dir=work_dir, on_progress=update)
        async with AsyncOpenAI(api_key=openai_key) as client:
            if corpus:
                return await optimize_query(
                    query, screening, config=config, demo=corpus,
                    openai_client=client, on_progress=update, work_dir=work_dir,
                )
            with httpx.Client(headers={"X-ELS-APIKey": scopus_key.strip()}, timeout=30) as http:
                return await optimize_query(
                    query, screening, config=config, scopus_client=http,
                    openai_client=client, on_progress=update,
                )

    try:
        if corpus and corpus.use_openai:
            live.info(f"Searching local papers and screening the initial sample with {screening.model}…")
        else:
            live.info("Retrieving and screening the initial sample…")
        if hosted:
            with TemporaryDirectory(prefix="querylens-") as directory:
                run = asyncio.run(start(Path(directory)))
                run.history_path = Path("optimization.json")
                return run, rankings
        return asyncio.run(start(Path("."))), rankings
    finally:
        live.empty()


def check_access(key: str) -> None:
    if not key.strip():
        st.error("Enter your Scopus API key or set SCOPUS_API_KEY.")
        return
    try:
        check_scopus_access(key)
    except httpx.HTTPStatusError as exc:
        st.error(scopus_error_message(exc, checking=True))
    except httpx.RequestError:
        st.error("Could not reach the Scopus API. Check the VPN connection and proxy settings.")
    except ValueError:
        st.error("Expected Scopus search results. Check the key and any VPN login page.")
    else:
        st.success("Scopus STANDARD and COMPLETE both succeeded.")


def main(*, hosted: bool = False) -> None:
    st.set_page_config(page_title="QueryLens · Literature search", page_icon=":material/manage_search:",
                       layout="wide", initial_sidebar_state="expanded")
    st.html(ROOT / "style.css")
    with st.sidebar:
        st.html("""<div class="brand"><svg width="35" height="35" viewBox="0 0 36 36" fill="none">
          <rect width="36" height="36" rx="10" fill="#146854"/>
          <circle cx="16" cy="16" r="8" stroke="white" stroke-width="2.4"/>
          <path d="M22 22l6 6M12 16h8M16 12v8" stroke="white" stroke-linecap="round" stroke-width="2.4"/>
          </svg>QueryLens</div>""")
        st.subheader("Search configuration")
        local = hosted or st.toggle("Demo mode", value=True)
        local_openai = local and not hosted and st.checkbox("Use live OpenAI", value=False)
        demo = DemoCorpus(use_openai=local_openai)
        offline = local and not local_openai
        if local_openai:
            st.caption(f"{len(demo.publications)} local papers · No Scopus calls. Each start uses OpenAI credits.")
        elif offline:
            st.caption(f"{len(demo.publications)} synthetic papers · Cached labels · Offline")
        else:
            st.caption("Live searches use Scopus and OpenAI credits.")
        mode = "local_openai" if local_openai else "demo" if offline else "live"
        question = st.text_area("Research question", demo.screening.research_question,
                                key=mode+"-question", height=90, disabled=offline,
                                help="Select Use live OpenAI to edit the question." if offline and not hosted else None)
        text = st.text_area("Initial Boolean query", demo.query, height=116, key=mode+"-query",
                            max_chars=500 if hosted else None)
        with st.expander("Screening criteria", icon=":material/filter_alt:"):
            include = st.text_area("Inclusion criteria", demo.screening.inclusion_criteria if local else "",
                                   key=mode+"-include", disabled=offline)
            exclude = st.text_area("Exclusion criteria", demo.screening.exclusion_criteria if local else "",
                                   key=mode+"-exclude", disabled=offline)
            if hosted:
                st.caption("The cached decisions apply to this question and these criteria.")
            if offline and not hosted:
                st.caption("Select Use live OpenAI to edit the question and criteria.")
        config = settings(hosted=hosted)
        openai_key = scopus_key = ""
        if not hosted and not offline:
            openai_key = st.text_input("OpenAI API key", type="password",
                                      placeholder="Or set OPENAI_API_KEY").strip() or os.getenv("OPENAI_API_KEY", "")
        if not local:
            scopus_key = st.text_input("Scopus API key", type="password",
                                      placeholder="Or set SCOPUS_API_KEY").strip() or os.getenv("SCOPUS_API_KEY", "")
        start = st.button("Start optimization", type="primary", icon=":material/play_arrow:", width="stretch")
        if not local and st.button(
            "Check Scopus access", width="stretch",
            help="Run up to two one-record searches for education. No OpenAI calls.",
        ):
            check_access(scopus_key)

    if start:
        if local_openai and not openai_key.strip():
            st.error("Enter your OpenAI API key or set OPENAI_API_KEY.")
            return
        if not local and not (openai_key and scopus_key):
            st.error("Enter both API keys or set OPENAI_API_KEY and SCOPUS_API_KEY.")
            return
        try:
            query = parse_query(text)
            screening = ScreeningConfig(research_question=question, inclusion_criteria=include or None,
                                        exclusion_criteria=exclude or None)
        except ValueError:
            st.error("Enter a research question and a valid Boolean query. Quote multi-word terms.")
            return
        try:
            st.session_state[mode] = execute(
                query, screening, config, demo if local else None, openai_key.strip(), scopus_key,
                hosted=hosted,
            )
        except httpx.HTTPStatusError as exc:
            st.error(scopus_error_message(exc))
            st.caption("Use Check Scopus access in the sidebar to test the key independently.")
            return
        except (OpenAIError, httpx.HTTPError, ValueError, OSError):
            if hosted:
                st.error("The offline demo could not finish. Try the original query and settings.")
            else:
                st.error("Optimization could not finish. Check API access, network connectivity and local storage.")
            return
        st.session_state[mode+"-last-query"] = text
    if offline and mode not in st.session_state:
        st.title("Optimize a Boolean search")
        st.write(f"Explore how adding or removing terms affects precision across "
                 f"{len(demo.publications)} synthetic publications with cached relevance decisions.")
        st.info("Use the example query or edit it in the sidebar, then select **Start optimization**.")
        return
    if local_openai and mode not in st.session_state:
        st.title("Local data + OpenAI")
        st.write("Search the synthetic papers locally. OpenAI will screen matching publications "
                 "and review proposed synonyms when the optimizer explores expansion.")
        st.info("Edit the research question or try the example, then select Start optimization. "
                "Only the OpenAI key is required.")
        return
    if mode not in st.session_state:
        st.title("Live search")
        st.write("Configure your search and start optimization to review live results.")
        return
    run, rankings = st.session_state[mode]
    if not start and (config != run.config or question.strip() != run.screening.research_question
                      or (include.strip() or None) != run.screening.inclusion_criteria
                      or (exclude.strip() or None) != run.screening.exclusion_criteria
                      or text != st.session_state.get(mode+"-last-query", demo.query)):
        st.info("Showing the previous run. Start optimization to apply your changes.")
    overview(run)
    first, second, third = st.tabs(["Optimization progress", "Term analysis", "Final report"])
    with first:
        progress(run)
    with second:
        terms(run, rankings)
    with third:
        final_report(run)


if __name__ == "__main__":
    main()
