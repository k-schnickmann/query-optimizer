"""Read-only projections of the WP5 history. No network calls or new classifications."""

import pandas as pd

from optimizer import OptimizationResult, Proposal
from query import BooleanQuery, serialize_query

STOP_REASONS = {
    "no_candidates": "No eligible terms remain",
    "max_iterations": "Iteration limit reached",
    "max_screened_records": "Screening budget reached",
    "max_consecutive_rejections": "Consecutive rejection limit reached",
    "no_classified_records": "No publications could be classified",
}


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def mode_label(run: OptimizationResult) -> str:
    if run.local_openai:
        return "Local data + OpenAI"
    return "Demo" if run.demo else "Live"


def development(run: OptimizationResult) -> pd.DataFrame:
    """One point per completed iteration, including discoveries from rejected proposals."""
    columns = ["Iteration", "Precision", "Relevant"]
    if not run.evaluations:
        return pd.DataFrame(columns=columns)
    current, *updates = run.evaluations
    cumulative = current.new_relevant
    points = {0: (current.precision, cumulative)}
    for edit in run.history:
        if edit.difference:
            cumulative += edit.difference.new_relevant
        if edit.accepted and updates:
            current = updates.pop(0)
            cumulative += current.new_relevant
        points[edit.iteration] = current.precision, cumulative
    return pd.DataFrame([(i, *values) for i, values in points.items()], columns=columns)


def history_table(run: OptimizationResult) -> pd.DataFrame:
    columns = ["Iteration", "Action", "Term", "Decision", "Before", "Predicted", "Reason"]
    return pd.DataFrame([
        (p.iteration, "Add" if p.operation == "expansion" else "Remove", p.term,
         "Accepted" if p.accepted else "Rejected", percent(p.current_precision),
         percent(p.metrics["estimated_precision"]), p.justification)
        for p in run.history
    ], columns=columns)


def history_csv(run: OptimizationResult) -> bytes:
    """One row per proposal with its query pair, validation metrics and final outcome."""
    table = history_table(run)
    table["Group index"] = [p.group_index for p in run.history]
    table["Current query"] = [serialize_query(p.before) for p in run.history]
    table["Proposed query"] = [serialize_query(p.proposed) for p in run.history]
    table["Current hits"] = [p.current_hits for p in run.history]
    table["Additional hits"] = [p.difference.total_results if p.difference else None for p in run.history]
    table["Candidate reasoning"] = [p.candidate_reasoning for p in run.history]
    metrics = pd.DataFrame([p.metrics for p in run.history])
    table = pd.concat([table, metrics], axis=1)
    if table.empty:
        table = table.reindex([0])
    table["Mode"] = mode_label(run)
    table["Initial query"] = serialize_query(run.initial_query)
    table["Optimized query"] = serialize_query(run.current_query)
    table["Termination"] = run.stop_reason
    table["Screened"] = len(run.records)
    table["Cumulative relevant"] = len(relevant_table(run))
    table["Final precision"] = run.evaluations[-1].precision if run.evaluations else None
    return table.to_csv(index=False).encode("utf-8-sig")


def relevant_table(run: OptimizationResult) -> pd.DataFrame:
    return pd.DataFrame([
        (r.eid, r.title, r.year, r.classification.reasoning)
        for r in run.records.values() if r.classification and r.classification.relevant
    ], columns=["EID", "Title", "Year", "Screening justification"])


def evaluated_queries(run: OptimizationResult) -> list[BooleanQuery]:
    return [run.initial_query, *[p.proposed for p in run.history if p.accepted]]


def explain(edit: Proposal) -> str:
    if edit.candidate_reasoning:
        return edit.candidate_reasoning
    lost = edit.metrics["unique_irrelevant_contribution"]
    relevant_lost = edit.metrics["unique_relevant_contribution"]
    return (f"Removing this term would exclude {lost} irrelevant and {relevant_lost} relevant "
            "publications from the current sample.")
