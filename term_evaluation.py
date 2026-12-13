"""Local Boolean matching and deterministic evaluation of WP1 terms on WP2 labels."""

import re
from collections.abc import Sequence

import pandas as pd

from query import BooleanQuery, remove_term
from scopus import Publication
from screening import ScreenedPublication


def term_pattern(term: str) -> re.Pattern[str]:
    """Match whole words, allowing * and ? within a word and flexible phrase spacing."""
    words = [re.escape(word).replace(r"\*", r"\w*").replace(r"\?", r"\w") for word in term.split()]
    return re.compile(r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)", re.IGNORECASE)


def _term_index(query: BooleanQuery, records: Sequence[Publication]) -> dict[str, set[int]]:
    """Index row positions once so each removal reuses the same text matches."""
    terms = {term for group in query.groups for term in group}
    terms.update(query.exclusions)
    patterns = {term: term_pattern(term) for term in terms}
    hits: dict[str, set[int]] = {term: set() for term in terms}
    for i, record in enumerate(records):
        fields = (record.title, record.abstract, *record.keywords)
        for term, pattern in patterns.items():
            if any(field and pattern.search(field) for field in fields):
                hits[term].add(i)
    return hits


def _matching_rows(query: BooleanQuery, hits: dict[str, set[int]]) -> set[int]:
    """Union alternatives, intersect required concepts, then apply exclusions."""
    groups = [set().union(*(hits[term] for term in group)) for group in query.groups]
    matched = set.intersection(*groups)
    for term in query.exclusions:
        matched.difference_update(hits[term])
    return matched


def matches_query(query: BooleanQuery, record: Publication) -> bool:
    """Check a single publication using the same local semantics as the ranking."""
    return bool(_matching_rows(query, _term_index(query, [record])))


_COLUMNS = [
    "group_index",
    "term",
    "removal_candidate",
    "document_frequency",
    "relevant_document_frequency",
    "term_precision",
    "unique_relevant_contribution",
    "unique_irrelevant_contribution",
]


def evaluate_terms(
    query: BooleanQuery,
    records: Sequence[ScreenedPublication],
    *,
    candidates_only: bool = True,
) -> pd.DataFrame:
    """Rank removable terms or, optionally, report all positive terms.

    Frequency uses every classified row. Contribution counts only rows lost
    from the baseline local match when one term in one group is disabled.
    """
    labelled = [r for r in records if r.status == "classified" and r.classification is not None]
    relevant = {i for i, r in enumerate(labelled) if r.classification and r.classification.relevant}
    hits = _term_index(query, labelled)
    baseline = _matching_rows(query, hits)
    rows = []
    for group_index, group in enumerate(query.groups):
        candidate = len(group) >= 2
        if candidates_only and not candidate:
            continue
        for term in group:
            frequency = len(hits[term])
            relevant_frequency = len(hits[term] & relevant)
            if candidate:
                reduced = remove_term(query, group_index, term)
                lost = baseline - _matching_rows(reduced, hits)
            else:
                # Disabling the sole alternative leaves a required concept unsatisfied.
                lost = baseline

            rows.append({
                "group_index": group_index,
                "term": term,
                "removal_candidate": candidate,
                "document_frequency": frequency,
                "relevant_document_frequency": relevant_frequency,
                "term_precision": relevant_frequency / frequency if frequency else float("nan"),
                "unique_relevant_contribution": len(lost & relevant),
                "unique_irrelevant_contribution": len(lost - relevant),
            })

    return pd.DataFrame(rows, columns=_COLUMNS).sort_values(
        ["term_precision", "unique_relevant_contribution"],
        ascending=True,
        na_position="last",
        ignore_index=True,
    )
