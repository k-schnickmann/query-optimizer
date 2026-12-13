"""Synthetic search corpus with optional pre-screened decisions for offline use."""

import json
from datetime import datetime, timezone
from pathlib import Path

from candidate_discovery import CandidateReview
from query import BooleanQuery, serialize_query
from scopus import Publication, SearchResult
from screening import Classification, ScreenedPublication, ScreeningConfig
from term_evaluation import matches_query


class DemoCorpus:
    def __init__(self, *, use_openai: bool = False) -> None:
        self.use_openai = use_openai
        data = json.loads(Path(__file__).with_name("data").joinpath("demo.json").read_text("utf-8"))
        self.query: str = data["query"]
        self.screening = ScreeningConfig(
            research_question=data["question"], inclusion_criteria=data["inclusion"],
            exclusion_criteria=data["exclusion"],
        )
        self.alternatives = {} if use_openai else data["alternatives"]
        self.publications: list[Publication] = []
        self.records: dict[str, ScreenedPublication] = {}
        for i, (title, abstract, keywords, relevant, reason) in enumerate(data["publications"], 1):
            eid = f"demo-{i:02}"
            publication = Publication(
                eid=eid, title=title, abstract=abstract, keywords=keywords, year=None
            )
            self.publications.append(publication)
            if not use_openai:
                self.records[eid] = ScreenedPublication(
                    **publication.model_dump(), status="classified",
                    classification=Classification(relevant=relevant, reasoning=reason),
                )

    def search(
        self, query: BooleanQuery, size: int, exclude: BooleanQuery | None = None
    ) -> SearchResult:
        records = [
            r for r in self.publications
            if matches_query(query, r) and (exclude is None or not matches_query(exclude, r))
        ]
        syntax = serialize_query(query)
        if exclude is not None:
            syntax = f"({syntax}) AND NOT ({serialize_query(exclude)})"
        return SearchResult(
            query=syntax, total_results=len(records), sample_size=size,
            records=records[:size], retrieved_at=datetime.now(timezone.utc),
        )

    def review(self, query: BooleanQuery, term: str) -> CandidateReview:
        if term in self.alternatives:
            *anchors, explanation = self.alternatives[term]
            for i, group in enumerate(query.groups):
                if any(word.casefold() in anchors for word in group):
                    return CandidateReview(term=term, suitable=True, group_index=i, reasoning=explanation)
        return CandidateReview(
            term=term, suitable=False, group_index=None,
            reasoning="No equivalent concept in the demo terminology.",
        )
