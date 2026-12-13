"""One-edit-at-a-time Boolean optimization using WP1 through WP4."""

import asyncio
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isclose
from pathlib import Path
from typing import Annotated, Literal

import httpx
import pandas as pd
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field

from candidate_discovery import discover_candidates
from demo import DemoCorpus
from query import BooleanQuery, add_term, parse_query, remove_term, serialize_query
from scopus import MAX_SAMPLE, Publication, search_scopus
from screening import ScreenedPublication, ScreeningConfig, save_json, screen_publications
from term_evaluation import evaluate_terms, matches_query

Fraction = Annotated[float, Field(ge=0, le=1)]
SampleSize = Annotated[int, Field(ge=1, le=MAX_SAMPLE)]
Operation = Literal["reduction", "expansion"]


class OptimizationConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    target_precision: Fraction = 0.50
    min_marginal_precision: Fraction = 0.20
    min_new_relevant: int = Field(default=3, ge=0)
    min_relevant_retention: Fraction = 0.95
    min_precision_gain: Fraction = 0.05
    max_iterations: int = Field(default=5, ge=0)
    max_screened_records: int = Field(default=500, ge=0)
    max_consecutive_rejections: int = Field(default=3, ge=1)
    expansion_sample_size: SampleSize = 50
    sample_size: SampleSize = 100


class Sample(BaseModel):
    query: str
    total_results: int
    record_ids: list[str]
    new_ids: list[str]
    classified_count: int
    relevant_count: int
    new_relevant: int
    precision: float | None
    source: Literal["scopus", "local", "weighted"] = "scopus"


class Proposal(BaseModel):
    iteration: int
    operation: Operation
    term: str
    group_index: int
    before: BooleanQuery
    proposed: BooleanQuery
    current_precision: float
    current_hits: int
    metrics: dict[str, int | float | None]
    candidate_reasoning: str | None = None
    difference: Sample | None = None
    accepted: bool = False
    justification: str = ""


class OptimizationResult(BaseModel):
    started_at: datetime
    history_path: Path
    config: OptimizationConfig
    screening: ScreeningConfig
    initial_query: BooleanQuery
    current_query: BooleanQuery
    demo: bool = False
    local_openai: bool = False
    evaluations: list[Sample] = Field(default_factory=list)
    history: list[Proposal] = Field(default_factory=list)
    records: dict[str, ScreenedPublication] = Field(default_factory=dict)
    stop_reason: str | None = None

    @property
    def remaining(self) -> int:
        return self.config.max_screened_records - len(self.records)

    def save(self) -> None:
        save_json(self.history_path, self)


def _identity(record: Publication) -> str:
    if record.eid:
        return record.eid
    text = json.dumps([record.title, record.abstract])
    return "text:" + hashlib.sha256(text.encode()).hexdigest()


def _relevant(record: ScreenedPublication) -> bool:
    return record.classification is not None and record.classification.relevant


def _at_least(value: float, minimum: float) -> bool:
    # A gain of 0.30 - 0.25 must pass a five-percentage-point threshold.
    return value >= minimum or isclose(value, minimum, abs_tol=1e-12, rel_tol=0)


def weighted_precision(
    current: float, current_hits: int, marginal: float, additional_hits: int
) -> float:
    """Combine estimates for disjoint result sets, weighting by hits, not sample sizes."""
    if current_hits < 0 or additional_hits < 0 or current_hits + additional_hits == 0:
        raise ValueError("Hit counts must be nonnegative with a nonzero total")
    return (current * current_hits + marginal * additional_hits) / (current_hits + additional_hits)


def _decide(proposal: Proposal, failures: list[str], success: str) -> None:
    proposal.accepted = not failures
    proposal.justification = ". ".join(failures) + "." if failures else success


def assess_reduction(
    proposal: Proposal, current: Sample, known: list[ScreenedPublication], config: OptimizationConfig
) -> None:
    """Use WP3's verified local losses for precision and all known positives for retention."""
    positives = [r for r in known if _relevant(r)]
    retained = sum(matches_query(proposal.proposed, r) for r in positives)
    retention = retained / len(positives) if positives else None

    # Keep records with a Scopus/local mismatch in the baseline. A removal
    # only gets credit for losses attributable to this specific edit.
    lost_relevant = proposal.metrics["unique_relevant_contribution"]
    lost_irrelevant = proposal.metrics["unique_irrelevant_contribution"]
    assert isinstance(lost_relevant, int) and isinstance(lost_irrelevant, int)
    remaining = current.classified_count - lost_relevant - lost_irrelevant
    precision = (current.relevant_count - lost_relevant) / remaining if remaining else None
    gain = precision - proposal.current_precision if precision is not None else None
    proposal.metrics.update(
        known_relevant=len(positives), retained_relevant=retained, relevant_retention=retention,
        estimated_precision=precision, precision_gain=gain,
    )
    failures = []
    if retention is None or not _at_least(retention, config.min_relevant_retention):
        failures.append("Known relevant retention is undefined or below the minimum")
    if gain is None or not _at_least(gain, config.min_precision_gain):
        failures.append("Precision gain is undefined or below the minimum")
    _decide(proposal, failures, "Known relevant retention and precision gain meet both thresholds.")


def assess_expansion(proposal: Proposal, difference: Sample, config: OptimizationConfig) -> None:
    """Validate a proposed OR addition against evidence from the difference query."""
    proposal.difference = difference
    marginal = difference.precision
    estimate = None
    if marginal is not None and difference.total_results:
        estimate = weighted_precision(
            proposal.current_precision, proposal.current_hits, marginal, difference.total_results
        )
    proposal.metrics.update(
        marginal_precision=marginal, new_relevant=difference.new_relevant,
        estimated_precision=estimate,
    )
    failures = []
    if marginal is None or not _at_least(marginal, config.min_marginal_precision):
        failures.append("Marginal precision is undefined or below the minimum")
    if difference.new_relevant < config.min_new_relevant:
        failures.append("Too few newly discovered relevant publications")
    if estimate is None:
        failures.append("No usable difference sample")
    elif proposal.current_precision < config.target_precision:
        if not _at_least(estimate, proposal.current_precision):
            failures.append("Estimated precision decreases while below target")
    elif _at_least(config.target_precision, estimate):
        failures.append("Estimated precision does not stay above target")
    _decide(proposal, failures, "Marginal precision, new relevant count and weighted precision pass.")


ProgressCallback = Callable[[str, OptimizationResult, pd.DataFrame | None], None]


@dataclass
class _Run:
    """API connections and local storage for one optimization run."""

    result: OptimizationResult
    work_dir: Path
    scopus_client: httpx.Client | None
    openai_client: AsyncOpenAI | None
    demo: DemoCorpus | None
    on_progress: ProgressCallback | None

    @property
    def screening_dir(self) -> Path:
        base = self.work_dir / ".screening"
        if self.result.local_openai:
            # Each explicit live demonstration starts fresh. Repeated queries within
            # that run reuse the same classifications and candidate reviews.
            return base / "local-openai" / self.result.history_path.stem
        return base

    def notify(self, stage: str, candidates: pd.DataFrame | None = None) -> None:
        if self.on_progress:
            self.on_progress(stage, self.result, candidates)

    async def sample(self, query: BooleanQuery, *, difference: bool = False) -> Sample:
        result = self.result
        size = result.config.expansion_sample_size if difference else result.config.sample_size
        if difference or not result.evaluations:
            size = min(size, result.remaining)
        exclude = result.current_query if difference else None
        if self.demo:
            search = self.demo.search(query, size, exclude)
        else:
            search = await asyncio.to_thread(
                search_scopus, query, sample_size=size, exclude_query=exclude,
                client=self.scopus_client, cache_dir=self.work_dir / ".scopus-cache",
            )
        # A refreshed query can reuse many earlier labels even with few slots left.
        publications = {_identity(record): record for record in search.records}
        if difference:
            for key in result.evaluations[-1].record_ids:
                publications.pop(key, None)
        new_ids = [key for key in publications if key not in result.records][:result.remaining]
        if self.demo and not self.demo.use_openai:
            result.records.update({key: self.demo.records[key] for key in new_ids})
        elif new_ids:
            report = await screen_publications(
                [publications[k] for k in new_ids], result.screening,
                client=self.openai_client, output_dir=self.screening_dir,
            )
            result.records.update(zip(new_ids, report.records, strict=True))

        ids = [key for key in publications if key in result.records]
        classified = [result.records[k] for k in ids if result.records[k].classification is not None]
        relevant = sum(map(_relevant, classified))
        return Sample(
            query=search.query, total_results=search.total_results,
            source="local" if self.demo else "scopus",
            record_ids=ids, new_ids=new_ids, classified_count=len(classified),
            relevant_count=relevant, new_relevant=sum(_relevant(result.records[k]) for k in new_ids),
            precision=relevant / len(classified) if classified else None,
        )

    async def propose(self, operation: Operation, iteration: int) -> Proposal | None:
        result = self.result
        query = result.current_query
        current = result.evaluations[-1]
        if current.precision is None:
            return None
        records = [result.records[k] for k in current.record_ids]
        # Lock both directions for each attempted group/term, even after another edit.
        tried = {(p.group_index, p.term.casefold()) for p in result.history}
        if operation == "reduction":
            ranking = evaluate_terms(query, records)
            # Unobserved and perfectly precise terms cannot remove a known false positive.
            ranking = ranking.loc[ranking["term_precision"] < 1.0]
        else:
            self.notify("reviewing")
            ranking = await discover_candidates(
                query, records, result.screening.research_question, model=result.screening.model,
                client=self.openai_client, cache_dir=self.screening_dir / "candidates",
                local_review=self.demo.review if self.demo and not self.demo.use_openai else None,
            )
            self.notify("candidates", ranking)
            ranking = ranking.loc[ranking["suitable"].fillna(False)]

        for row in ranking.itertuples(index=False):
            group = int(row.group_index)
            if (group, row.term.casefold()) in tried:
                continue
            if operation == "reduction":
                proposed = remove_term(query, group, row.term)
                metrics = {
                    "document_frequency": row.document_frequency,
                    "relevant_document_frequency": row.relevant_document_frequency,
                    "term_precision": row.term_precision,
                    "unique_relevant_contribution": row.unique_relevant_contribution,
                    "unique_irrelevant_contribution": row.unique_irrelevant_contribution,
                }
            else:
                proposed = add_term(query, group, row.term)
                metrics = {
                    "relevant_document_frequency": row.relevant_document_frequency,
                    "irrelevant_document_frequency": row.irrelevant_document_frequency,
                    "score": row.score, "candidate_precision": row.precision,
                }
            return Proposal(
                iteration=iteration, operation=operation, term=row.term, group_index=group,
                before=query, proposed=proposed, current_precision=current.precision,
                current_hits=current.total_results, metrics=metrics,
                candidate_reasoning=row.reasoning if operation == "expansion" else None,
            )
        return None

    async def refresh(self, proposal: Proposal) -> Sample:
        result = self.result
        if result.remaining:
            return await self.sample(result.current_query)
        # Only an expansion can exhaust the budget during validation. Its two
        # disjoint samples already provide a hit-weighted evaluation.
        previous = result.evaluations[-1]
        delta = proposal.difference
        assert delta is not None
        return Sample(
            query=serialize_query(result.current_query), source="weighted",
            total_results=previous.total_results + delta.total_results,
            record_ids=previous.record_ids + delta.record_ids, new_ids=[],
            classified_count=previous.classified_count + delta.classified_count,
            relevant_count=previous.relevant_count + delta.relevant_count,
            new_relevant=0, precision=proposal.metrics["estimated_precision"],
        )

    async def run(self) -> str:
        result = self.result
        config = result.config
        if not result.remaining:
            return "max_screened_records"
        if not config.max_iterations:
            return "max_iterations"
        result.evaluations.append(await self.sample(result.current_query))
        result.save()
        self.notify("evaluated")
        consecutive = 0
        for iteration in range(1, config.max_iterations + 1):
            current = result.evaluations[-1]
            if not result.remaining:
                return "max_screened_records"
            if current.precision is None:
                return "no_classified_records"
            operations: tuple[Operation, Operation] = ("expansion", "reduction")
            if current.precision < config.target_precision:
                operations = ("reduction", "expansion")
            attempted = False
            for operation in operations:
                proposal = await self.propose(operation, iteration)
                if proposal is None:
                    continue
                attempted = True
                result.history.append(proposal)
                self.notify("proposed")
                if operation == "reduction":
                    assess_reduction(proposal, current, list(result.records.values()), config)
                else:
                    delta = await self.sample(proposal.proposed, difference=True)
                    assess_expansion(proposal, delta, config)

                self.notify("decided")
                if proposal.accepted:
                    result.current_query = proposal.proposed
                    result.save()
                    result.evaluations.append(await self.refresh(proposal))
                    result.save()
                    self.notify("evaluated")
                    consecutive = 0
                    break  # Only one accepted edit per iteration.
                result.save()
                consecutive += 1
                if not result.remaining:
                    return "max_screened_records"
                if consecutive >= config.max_consecutive_rejections:
                    return "max_consecutive_rejections"
            if not attempted:
                return "no_candidates"
        return "max_iterations" if result.remaining else "max_screened_records"


async def optimize_query(
    query: BooleanQuery | str,
    screening: ScreeningConfig,
    *,
    config: OptimizationConfig = OptimizationConfig(),
    work_dir: Path = Path("."),
    scopus_client: httpx.Client | None = None,
    openai_client: AsyncOpenAI | None = None,
    demo: DemoCorpus | None = None,
    on_progress: ProgressCallback | None = None,
) -> OptimizationResult:
    """Optimize a WP1 query and checkpoint every decision to a new JSON history."""
    initial = parse_query(query) if isinstance(query, str) else query
    if demo and not demo.use_openai and screening != demo.screening:
        raise ValueError("The cached demo labels apply only to the demo screening criteria")
    now = datetime.now(timezone.utc)
    result = OptimizationResult(
        started_at=now, config=config, screening=screening,
        history_path=work_dir / ".optimization" / f"{now:%Y%m%dT%H%M%S%fZ}.json",
        initial_query=initial, current_query=initial, demo=demo is not None,
        local_openai=demo is not None and demo.use_openai,
    )
    run = _Run(result, work_dir, scopus_client, openai_client, demo, on_progress)
    try:
        result.stop_reason = await run.run()
    except Exception as exc:
        result.stop_reason = f"error: {type(exc).__name__}"
        if result.history and not result.history[-1].justification:
            result.history[-1].justification = "Validation could not be completed."
        raise
    finally:
        result.save()
    return result
