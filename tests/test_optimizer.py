"""Offline WP1–WP5 runs with synthetic Scopus pages and structured OpenAI replies."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import httpx2
from openai import AsyncOpenAI
from pydantic import ValidationError

from optimizer import OptimizationConfig, OptimizationResult, optimize_query
from query import parse_query, serialize_query
from screening import ScreeningConfig


def papers(prefix: str, terms: str, relevant: int, irrelevant: int = 0) -> list[dict]:
    return [
        {"eid": f"{prefix}{i}", "dc:title": f"{terms} {prefix}{i}",
         "dc:description": "Relevant." if i < relevant else "Unrelated."}
        for i in range(relevant + irrelevant)
    ]


def syntax(text: str) -> str:
    return serialize_query(parse_query(text))


def difference(expanded: str, current: str) -> str:
    return f"({syntax(expanded)}) AND NOT ({syntax(current)})"


class OptimizationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, SCOPUS_API_KEY="mock-scopus-key"))
        self.pages = {}
        self.searches = []
        self.classified = []
        self.reviewed = []
        self.suitable = {"gamma": 0}
        self.scopus = self.enterContext(httpx.Client(transport=httpx.MockTransport(self.search)))
        self.openai = await self.enterAsyncContext(AsyncOpenAI(
            api_key="mock-openai-key", max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.respond)),
        ))

    def search(self, request: httpx.Request) -> httpx.Response:
        params = request.url.params
        query = params["query"]
        start, count = int(params["start"]), int(params["count"])
        self.searches.append((query, start, count))
        total, records = self.pages[query]
        if total is None:
            return httpx.Response(429)
        return httpx.Response(200, json={"search-results": {
            "opensearch:totalResults": str(total), "entry": records[start:start + count],
        }})

    async def respond(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        payload = json.loads(body["input"])
        if "candidates" in payload:
            self.reviewed.append(payload)
            decision = {"reviews": [
                {"term": term, "suitable": term in self.suitable,
                 "group_index": self.suitable.get(term), "reasoning": "Synthetic review."}
                for term in payload["candidates"]
            ]}
        else:
            self.classified.append(payload["title"])
            if payload["abstract"] == "Unavailable.":
                return httpx2.Response(503, json={"error": {"message": "Test failure"}})
            decision = {"relevant": payload["abstract"] == "Relevant.", "reasoning": "Test label."}
        return httpx2.Response(200, json={
            "id": "resp_mock", "object": "response", "status": "completed",
            "output": [{
                "type": "message", "id": "msg_mock", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": json.dumps(decision), "annotations": []}],
            }],
        })

    async def optimize(self, text: str, **settings) -> OptimizationResult:
        result = await optimize_query(
            text, ScreeningConfig(research_question="What is alpha?"),
            config=OptimizationConfig(**settings), work_dir=self.work,
            scopus_client=self.scopus, openai_client=self.openai,
        )
        saved = result.history_path.read_text()
        self.assertNotIn("mock-scopus-key", saved)
        self.assertNotIn("mock-openai-key", saved)
        self.assertEqual(OptimizationResult.model_validate_json(saved), result)
        self.assertTrue(all(p.justification for p in result.history))
        accepted = [p.iteration for p in result.history if p.accepted]
        self.assertEqual(len(accepted), len(set(accepted)))
        self.assertEqual(len(result.evaluations), len(accepted) + 1 if result.evaluations else 0)
        return result

    async def test_reduction_at_five_point_boundary_and_fresh_evaluation(self):
        keep = papers("k", "alpha", 3, 7)
        self.pages[syntax("alpha OR noise")] = (12, keep + papers("n", "noise", 0, 2))
        self.pages[syntax("alpha")] = (11, keep + papers("x", "alpha", 1))
        result = await self.optimize("alpha OR noise", max_iterations=1)
        change, = result.history
        self.assertEqual(change.term, "noise")
        self.assertTrue(change.accepted)
        self.assertEqual(change.current_precision, 0.25)
        self.assertAlmostEqual(change.metrics["precision_gain"], 0.05)
        self.assertEqual(change.metrics["relevant_retention"], 1)
        self.assertEqual(result.current_query, parse_query("alpha"))
        refreshed = result.evaluations[-1]
        self.assertEqual(refreshed.new_ids, ["x0"])
        self.assertEqual(refreshed.precision, 4 / 11)
        self.assertEqual(len(self.classified), 13)
        self.assertEqual(self.reviewed, [])
        self.assertEqual(result.stop_reason, "max_iterations")

    async def test_reduction_rejected_then_expansion_below_target(self):
        query = "alpha OR noise"
        expanded = "alpha OR noise OR gamma"
        base = papers("k", "alpha gamma", 3) + papers("n", "noise", 1, 8)
        delta = papers("d", "gamma", 3, 5)
        self.pages[syntax(query)] = (12, base)
        self.pages[difference(expanded, query)] = (8, delta)
        self.pages[syntax(expanded)] = (20, base + delta)
        result = await self.optimize(query, max_iterations=1)
        first, second = result.history
        self.assertFalse(first.accepted)
        self.assertEqual(first.metrics["relevant_retention"], 3 / 4)
        self.assertIn("retention", first.justification)
        self.assertEqual(second.iteration, first.iteration)
        self.assertTrue(second.accepted)
        self.assertEqual(second.metrics["estimated_precision"], 7 / 20)
        self.assertEqual(result.current_query, parse_query(expanded))

    async def test_exact_retention_threshold_passes(self):
        kept = papers("a", "alpha", 19)
        self.pages[syntax("alpha OR noise")] = (50, kept + papers("n", "noise", 1, 30))
        self.pages[syntax("alpha")] = (19, kept)
        result = await self.optimize("alpha OR noise", max_iterations=1)
        proposal, = result.history
        self.assertTrue(proposal.accepted)
        self.assertEqual(proposal.metrics["relevant_retention"], 0.95)
        self.assertEqual(proposal.metrics["known_relevant"], 20)
        self.assertEqual(proposal.metrics["retained_relevant"], 19)

    async def test_small_gain_stops_before_fallback_at_rejection_limit(self):
        self.pages[syntax("alpha OR noise")] = (
            11, papers("a", "alpha gamma", 3, 7) + papers("n", "noise", 0, 1)
        )
        result = await self.optimize("alpha OR noise", max_consecutive_rejections=1)
        proposal, = result.history
        self.assertFalse(proposal.accepted)
        self.assertEqual(proposal.metrics["relevant_retention"], 1)
        self.assertIn("Precision gain", proposal.justification)
        self.assertEqual(result.stop_reason, "max_consecutive_rejections")
        self.assertFalse(self.reviewed)

    async def test_expansion_weights_by_population_and_preserves_exclusions(self):
        query = "alpha NOT editorial"
        expanded = "(alpha OR gamma) NOT editorial"
        base = papers("a", "alpha gamma", 4, 1)
        delta = papers("b", "gamma", 3, 12)
        self.pages[syntax(query)] = (1000, base)
        self.pages[difference(expanded, query)] = (100, delta)
        self.pages[syntax(expanded)] = (1100, base[:3] + delta[:2])
        result = await self.optimize(query, sample_size=5, expansion_sample_size=15, max_iterations=1)
        change, = result.history
        self.assertTrue(change.accepted)
        self.assertEqual(change.operation, "expansion")
        self.assertEqual(change.difference.query, difference(expanded, query))
        self.assertEqual(change.metrics["new_relevant"], 3)
        self.assertEqual(change.metrics["marginal_precision"], 0.2)
        self.assertAlmostEqual(change.metrics["estimated_precision"], 820 / 1100)
        self.assertEqual(result.evaluations[-1].precision, 1.0)
        self.assertEqual(len(self.classified), 20)
        self.assertEqual(len(result.records), 20)
        self.assertEqual(len(self.searches), 3)

    async def test_reject_expansion_if_weighted_estimate_violates_target(self):
        self.pages[syntax("alpha")] = (100, papers("a", "alpha gamma", 3, 2))
        self.pages[difference("alpha OR gamma", "alpha")] = (900, papers("b", "gamma", 3, 7))
        result = await self.optimize("alpha", sample_size=5, expansion_sample_size=10)
        change, = result.history
        self.assertFalse(change.accepted)
        self.assertAlmostEqual(change.metrics["estimated_precision"], 0.33)
        self.assertIn("target", change.justification)
        self.assertEqual(result.stop_reason, "no_candidates")
        self.assertEqual(result.current_query, result.initial_query)
        self.assertEqual(len(result.records), 15)

    async def test_low_marginal_precision_even_with_high_overall_precision(self):
        self.pages[syntax("alpha")] = (1000, papers("a", "alpha gamma", 5))
        self.pages[difference("alpha OR gamma", "alpha")] = (200, papers("g", "gamma", 3, 47))
        result = await self.optimize("alpha", sample_size=5, max_iterations=1)
        change, = result.history
        self.assertFalse(change.accepted)
        self.assertEqual(change.metrics["marginal_precision"], 3 / 50)
        self.assertGreater(change.metrics["estimated_precision"], 0.5)
        self.assertIn("Marginal precision", change.justification)
        self.assertEqual([s[1:] for s in self.searches[1:]], [(0, 25), (25, 25)])

    async def test_at_target_prefers_expansion_and_requires_strictly_above_target(self):
        self.pages[syntax("alpha OR noise")] = (6, papers("a", "alpha gamma", 3) + papers("n", "noise", 0, 3))
        self.pages[difference("alpha OR noise OR gamma", "alpha OR noise")] = (6, papers("g", "gamma", 3, 3))
        result = await self.optimize("alpha OR noise", max_consecutive_rejections=1)
        change, = result.history
        self.assertEqual(change.operation, "expansion")
        self.assertEqual(change.metrics["estimated_precision"], 0.50)
        self.assertFalse(change.accepted)

    async def test_below_target_marginal_dilution_rejected(self):
        self.pages[syntax("alpha")] = (8, papers("a", "alpha gamma", 3, 5))
        self.pages[difference("alpha OR gamma", "alpha")] = (10, papers("b", "gamma", 3, 7))
        result = await self.optimize("alpha")
        change, = result.history
        self.assertFalse(change.accepted)
        self.assertIn("decreases", change.justification)

    async def test_rejected_expansion_still_counts_toward_known_relevant_retention(self):
        query = "alpha OR noise"
        self.pages[syntax(query)] = (10, papers("a", "alpha gamma", 6) + papers("n", "noise", 0, 4))
        self.pages[difference("alpha OR noise OR gamma", query)] = (1, papers("g", "gamma", 1))
        result = await self.optimize(query, max_consecutive_rejections=2)
        expansion, reduction = result.history
        self.assertEqual([p.operation for p in result.history], ["expansion", "reduction"])
        self.assertEqual(expansion.metrics["new_relevant"], 1)
        self.assertFalse(expansion.accepted)
        self.assertEqual(reduction.metrics["relevant_retention"], 6 / 7)
        self.assertFalse(reduction.accepted)
        self.assertEqual(result.stop_reason, "max_consecutive_rejections")

    async def test_overlapping_differences_count_only_new_ids_and_skip_rejected_terms(self):
        self.suitable["delta"] = 0
        base = papers("a", "alpha gamma delta", 3) + papers("z", "alpha gamma", 1)
        overlap = papers("g", "gamma delta", 2)
        self.pages[syntax("alpha")] = (4, base)
        self.pages[difference("alpha OR gamma", "alpha")] = (4, overlap + [overlap[0], base[0]])
        self.pages[difference("alpha OR delta", "alpha")] = (3, overlap + papers("x", "delta", 1))
        result = await self.optimize("alpha")
        self.assertEqual([p.term for p in result.history], ["gamma", "delta"])
        self.assertEqual([p.metrics["new_relevant"] for p in result.history], [2, 1])
        self.assertEqual(result.history[-1].difference.classified_count, 3)
        self.assertTrue(all(not p.accepted for p in result.history))
        self.assertEqual(result.stop_reason, "no_candidates")
        self.assertEqual(len(self.classified), 7)
        self.assertEqual(len(result.records), 7)

    async def test_next_iteration_uses_new_precision_and_does_not_reverse_removal(self):
        self.suitable["noise"] = 0
        base = papers("a", "alpha noise gamma", 3) + papers("b", "alpha noise", 1)
        delta = papers("g", "gamma", 3)
        self.pages[syntax("alpha OR noise")] = (10, base + papers("n", "noise", 0, 6))
        self.pages[syntax("alpha")] = (4, base)
        self.pages[difference("alpha OR gamma", "alpha")] = (3, delta)
        self.pages[syntax("alpha OR gamma")] = (7, base + delta)
        result = await self.optimize("alpha OR noise", max_iterations=2)
        self.assertEqual([p.term for p in result.history], ["noise", "gamma"])
        self.assertEqual([p.iteration for p in result.history], [1, 2])
        self.assertEqual(result.history[1].current_precision, 1.0)
        self.assertIn("noise", self.reviewed[0]["candidates"])
        self.assertEqual(result.current_query, parse_query("alpha OR gamma"))
        self.assertEqual(result.evaluations[-1].total_results, 7)

    async def test_fallback_acceptance_resets_rejections_and_reuses_history_cache(self):
        query = "alpha OR noise"
        core = papers("a", "alpha gamma delta", 3) + papers("b", "alpha gamma", 1)
        self.suitable["delta"] = 0
        self.pages[syntax(query)] = (6, core + papers("n", "noise", 0, 2))
        self.pages[difference("alpha OR noise OR gamma", query)] = (0, [])
        self.pages[syntax("alpha")] = (4, core)
        self.pages[difference("alpha OR delta", "alpha")] = (0, [])
        result = await self.optimize(query, max_consecutive_rejections=2)
        self.assertEqual([p.accepted for p in result.history], [False, True, False])
        self.assertEqual([p.iteration for p in result.history], [1, 1, 2])
        self.assertEqual(result.stop_reason, "no_candidates")
        self.assertEqual(result.current_query, parse_query("alpha"))
        self.searches.clear()
        self.classified.clear()
        self.reviewed.clear()
        replay = await self.optimize(query, max_consecutive_rejections=2)
        self.assertEqual(replay.history, result.history)
        self.assertNotEqual(replay.history_path, result.history_path)
        self.assertFalse(self.searches or self.classified or self.reviewed)

    async def test_budget_is_checked_before_initial_and_difference_screening(self):
        self.pages[syntax("alpha")] = (30, papers("a", "alpha gamma", 4))
        self.pages[difference("alpha OR gamma", "alpha")] = (25, papers("d", "gamma", 5))
        result = await self.optimize("alpha", sample_size=4, max_screened_records=7)
        self.assertEqual([count for _, _, count in self.searches], [4, 3])
        self.assertEqual(result.stop_reason, "max_screened_records")
        self.assertTrue(result.history[0].accepted)
        self.assertEqual(result.evaluations[-1].source, "weighted")
        self.assertEqual(result.evaluations[-1].total_results, 55)
        self.assertEqual(len(self.classified), 7)
        self.assertEqual(len(self.reviewed), 1)

    async def test_initial_budget_stops_even_candidate_review(self):
        self.pages[syntax("alpha")] = (30, papers("a", "alpha gamma", 6))
        result = await self.optimize("alpha", max_screened_records=3)
        self.assertEqual(len(self.classified), 3)
        self.assertEqual(self.reviewed, [])
        self.assertEqual(result.history, [])
        self.assertEqual(result.stop_reason, "max_screened_records")

    async def test_refresh_caps_new_screenings_and_reuses_old_records(self):
        keep = papers("a", "alpha", 3)
        self.pages[syntax("alpha OR noise")] = (8, keep + papers("n", "noise", 0, 5))
        self.pages[syntax("alpha")] = (8, papers("f", "alpha", 2, 3) + keep)
        result = await self.optimize("alpha OR noise", max_screened_records=10)
        self.assertEqual(result.stop_reason, "max_screened_records")
        self.assertEqual(len(self.classified), 10)
        self.assertEqual(result.evaluations[-1].new_ids, ["f0", "f1"])
        self.assertEqual(result.evaluations[-1].classified_count, 5)
        self.assertEqual(len(result.records), 10)
        self.assertFalse(self.reviewed)

    async def test_zero_budget_or_iterations_makes_no_requests(self):
        for limit in ("max_iterations", "max_screened_records"):
            result = await self.optimize("alpha", **{limit: 0})
            self.assertEqual(result.stop_reason, limit)
            self.assertFalse(result.history or result.evaluations)
        self.assertFalse(self.searches or self.classified or self.reviewed)

    async def test_no_classified_records(self):
        self.pages[syntax("alpha")] = (0, [])
        result = await self.optimize("alpha")
        self.assertEqual(result.stop_reason, "no_classified_records")
        self.assertIsNone(result.evaluations[0].precision)
        self.assertFalse(self.classified or self.reviewed)

    async def test_no_removal_of_perfect_or_unobserved_terms(self):
        self.pages[syntax("alpha OR noise")] = (4, papers("a", "alpha", 4))
        result = await self.optimize("alpha OR noise")
        self.assertEqual(result.stop_reason, "no_candidates")
        self.assertEqual(result.history, [])

    async def test_failed_or_missing_labels_excluded_from_marginal_precision(self):
        self.pages[syntax("alpha")] = (4, papers("a", "alpha gamma", 3, 1))
        delta = papers("g", "gamma", 3, 2)
        delta[-1]["dc:description"] = "Unavailable."
        delta[-2]["dc:description"] = None
        self.pages[difference("alpha OR gamma", "alpha")] = (5, delta)
        result = await self.optimize("alpha", max_screened_records=9)
        self.assertEqual(result.history[0].metrics["marginal_precision"], 1.0)
        self.assertEqual(result.history[0].difference.classified_count, 3)
        self.assertEqual(result.records["g4"].status, "failed")
        self.assertEqual(result.records["g3"].status, "insufficient_metadata")

    async def test_error_preserves_prior_evidence_and_unvalidated_proposal(self):
        self.pages[syntax("alpha")] = (4, papers("a", "alpha gamma", 3, 1))
        self.pages[difference("alpha OR gamma", "alpha")] = (None, [])
        with self.assertRaises(httpx.HTTPStatusError):
            await self.optimize("alpha")
        path, = (self.work / ".optimization").glob("*.json")
        result = OptimizationResult.model_validate_json(path.read_bytes())
        self.assertEqual(len(result.records), 4)
        self.assertFalse(result.history[0].accepted)
        self.assertIn("Validation", result.history[0].justification)
        self.assertIn("HTTPStatusError", result.stop_reason)

    def test_validate_settings(self):
        for invalid in ({"min_precision_gain": -0.01}, {"target_precision": 1.1},
                        {"expansion_sample_size": 0}, {"max_screened_records": -1}):
            with self.assertRaises(ValidationError):
                OptimizationConfig(**invalid)
