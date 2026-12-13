"""WP4 tests with synthetic publications and simulated OpenAI responses."""

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx2
import pandas as pd
from openai import AsyncOpenAI

from candidate_discovery import discover_candidates, rank_candidates
from query import parse_query
from screening import Classification, ScreenedPublication


def publication(
    title: str, abstract: str = "", keywords: tuple[str, ...] = (), *,
    relevant: bool = True, eid: str | None = None,
) -> ScreenedPublication:
    return ScreenedPublication(
        eid=eid, title=title, abstract=abstract, keywords=list(keywords), year=2025,
        status="classified",
        classification=Classification(relevant=relevant, reasoning="Synthetic label."),
    )


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.query = parse_query('(AI OR "Machine Learning") AND educat* NOT editorial')

    def test_binary_counts_relevant_threshold_precision_and_score(self):
        records = [
            publication("Tutor tutor", "Mentor", ("tutor", "rare")),
            publication("MENTOR", "Tutor", ("rare",)),
            publication("Tutor", keywords=("mentor",)),
            publication("Tutor"),
            publication("Tutor", "Rare", relevant=False),
            publication("Rare", "Tutor", relevant=False),
        ]
        ranking = rank_candidates(self.query, records)
        self.assertEqual(ranking.term.tolist(), ["mentor", "tutor"])
        self.assertEqual(ranking.relevant_document_frequency.tolist(), [3, 4])
        self.assertEqual(ranking.irrelevant_document_frequency.tolist(), [0, 2])
        self.assertEqual(ranking.precision.tolist(), [1, 4 / 6])
        self.assertAlmostEqual(ranking.score[0], math.log(4))
        self.assertAlmostEqual(ranking.score[1], (4 / 6) * math.log(5))
        self.assertIn("rare", rank_candidates(self.query, records, min_relevant_df=2).term.tolist())

    def test_ngrams_normalization_query_filter_and_field_boundaries(self):
        records = [publication(
            "The ADAPTIVE tutoring platform", "AI machine-learning education editorial",
            ("Café", "Virtual tutor"),
        ) for _ in range(3)]
        terms = set(rank_candidates(self.query, records).term)
        self.assertTrue({"adaptive", "adaptive tutoring", "adaptive tutoring platform",
                         "tutoring platform", "cafe", "virtual tutor"} <= terms)
        self.assertTrue(terms.isdisjoint({
            "the", "the adaptive", "ai", "machine learning", "education", "editorial",
            "platform ai", "editorial cafe", "cafe virtual", "ai machine learning education",
        }))

    def test_insufficient_evidence_duplicates_and_unclassified_rows(self):
        one = publication("Tutoring", eid="1")
        two = publication("Tutoring", eid="2")
        three = publication("Tutoring", eid="3")
        records = [one, one, two]
        for status in ("failed", "insufficient_metadata"):
            records.append(three.model_copy(update={"status": status, "classification": None}))
        self.assertTrue(rank_candidates(self.query, records).empty)
        ranking = rank_candidates(self.query, records + [three])
        self.assertEqual(ranking.relevant_document_frequency.tolist(), [3])

    def test_empty_input_vocabulary_and_invalid_threshold(self):
        for records in ([], [publication("the and of")] * 3, [publication("AI")] * 3):
            self.assertTrue(rank_candidates(self.query, records).empty)
        with self.assertRaises(ValueError):
            rank_candidates(self.query, [], min_relevant_df=0)


class ReviewTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.query = parse_query("(AI OR robotics) AND education NOT editorial")
        self.question = "Can AI improve education?"
        self.records = [publication("instruction", keywords=tuple(
            f"term{i:02}" for i in range(23)
        )) for _ in range(3)]
        self.requests = []
        self.failure = None
        self.client = await self.enterAsyncContext(AsyncOpenAI(
            api_key="mock-key", max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.respond)),
        ))

    async def respond(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        terms = json.loads(body["input"])["candidates"]
        # Deliberately return decisions in a different order from the ranking.
        reviews = [{
            "term": term, "suitable": term == "instruction",
            "group_index": 1 if term == "instruction" else None,
            "reasoning": "Synonym for education." if term == "instruction" else "Unrelated.",
        } for term in reversed(terms)]
        if self.failure == "duplicate":
            reviews[0] = reviews[-1]
        elif self.failure == "missing":
            reviews.pop()
        elif self.failure == "invalid group":
            reviews[-1]["group_index"] = 2
        elif self.failure == "missing group":
            reviews[-1]["group_index"] = None
        elif self.failure == "assigned rejection":
            reviews[0]["group_index"] = 0
        text = json.dumps({"reviews": reviews})
        return httpx2.Response(200, json={
            "id": "resp_mock", "object": "response", "status": "completed",
            "output": [{
                "type": "message", "id": "msg_mock", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }],
        })

    async def discover(self, **kwargs):
        return await discover_candidates(
            self.query, self.records, self.question, cache_dir=self.directory,
            client=self.client, **kwargs,
        )

    async def test_only_top_twenty_reviewed_and_decisions_align(self):
        frame = await self.discover()
        self.assertEqual(len(self.requests), 1)
        body = self.requests[0]
        self.assertTrue(body["text"]["format"]["strict"])
        self.assertFalse(body["store"])
        payload = json.loads(body["input"])
        self.assertEqual(payload["research_question"], self.question)
        self.assertEqual(payload["concept_groups"], [
            {"group_index": 0, "terms": ["AI", "robotics"]},
            {"group_index": 1, "terms": ["education"]},
        ])
        self.assertEqual(payload["exclusions"], ["editorial"])
        self.assertEqual(payload["candidates"], ["instruction"] + [f"term{i:02}" for i in range(19)])
        self.assertEqual(len(frame), 24)
        self.assertEqual(frame.loc[frame.suitable, "term"].tolist(), ["instruction"])
        self.assertEqual(frame.loc[0, "group_index"], 1)
        self.assertEqual(frame.loc[0, "reasoning"], "Synonym for education.")
        self.assertFalse(frame.loc[1, "suitable"])
        self.assertTrue(pd.isna(frame.loc[1, "group_index"]))
        self.assertEqual(frame.loc[1, "reasoning"], "Unrelated.")
        self.assertTrue(frame.iloc[20:][["suitable", "group_index", "reasoning"]].isna().all().all())
        metrics = rank_candidates(self.query, self.records)
        pd.testing.assert_frame_equal(frame[metrics.columns], metrics)

    async def test_cache_scope_and_small_batch(self):
        self.records = [publication("instruction")] * 3
        first = await self.discover()
        with patch("candidate_discovery.AsyncOpenAI", side_effect=AssertionError("unexpected client")):
            cached = await discover_candidates(
                self.query, self.records, self.question, cache_dir=self.directory
            )
        pd.testing.assert_frame_equal(first, cached)
        self.assertEqual(len(self.requests), 1)
        self.question = "Another question?"
        await self.discover()
        self.query = parse_query("AI AND education")
        await self.discover()
        await self.discover(model="different-model")
        self.assertEqual(len(self.requests), 4)

    async def test_bad_assignments_or_incomplete_reviews_do_not_get_cached(self):
        for failure in ("missing", "duplicate", "invalid group", "missing group", "assigned rejection"):
            self.failure = failure
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                await self.discover()
        self.assertEqual(list(self.directory.iterdir()), [])

    async def test_empty_ranking_needs_no_client(self):
        with patch("candidate_discovery.AsyncOpenAI", side_effect=AssertionError("unexpected client")):
            frame = await discover_candidates(self.query, [], self.question, cache_dir=self.directory)
        self.assertTrue(frame.empty)
        self.assertTrue({"suitable", "group_index", "reasoning"} <= set(frame.columns))
