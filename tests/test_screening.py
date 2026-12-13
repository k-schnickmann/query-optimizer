"""Exercise the actual OpenAI SDK parser with a mocked HTTP transport."""

import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx2  # Transport used internally by the OpenAI 3.x SDK
from openai import AsyncOpenAI
from pydantic import ValidationError

from screening import ScreeningConfig, ScreeningReport, screen_publications
from scopus import Publication


def publication(title: str, eid: str | None = "1", abstract: str | None = "A study.") -> Publication:
    return Publication(eid=eid, title=title, abstract=abstract, year=2025, keywords=["AI"])


class ScreeningTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.config = ScreeningConfig(
            research_question="Does AI help students learn?",
            inclusion_criteria="Classroom studies",
            exclusion_criteria="Reviews",
        )
        self.requests = []
        self.active = self.peak = 0
        self.client = await self.enterAsyncContext(AsyncOpenAI(
            api_key="mock-key",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.respond)),
        ))

    async def respond(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        title = json.loads(body["input"])["title"]
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.01 if title == "slow" else 0)
        self.active -= 1
        if title == "unavailable":
            return httpx2.Response(503, json={"error": {"message": "mock-key"}})
        decision = {"relevant": title != "review", "reasoning": f"Evidence from {title}."}
        if title == "invalid":
            decision["relevant"] = "true"
        if title == "blank":
            decision["reasoning"] = "  "
        content = {"type": "output_text", "text": json.dumps(decision), "annotations": []}
        if title == "refused":
            content = {"type": "refusal", "refusal": "Cannot classify."}
        return httpx2.Response(200, json={
            "id": "resp_mock", "object": "response",
            "status": "incomplete" if title == "incomplete" else "completed",
            "output": [{
                "type": "message", "id": "msg_mock", "role": "assistant",
                "status": "completed", "content": [content],
            }],
        })

    async def screen(self, records, config=None, **options):
        return await screen_publications(
            records, config or self.config, output_dir=self.directory, client=self.client, **options
        )

    async def test_structured_request_and_persisted_report(self):
        records = [publication("trial"), publication("review", "2"),
                   publication("unavailable", "3"), publication("missing", "4", None)]
        report = await self.screen(records)
        self.assertEqual(len(self.requests), 3)
        body = self.requests[0]
        self.assertEqual(json.loads(body["input"]), {
            "research_question": self.config.research_question,
            "inclusion_criteria": "Classroom studies", "exclusion_criteria": "Reviews",
            "title": "trial", "abstract": "A study.",
        })
        self.assertEqual(body["model"], self.config.model)
        self.assertFalse(body["store"])
        schema = body["text"]["format"]
        self.assertTrue(schema["strict"])
        self.assertEqual(schema["type"], "json_schema")
        self.assertEqual(set(schema["schema"]["required"]), {"relevant", "reasoning"})
        self.assertEqual([r.status for r in report.records],
                         ["classified", "classified", "failed", "insufficient_metadata"])
        self.assertEqual(report.records[0].classification.reasoning, "Evidence from trial.")
        self.assertFalse(report.records[1].classification.relevant)
        self.assertEqual(report.records[2].error, "InternalServerError")
        self.assertEqual((report.relevant_count, report.classified_count), (1, 2))
        self.assertEqual(report.estimated_precision, 0.5)
        path, = (self.directory / "runs").glob("*.json")
        content = path.read_text()
        self.assertNotIn("mock-key", content)
        self.assertEqual(ScreeningReport.model_validate_json(content), report)
        self.assertEqual(json.loads(content)["estimated_precision"], 0.5)
        self.assertEqual(json.loads(content)["records"][0]["keywords"], ["AI"])

    async def test_concurrency_order_and_duplicate_rows(self):
        records = [publication("slow"), publication("other", "2"), publication("slow"),
                   publication("third", "3"), publication("fourth", "4")]
        report = await self.screen(records, max_concurrency=2)
        self.assertEqual(self.peak, 2)
        self.assertEqual(len(self.requests), 4)
        self.assertEqual([r.eid for r in report.records], [r.eid for r in records])
        self.assertEqual(report.records[0].classification, report.records[2].classification)
        self.assertEqual(report.classified_count, 5)

    async def test_cache_survives_restart_and_allows_overlapping_samples(self):
        first = await self.screen([publication("trial")])
        with patch("screening.AsyncOpenAI", side_effect=AssertionError("unexpected client")):
            offline = await screen_publications(
                [publication("trial")], self.config, output_dir=self.directory, max_concurrency=1
            )
        self.assertEqual(offline.records, first.records)
        combined = await self.screen([publication("trial"), publication("review", "2")])
        self.assertEqual(combined.estimated_precision, 0.5)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(len(list((self.directory / "runs").glob("*.json"))), 3)

    async def test_cache_identity(self):
        record = publication("trial")
        await self.screen([record])
        for field, value in (
            ("research_question", "Another question?"), ("inclusion_criteria", None),
            ("exclusion_criteria", "Animal studies"), ("model", "different-model"),
            ("max_output_tokens", 128),
        ):
            await self.screen([record], self.config.model_copy(update={field: value}))
        await self.screen([publication("trial", "2"), publication("trial", abstract="Correction.")])
        self.assertEqual(len(self.requests), 8)

    async def test_missing_eids_use_content(self):
        records = [publication("trial", None), publication("review", None)]
        await self.screen(records)
        again = await self.screen(records)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(again.estimated_precision, 0.5)

    async def test_resume_from_report_retries_only_failed_rows(self):
        await self.screen([publication("trial"), publication("unavailable", "2")])
        path, = (self.directory / "runs").glob("*.json")
        previous = ScreeningReport.model_validate_json(path.read_bytes())
        resumed = await self.screen(previous.records)
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(json.loads(self.requests[-1]["input"])["title"], "unavailable")
        self.assertEqual(resumed.records[0], previous.records[0])
        self.assertEqual(resumed.estimated_precision, 1.0)

    async def test_no_classifiable_metadata_or_empty_batch(self):
        records = [publication(" "), publication("trial", abstract=None),
                   publication("trial", abstract="[No abstract available]")]
        with patch("screening.AsyncOpenAI", side_effect=AssertionError("unexpected client")):
            for batch in (records, []):
                report = await screen_publications(
                    batch, ScreeningConfig(research_question="Q?"), output_dir=self.directory
                )
                self.assertIsNone(report.estimated_precision)
                self.assertEqual(report.classified_count, 0)
                for row in report.records:
                    self.assertEqual(row.status, "insufficient_metadata")
                    self.assertIsNone(row.classification)

    async def test_unusable_outputs_are_retryable(self):
        records = [publication(t) for t in ("unavailable", "incomplete", "invalid", "refused", "blank")]
        for _ in range(2):
            report = await self.screen(records)
            self.assertTrue(all(r.status == "failed" and r.error for r in report.records))
            self.assertIsNone(report.estimated_precision)
        self.assertEqual(len(self.requests), 10)
        self.assertFalse(list((self.directory / "cache").glob("*.json")))

    async def test_invalid_configuration(self):
        with self.assertRaises(ValidationError):
            ScreeningConfig(research_question="  ")
        with self.assertRaises(ValueError):
            await self.screen([publication("trial")], max_concurrency=0)
        self.assertEqual(self.requests, [])
