"""Offline dashboard, demo and export checks using Streamlit's application runner."""

import io
import json
import os
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import httpx2
import pandas as pd
from streamlit.testing.v1 import AppTest

from demo import DemoCorpus
from optimizer import OptimizationResult
from reporting import development, history_csv, relevant_table

APP = Path(__file__).resolve().parents[1] / "app.py"


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(chdir(self.work))
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY="", SCOPUS_API_KEY=""))
        self.search = self.enterContext(patch.object(httpx.Client, "send", autospec=True))
        self.llm = self.enterContext(patch.object(httpx2.AsyncClient, "send", autospec=True))
        self.app = AppTest.from_file(str(APP), default_timeout=20).run()
        self.assert_ok()
        self.search.assert_not_called()
        self.llm.assert_not_called()

    def assert_ok(self):
        self.assertFalse(self.app.exception, [e.message for e in self.app.exception])
        self.assertFalse(self.app.error, [e.value for e in self.app.error])

    def html(self) -> str:
        return "\n".join(e.proto.body for e in self.app.get("html"))

    def test_demo_end_to_end_and_downloads(self):
        app = self.app
        self.assertNotIn("demo", app.session_state)
        self.assertFalse(app.tabs)
        self.assertFalse((self.work / ".optimization").exists())
        app.button[0].click().run()
        self.assert_ok()
        self.assertEqual([tab.label for tab in app.tabs],
                         ["Optimization progress", "Term analysis", "Final report"])
        self.assertEqual(len(app.number_input), 10)
        self.assertEqual(len(app.get("vega_lite_chart")), 3)
        downloads = app.get("download_button")
        self.assertEqual([b.label for b in downloads], ["Download JSON", "Download CSV"])
        self.search.assert_not_called()
        self.llm.assert_not_called()
        run, rankings = app.session_state["demo"]
        self.assertTrue(run.demo)
        self.assertEqual([p.term for p in run.history if p.accepted],
                         ["digital", "telecommuting", "wellness"])
        self.assertEqual(run.stop_reason, "max_consecutive_rejections")
        self.assertEqual(len(run.records), 36)
        self.assertEqual(run.evaluations[-1].total_results, 21)
        self.assertEqual(len(relevant_table(run)), 17)
        self.assertIn("76.2%", self.html())
        self.assertIn("16 of 21 classified", self.html())
        self.assertTrue(rankings)
        self.assertEqual(OptimizationResult.model_validate_json(run.history_path.read_bytes()), run)
        table = pd.read_csv(io.BytesIO(history_csv(run)))
        self.assertEqual(table["Term"].tolist(), [p.term for p in run.history])
        self.assertEqual(table["Cumulative relevant"].tolist(), [17] * 6)
        self.assertEqual(table["Decision"].tolist(), ["Accepted"] * 3 + ["Rejected"] * 3)
        points = development(run)
        self.assertEqual(points.Iteration.tolist(), list(range(6)))
        self.assertEqual(points.Relevant.tolist(), [8, 8, 13, 16, 17, 17])
        self.assertEqual(points.Precision.tolist(), [8/24, 8/12, 13/18, 16/21, 16/21, 16/21])

    def test_inspection_and_changed_parameters_do_not_run_automatically(self):
        app = self.app
        app.button[0].click().run()
        original, _ = app.session_state["demo"]
        app.selectbox[0].select(1).run()
        self.assert_ok()
        self.assertIn('class="add">telecommuting', self.html())
        self.assertIn("83.3%", self.html())
        app.selectbox[1].select(0).run()
        self.assert_ok()
        self.assertIn("digital", app.dataframe[1].value.Term.tolist())
        self.assertIn("telecommuting", app.dataframe[2].value.Term.tolist())
        limit = next(s for s in app.number_input if s.label == "Maximum iterations")
        limit.set_value(1).run()
        self.assertEqual(app.session_state["demo"][0].started_at, original.started_at)
        app.button[0].click().run()
        self.assert_ok()
        run, _ = app.session_state["demo"]
        self.assertEqual(run.stop_reason, "max_iterations")
        self.assertEqual(len(run.history), 1)
        self.assertEqual(run.current_query.groups[0], ("remote work", "telework"))
        self.search.assert_not_called()
        self.llm.assert_not_called()

    def test_local_openai_uses_real_sdk_for_both_stages_and_never_uses_scopus(self):
        app = self.app
        app.checkbox[0].check().run()
        self.assertEqual([e.label for e in app.text_input], ["OpenAI API key"])
        self.assertEqual([b.label for b in app.button], ["Start optimization"])
        self.assertFalse(app.text_area(key="local_openai-question").disabled)
        app.button[0].click().run()
        self.assertIn("OpenAI API key", app.error[0].value)
        self.llm.assert_not_called()

        corpus = DemoCorpus(use_openai=True)
        self.assertFalse(corpus.records or corpus.alternatives)
        # Deliberately disagree with the offline label for demo-01.
        relevant = {r.title for r in corpus.publications[1:8] + corpus.publications[24:29]}
        titles, batches = [], []

        async def openai(client, request, **kwargs):
            self.assertEqual(request.headers["Authorization"], "Bearer synthetic-test-key")
            body = json.loads(request.content)
            self.assertTrue(body["text"]["format"]["strict"])
            payload = json.loads(body["input"])
            self.assertEqual(payload["research_question"], "How does telework affect staff?")
            if "candidates" in payload:
                batches.append(payload["candidates"])
                response = {"reviews": [
                    {"term": term, "suitable": term == "telecommuting",
                     "group_index": 0 if term == "telecommuting" else None,
                     "reasoning": "Model review."} for term in payload["candidates"]
                ]}
            else:
                self.assertEqual(set(payload), {"title", "abstract", "inclusion_criteria",
                                                "exclusion_criteria", "research_question"})
                self.assertEqual(payload["inclusion_criteria"], "Employees only")
                titles.append(payload["title"])
                response = {"relevant": payload["title"] in relevant, "reasoning": "Model decision."}
            return httpx2.Response(200, request=request, json={
                "id": "resp_mock", "object": "response", "status": "completed",
                "output": [{
                    "type": "message", "id": "msg_mock", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": json.dumps(response), "annotations": []}],
                }],
            })

        self.llm.side_effect = openai
        app.text_area(key="local_openai-question").set_value("How does telework affect staff?")
        app.text_area(key="local_openai-include").set_value("Employees only")
        app.text_input[0].set_value("synthetic-test-key")
        next(n for n in app.number_input if n.label == "Maximum iterations").set_value(2)
        app.button[0].click().run()
        self.assert_ok()
        run, rankings = app.session_state["local_openai"]
        self.assertTrue(run.local_openai)
        self.assertIn("Local data + OpenAI", self.html())
        self.assertIn("Local data + OpenAI", history_csv(run).decode())
        self.assertEqual(len(titles), 30)
        self.assertEqual(len(set(titles)), 30)
        self.assertEqual(len(batches), 1)
        self.assertIn("telecommuting", batches[0])
        self.assertFalse(run.records["demo-01"].classification.relevant)
        self.assertTrue(all(r.classification.reasoning == "Model decision." for r in run.records.values()))
        self.assertEqual([p.term for p in run.history if p.accepted], ["digital", "telecommuting"])
        self.assertEqual(run.history[1].candidate_reasoning, "Model review.")
        self.assertEqual(run.history[1].difference.source, "local")
        self.assertTrue(rankings)
        self.assertFalse((self.work / ".scopus-cache").exists())
        self.assertNotIn("synthetic-test-key", run.history_path.read_text())
        app.selectbox[0].select(0).run()
        self.assertEqual(self.llm.call_count, 31)
        app.checkbox[0].uncheck().run()
        self.assertNotIn("demo", app.session_state)
        app.button[0].click().run()
        self.assertTrue(app.session_state["demo"][0].records["demo-01"].classification.relevant)
        self.search.assert_not_called()

    def test_local_openai_starts_fresh_only_on_explicit_run_and_respects_budget(self):
        app = self.app
        app.checkbox[0].check().run()
        os.environ["OPENAI_API_KEY"] = "mock-env-key"
        next(n for n in app.number_input if n.label == "Screening budget").set_value(1).run()
        self.llm.assert_not_called()

        async def denied(client, request, **kwargs):
            self.assertEqual(request.headers["Authorization"], "Bearer mock-env-key")
            return httpx2.Response(401, request=request, json={"error": {"message": "Denied"}})

        self.llm.side_effect = denied
        for attempts in (1, 2):
            app.button[0].click().run()
            self.assert_ok()
            run, _ = app.session_state["local_openai"]
            self.assertEqual(self.llm.call_count, attempts)
            self.assertEqual(run.records["demo-01"].status, "failed")
            self.assertIsNone(run.records["demo-01"].classification)
            self.assertTrue(app.warning)
        self.search.assert_not_called()

    def test_invalid_query_empty_results_and_no_credentials(self):
        app = self.app
        app.text_area(key="demo-query").set_value("invalid AND").run()
        self.assert_ok()
        self.assertNotIn("demo", app.session_state)
        app.button[0].click().run()
        self.assertIn("valid Boolean", app.error[0].value)
        app.text_area(key="demo-query").set_value("absentterm").run()
        app.button[0].click().run()
        self.assert_ok()
        run, _ = app.session_state["demo"]
        self.assertEqual(run.stop_reason, "no_classified_records")
        self.assertEqual(len(run.history), 0)
        self.assertIn("absentterm", history_csv(run).decode())
        app.toggle[0].set_value(False).run()
        app.button[0].click().run()
        self.assertIn("API keys", app.error[0].value)
        self.search.assert_not_called()
        self.llm.assert_not_called()

    def test_scopus_check_without_openai_distinguishes_authentication_and_view_access(self):
        app = self.app
        app.toggle[0].set_value(False).run()
        app.text_input[1].set_value("test-scopus-key")
        views = []
        statuses = iter([401, 200, 403, 200, 200, 401])

        def respond(client, request, **kwargs):
            views.append(request.url.params["view"])
            self.assertEqual(request.headers["X-ELS-APIKey"], "test-scopus-key")
            self.assertNotIn("test-scopus-key", str(request.url))
            code = next(statuses)
            if code != 200:
                return httpx.Response(code, request=request, json={"error": "test-scopus-key"})
            self.assertEqual(request.url.params["count"], "1")
            self.assertEqual(request.url.params["query"], "TITLE-ABS-KEY(education)")
            return httpx.Response(200, request=request, json={"search-results": {"opensearch:totalResults": "1"}})

        self.search.side_effect = respond
        app.button[1].click().run()
        self.assertIn("STANDARD returned HTTP 401", app.error[0].value)
        self.assertIn("Authentication failed", app.error[0].value)
        self.assertNotIn("test-scopus-key", app.error[0].value)
        app.button[1].click().run()
        self.assertIn("STANDARD succeeded", app.error[0].value)
        self.assertIn("COMPLETE returned HTTP 403", app.error[0].value)
        app.button[1].click().run()
        self.assertIn("both succeeded", app.success[0].value)
        self.assertEqual(views, ["STANDARD", "STANDARD", "COMPLETE", "STANDARD", "COMPLETE"])
        self.assertFalse((self.work / ".scopus-cache").exists())
        app.text_input[0].set_value("fake-openai")
        app.button[0].click().run()
        self.assertIn("COMPLETE returned HTTP 401", app.error[0].value)
        self.assertNotIn("STANDARD succeeded", app.error[0].value)
        self.llm.assert_not_called()

    def test_live_masks_and_scopes_keys_without_persisting_them(self):
        app = self.app
        app.toggle[0].set_value(False).run()
        self.assertEqual([e.label for e in app.text_input], ["OpenAI API key", "Scopus API key"])
        self.assertTrue(all(e.proto.type == e.proto.PASSWORD for e in app.text_input))
        app.text_area(key="live-question").set_value("Does telework improve wellbeing?")
        app.text_area(key="live-query").set_value("telework")
        app.text_area(key="live-include").set_value("employees")
        app.text_input[0].set_value("mock-openai-secret")
        app.text_input[1].set_value("mock-scopus-secret")

        def scopus(client, request, **kwargs):
            self.assertEqual(request.headers["X-ELS-APIKey"], "mock-scopus-secret")
            return httpx.Response(200, request=request, json={"search-results": {
                "opensearch:totalResults": "1", "entry": [{
                    "eid": "pub1", "dc:title": "Telework study", "dc:description": "Workplace evidence."
                }],
            }})

        async def openai(client, request, **kwargs):
            self.assertEqual(request.headers["Authorization"], "Bearer mock-openai-secret")
            self.assertEqual(json.loads(json.loads(request.content)["input"])["inclusion_criteria"],
                             "employees")
            answer = json.dumps({"relevant": True, "reasoning": "A study of employees."})
            return httpx2.Response(200, request=request, json={
                "id": "resp_mock", "object": "response", "status": "completed",
                "output": [{
                    "type": "message", "id": "msg_mock", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": answer, "annotations": []}],
                }],
            })

        self.search.side_effect = scopus
        self.llm.side_effect = openai
        app.button[0].click().run()
        self.assert_ok()
        self.search.assert_called_once()
        self.llm.assert_called_once()
        result, _ = app.session_state["live"]
        self.assertFalse(result.demo)
        self.assertEqual(result.evaluations[0].precision, 1)
        self.assertEqual(os.environ["OPENAI_API_KEY"], "")
        self.assertEqual(os.environ["SCOPUS_API_KEY"], "")
        stored = [file.read_text() for file in self.work.rglob("*.json")]
        for text in [*stored, self.html(), result.model_dump_json(), history_csv(result).decode()]:
            self.assertNotIn("mock-openai-secret", text)
            self.assertNotIn("mock-scopus-secret", text)
