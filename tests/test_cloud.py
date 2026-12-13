"""Public Streamlit entry point, isolated from live retrieval and shared caches."""

import os
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app import execute
from demo import DemoCorpus
from optimizer import OptimizationConfig
from query import parse_query

APP = Path(__file__).resolve().parents[1] / "demo_app.py"


class CloudTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(chdir(self.work))
        self.enterContext(patch.dict(os.environ, SCOPUS_API_KEY="unused", OPENAI_API_KEY="unused"))
        self.search = self.enterContext(patch("optimizer.search_scopus", side_effect=AssertionError))
        self.access = self.enterContext(patch("app.check_scopus_access", side_effect=AssertionError))
        self.llm = self.enterContext(patch("app.AsyncOpenAI", side_effect=AssertionError))

    def test_public_demo_waits_for_start_and_is_synthetic_only(self):
        app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.toggle)
        self.assertFalse(app.checkbox)
        self.assertFalse(app.text_input)
        self.assertEqual([area.disabled for area in app.text_area], [True, False, True, True])
        self.assertEqual([b.label for b in app.button], ["Start optimization"])
        self.assertNotIn("demo", app.session_state)
        next(n for n in app.number_input if n.label == "Maximum iterations").set_value(1).run()
        self.assertNotIn("demo", app.session_state)
        self.assertFalse(app.get("download_button"))
        app.button[0].click().run()
        self.assertFalse(app.exception)
        result, _ = app.session_state["demo"]
        self.assertTrue(result.demo)
        self.assertEqual(result.config.max_iterations, 1)
        self.assertFalse(result.local_openai)
        self.assertTrue(result.records)
        self.assertTrue(all(k.startswith("demo-") for k in result.records))
        self.assertEqual(result.history_path, Path("optimization.json"))
        self.assertFalse(list(self.work.rglob("*.json")))
        self.assertEqual(len(app.get("download_button")), 2)
        self.search.assert_not_called()
        self.access.assert_not_called()
        self.llm.assert_not_called()

    def test_execution_refuses_live_modes_and_keys(self):
        demo = DemoCorpus()
        for corpus, key, scopus in [
            (None, "", ""), (DemoCorpus(use_openai=True), "", ""),
            (demo, "key", ""), (demo, "", "key"),
        ]:
            with self.subTest(corpus=corpus, key=key, scopus=scopus):
                with self.assertRaisesRegex(ValueError, "offline synthetic"):
                    execute(parse_query(demo.query), demo.screening, OptimizationConfig(),
                            corpus, key, scopus, hosted=True)
