import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from query import parse_query
from scopus import SEARCH_URL, normalize_record, search_scopus


class MetadataTests(unittest.TestCase):
    def test_complete_record(self):
        record = normalize_record({
            "eid": "2-s2.0-123",
            "dc:title": "  A study  ",
            "dc:description": "Study abstract",
            "authkeywords": "AI | healthcare| | clinical trials",
            "prism:coverDate": "2025-03-01",
        })
        self.assertEqual(record.model_dump(), {
            "eid": "2-s2.0-123", "title": "A study", "abstract": "Study abstract",
            "keywords": ["AI", "healthcare", "clinical trials"], "year": 2025,
        })

    def test_missing_fields(self):
        self.assertEqual(normalize_record({}).model_dump(), {
            "eid": None, "title": None, "abstract": None, "keywords": [], "year": None,
        })
        record = normalize_record({
            "authkeywords": [{"$": "one"}, "two"], "prism:coverDisplayDate": "June 2021"
        })
        self.assertEqual(record.keywords, ["one", "two"])
        self.assertEqual(record.year, 2021)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.cache = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, SCOPUS_API_KEY="mock-secret"))
        self.requests = []
        self.total = 203
        self.client = self.enterContext(httpx.Client(transport=httpx.MockTransport(self.respond)))

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        params = request.url.params
        start, count = int(params["start"]), int(params["count"])
        entries = [
            {"eid": f"eid-{i}", "dc:title": f"Title {i}"}
            for i in range(start, min(start + count, self.total))
        ]
        return httpx.Response(200, json={"search-results": {
            "opensearch:totalResults": str(self.total),
            "entry": entries or [{"error": "Result set was empty"}],
        }})

    def search(self, query="AI", **kwargs):
        return search_scopus(query, cache_dir=self.cache, client=self.client, **kwargs)

    def test_default_sample_and_request(self):
        result = self.search(parse_query("(AI OR ML) AND research"))
        self.assertEqual(result.total_results, 203)
        self.assertEqual([r.eid for r in result.records], [f"eid-{i}" for i in range(100)])
        self.assertEqual([req.url.params["start"] for req in self.requests], ["0", "25", "50", "75"])
        for request in self.requests:
            self.assertEqual(request.method, "GET")
            self.assertEqual(str(request.url).split("?")[0], SEARCH_URL)
            self.assertEqual(request.headers["X-ELS-APIKey"], "mock-secret")
            self.assertNotIn("mock-secret", str(request.url))
            self.assertEqual(request.url.params["view"], "COMPLETE")
            self.assertEqual(request.url.params["count"], "25")
            self.assertEqual(request.url.params["query"],
                             "TITLE-ABS-KEY(AI OR ML) AND TITLE-ABS-KEY(research)")

    def test_small_total_and_partial_page(self):
        self.total = 29
        result = self.search(sample_size=41)
        self.assertEqual(len(result.records), 29)
        self.assertEqual(result.total_results, 29)
        self.assertEqual(self.requests[-1].url.params["count"], "4")

    def test_zero_matches(self):
        self.total = 0
        result = self.search()
        self.assertEqual(result.records, [])
        self.assertEqual(result.total_results, 0)
        self.assertEqual(len(self.requests), 1)

    def test_cached_sample_works_offline(self):
        result = self.search("(AI)", sample_size=3)
        cache_file, = self.cache.glob("*.json")
        content = cache_file.read_text()
        self.assertNotIn("mock-secret", content)
        data = json.loads(content)
        self.assertEqual(data["result"], result.model_dump(mode="json"))
        self.assertEqual(len(data["pages"][0]["search-results"]["entry"]), 3)
        del os.environ["SCOPUS_API_KEY"]
        self.assertEqual(self.search("AI", sample_size=3), result)
        with self.assertRaisesRegex(ValueError, "SCOPUS_API_KEY"):
            self.search("AI", sample_size=4)
        self.assertEqual(len(self.requests), 1)

    def test_separate_keys_and_refresh(self):
        self.search(sample_size=1)
        self.search(sample_size=2)
        self.search("ML", sample_size=2)
        self.search(sample_size=1, refresh=True)
        self.assertEqual(len(self.requests), 4)
        self.assertEqual(len(list(self.cache.glob("*.json"))), 3)

    def test_invalid_sample(self):
        for size in (0, -1, 5001, 2.5, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                self.search(sample_size=size)
        self.assertEqual(self.requests, [])

    def test_second_page_failure_is_not_cached(self):
        def fail_second(request):
            return self.respond(request) if not self.requests else httpx.Response(429)

        with httpx.Client(transport=httpx.MockTransport(fail_second)) as client:
            with self.assertRaises(httpx.HTTPStatusError):
                search_scopus("AI", client=client, cache_dir=self.cache)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_invalid_response_is_not_cached(self):
        for payload in ({}, {"search-results": {"opensearch:totalResults": "8", "entry": []}}):
            transport = httpx.MockTransport(lambda req: httpx.Response(200, json=payload))
            with httpx.Client(transport=transport) as client, self.assertRaises(ValueError):
                search_scopus("AI", cache_dir=self.cache, client=client)
        self.assertEqual(list(self.cache.iterdir()), [])
