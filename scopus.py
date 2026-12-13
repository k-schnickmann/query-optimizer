"""Scopus Search API sampling, normalization and local JSON persistence."""

import hashlib
import json
import os
import re
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx
from pydantic import BaseModel, Field

from query import BooleanQuery, parse_query, serialize_query

SEARCH_URL = "https://api.elsevier.com/content/search/scopus"
PAGE_SIZE = 25  # Scopus COMPLETE view
MAX_SAMPLE = 5000  # Offset pagination limit


class Publication(BaseModel):
    eid: str | None
    title: str | None
    abstract: str | None
    keywords: list[str]
    year: int | None


class SearchResult(BaseModel):
    query: str
    sample_size: int
    retrieved_at: datetime
    total_results: int = Field(ge=0)
    records: list[Publication]


def _text(value: object) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    return None


def _keywords(value: object) -> list[str]:
    if isinstance(value, list):
        return [word for item in value for word in _keywords(item)]
    if isinstance(value, dict):
        value = value.get("$")
    return [word.strip() for word in (_text(value) or "").split("|") if word.strip()]


def normalize_record(entry: dict[str, Any]) -> Publication:
    """Map one COMPLETE entry. Unavailable metadata stays null or an empty list."""
    date = _text(entry.get("prism:coverDate")) or _text(entry.get("prism:coverDisplayDate"))
    year = re.search(r"\b\d{4}\b", date or "")
    return Publication(
        eid=_text(entry.get("eid")),
        title=_text(entry.get("dc:title")),
        abstract=_text(entry.get("dc:description")),
        keywords=_keywords(entry.get("authkeywords")),
        year=int(year.group()) if year else None,
    )


def _search_page(
    client: httpx.Client, api_key: str, query: str, view: str, start: int, count: int
) -> httpx.Response:
    response = client.get(
        SEARCH_URL,
        headers={"X-ELS-APIKey": api_key, "Accept": "application/json"},
        params={"query": query, "view": view, "start": start, "count": count},
    )
    response.raise_for_status()
    return response


def check_scopus_access(api_key: str) -> None:
    """Test both views in order without caching results or sending the user's query."""
    with httpx.Client(timeout=15) as client:
        for view in ("STANDARD", "COMPLETE"):
            response = _search_page(client, api_key.strip(), "TITLE-ABS-KEY(education)", view, 0, 1)
            data = response.json()
            if not isinstance(data, dict) or not isinstance(data.get("search-results"), dict):
                raise ValueError("Unexpected Scopus response")


def scopus_error_message(exc: httpx.HTTPStatusError, *, checking: bool = False) -> str:
    """Explain a failure without echoing credentials, query text or raw provider errors."""
    status = exc.response.status_code
    view = exc.request.url.params.get("view")
    prefix = "STANDARD succeeded. " if checking and view == "COMPLETE" else ""
    label = view if view in ("STANDARD", "COMPLETE") else "search"
    prefix += f"Scopus {label} returned HTTP {status}. "
    if "text/html" in exc.response.headers.get("content-type", ""):
        return prefix + ("The response was an HTML page. Check whether a university login "
                         "or VPN proxy is intercepting the request.")
    if status in (401, 403) and checking and view == "COMPLETE":
        return prefix + ("The same key worked for basic searches. Ask your library or Elsevier "
                         "to verify COMPLETE access for your current network.")
    if status == 401:
        return prefix + ("Authentication failed. Copy the API key from the Elsevier Developer "
                         "Portal into the Scopus field, without quotes or a Bearer prefix.")
    if status == 403:
        return prefix + ("Access was denied. Check whether your university routes Scopus API "
                         "traffic through its VPN and permits this view.")
    if status == 429:
        return prefix + "Check the Scopus API quota and retry later."
    return prefix + "Check the search syntax and Scopus service availability."


def _fetch_sample(
    client: httpx.Client, api_key: str, query: str, sample_size: int
) -> tuple[SearchResult, list[dict[str, Any]]]:
    records: list[Publication] = []
    pages: list[dict[str, Any]] = []
    total = 0
    target = sample_size
    while len(records) < target:
        count = min(PAGE_SIZE, target - len(records))
        response = _search_page(client, api_key, query, "COMPLETE", len(records), count)
        payload = response.json()
        try:
            page = payload["search-results"]
            page_total = int(page["opensearch:totalResults"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid Scopus search response or missing total") from exc
        if not pages:
            total = page_total
            target = min(sample_size, total)
        elif page_total != total:
            raise ValueError("Scopus match count changed during pagination. Retry the search.")
        pages.append(payload)
        if total == 0:
            break  # Scopus can return an error placeholder in entry for zero matches.
        entries = page.get("entry")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Scopus returned an incomplete sample")
        for entry in entries[: min(count, target - len(records))]:
            if not isinstance(entry, dict) or "error" in entry or not entry:
                raise ValueError("Invalid publication in Scopus response")
            records.append(normalize_record(entry))

    return SearchResult(
        query=query,
        sample_size=sample_size,
        retrieved_at=datetime.now(timezone.utc),
        total_results=total,
        records=records,
    ), pages


def _write_cache(path: Path, result: SearchResult, pages: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"result": result.model_dump(mode="json"), "pages": pages}
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
        temporary.replace(path)


def search_scopus(
    query: BooleanQuery | str,
    sample_size: int = 100,
    *,
    exclude_query: BooleanQuery | None = None,
    cache_dir: Path = Path(".scopus-cache"),
    refresh: bool = False,
    client: httpx.Client | None = None,
) -> SearchResult:
    """Sample a query or the difference between two complete Boolean queries."""
    if type(sample_size) is not int or not 1 <= sample_size <= MAX_SAMPLE:
        raise ValueError(f"sample_size must be an integer from 1 to {MAX_SAMPLE}")
    syntax = serialize_query(parse_query(query) if isinstance(query, str) else query)
    if exclude_query is not None:
        syntax = f"({syntax}) AND NOT ({serialize_query(exclude_query)})"
    key = hashlib.sha256(f"v1:COMPLETE:{sample_size}:{syntax}".encode()).hexdigest()
    path = cache_dir / f"{key}.json"
    if not refresh and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return SearchResult.model_validate(data["result"])

    supplied_key = client.headers.get("X-ELS-APIKey") if client is not None else None
    api_key = (supplied_key or os.environ.get("SCOPUS_API_KEY", "")).strip()
    if not api_key:
        raise ValueError("Set SCOPUS_API_KEY to run an uncached Scopus search")
    with nullcontext(client) if client is not None else httpx.Client(timeout=30) as http:
        result, pages = _fetch_sample(http, api_key, syntax, sample_size)
    _write_cache(path, result, pages)
    return result
