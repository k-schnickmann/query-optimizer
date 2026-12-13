# QueryLens · Boolean search for Scopus

WP1 turns editable concept groups into a Scopus search and saves a sample with its full match count. WP2 screens those records against a research question and estimates precision for the sample. WP3 evaluates existing terms and WP4 discovers alternative terms for the same concepts. WP5 runs these steps in a loop and records the evidence for each proposed edit. WP6 presents the workflow in Streamlit.

## Public demo on Streamlit Community Cloud

Deploy **`demo_app.py`** from the repository root. In [Streamlit Community Cloud](https://share.streamlit.io/), select **Create app**, choose the GitHub repository and branch containing this file, set the main file path to `demo_app.py`, and deploy. Leave secrets empty. Share the resulting public app URL. See the [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

This entry point always uses the bundled synthetic papers, cached labels and local synonym decisions. It has no API controls and ignores API credentials. Visitors can edit the query (up to 500 characters), change optimization settings (up to five iterations) and download reports. Each run uses a temporary directory that is removed when the run finishes. Download results before leaving the session.

Preview it locally with `python -m streamlit run demo_app.py --server.address=127.0.0.1`. Run `python -m unittest tests.test_cloud -v` to check offline behavior.

## WP6 — Launch the full dashboard locally

After installing the requirements below, run the app from this directory.

```sh
source .venv/bin/activate
python -m streamlit run app.py --server.address=127.0.0.1
```

Open [QueryLens on localhost](http://127.0.0.1:8501). The address flag keeps the full dashboard on your computer. Keep API keys in local environment variables and out of Git. The project configuration disables Streamlit usage statistics.

### Offline walkthrough

The dashboard opens with a completed demo. It uses 36 synthetic publications and cached relevance decisions from `data/demo.json`, with local matching and a small set of reviewed synonyms. No API credentials, network requests or paid calls are required to run it after installation. A local hit count is shown in place of a Scopus count.

1. Select **Start optimization** to rerun the example. Change the Boolean query or expand **Advanced settings** to try another configuration. The demo question and criteria are fixed because the saved decisions apply to that question.
2. In **Optimization progress**, select a proposal to inspect the term, explanation, validation metrics and decision. With the default settings, the optimizer removes “digital” and adds “telecommuting” and “wellness”. The proposed addition “job strain” yields only one new relevant publication and is rejected.
3. Use **Term analysis** to compare earlier and later query versions. WP4 review decisions appear for versions considered for expansion. Other versions show local rankings without making an extra model call.
4. Open **Final report** for both queries, the decision history, charts, cumulative relevant publications and downloads. JSON contains the full WP5 run, including records and screening labels. CSV summarizes proposals and validation metrics. A run with no proposals exports a single summary row.

The default demo starts at 8 relevant papers out of 24 classified (33.3%) and finishes at 16 of 21 (76.2%). Across all 36 screened papers, 17 are relevant. The extra relevant paper came from a rejected expansion. Changes marked “pp” are percentage points. These are synthetic data for demonstrating the workflow.

### Local data + live OpenAI

Leave **Demo mode** on, check **Use live OpenAI**, and supply just the masked OpenAI key or set `OPENAI_API_KEY`. Select **Start optimization** to begin. The question, query, criteria and optimization settings are editable. The default example is tailored to the 36 synthetic publications in `data/demo.json`.

- All searches, including expansion differences and re-evaluations, use the local Boolean matcher. No Scopus credentials, network access to Scopus or VPN are needed.
- OpenAI screens matching titles and abstracts using your question and criteria. When expansion candidates qualify, OpenAI also reviews the top candidates and assigns groups. The bundled screening labels and synonym decisions are ignored. An API failure never substitutes an offline label.
- Each explicit start uses a fresh run cache under `.screening/local-openai/` and can incur OpenAI charges. The optimizer reuses decisions within the run. Inspecting results or editing settings does not start another run.
- **Term analysis** shows the candidate reasoning for reviewed query versions. **Final report → All OpenAI screening decisions** includes both positive and negative decisions. Results can vary with the model.

The same workflow is available in Python with `OPENAI_API_KEY` set.

```python
import asyncio
from demo import DemoCorpus
from optimizer import optimize_query

corpus = DemoCorpus(use_openai=True)
run = asyncio.run(optimize_query(corpus.query, corpus.screening, demo=corpus))
print(run.stop_reason, run.history_path)
```

### Live Scopus + OpenAI

Turn off **Demo mode**, set your question, query and optional criteria, then enter the OpenAI and Scopus keys in the masked fields or use `OPENAI_API_KEY` and `SCOPUS_API_KEY`. Typed keys are passed to clients for the run and are excluded from report files. Select **Start optimization** to authorize live requests. Uncached searches use the Scopus COMPLETE view. OpenAI receives screening text and term-review inputs as described below. Keep the local caches and downloaded publication data private.

Use **Check Scopus access** in live mode to troubleshoot an API key independently of your query. This requests one record for `TITLE-ABS-KEY(education)` in STANDARD and, if successful, COMPLETE. It uses up to two Scopus requests and no OpenAI calls. If STANDARD fails with 401, verify the key in the [Elsevier Developer Portal](https://dev.elsevier.com/). If only COMPLETE fails, ask your library to confirm API access from your VPN. The check does not cache search results.

Run `python -m unittest tests.test_interface -v` to exercise the dashboard and mocked live workflow with Streamlit AppTest.

## Setup and offline tests

Use Python 3.11 or later. From the project directory, create a virtual environment if needed and run the following commands.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use `httpx.MockTransport` and temporary cache directories. They need no credentials or network access.

## Try a search

For a live request set `SCOPUS_API_KEY` in your shell or IDE environment. The account and network must have access to Scopus Search's `COMPLETE` view. The following Python example works offline up to the call to `search_scopus`.

```python
from query import add_term, parse_query, remove_term, serialize_query
from scopus import search_scopus

original = parse_query(
    '("machine learning" OR AI) AND (education OR teaching) NOT "case report"'
)
edited = add_term(original, 0, "deep learning")
edited = remove_term(edited, 1, "teaching")
edited = add_term(edited, None, "editorial")
print(serialize_query(edited))

result = search_scopus(edited, sample_size=100)
print(result.total_results, "matches,", len(result.records), "sampled")
print(result.model_dump_json(indent=2))
```

The serialized query is

```text
TITLE-ABS-KEY("machine learning" OR AI OR "deep learning") AND TITLE-ABS-KEY(education) AND NOT TITLE-ABS-KEY("case report" OR editorial)
```

## Input and edits

- Pass an unfielded Boolean string to `parse_query` or directly to `search_scopus`. Use straight double quotes around multiword phrases. Operators are case-insensitive.
- Join alternatives with `OR`, required concepts with `AND`, and append exclusions with `NOT` or `AND NOT`. Parentheses make concept boundaries clear. Without them the [Scopus operator order](https://www.elsevier.support/scopus/answer/how-can-i-best-use-the-advanced-search) applies, with `OR` first, then `AND`, then `AND NOT`.
- The [search-query](https://pypi.org/project/search-query/0.15.0/) library parses the Boolean tree. The adapter masks terms before parsing so PubMed-specific rules cannot alter the terms. Scopus formatting and HTTP execution are local.
- The model supports only AND-linked groups of alternatives and individual excluded terms. Expressions such as `A OR (B AND C)`, compound exclusions such as `A NOT (B AND C)`, embedded double quotes, field codes and proximity syntax are outside this subset.
- Edit terms using a zero-based group index or `None` for exclusions. Pass literal text without surrounding quotes. Edits return a new query. Removing the last term of a required group raises `ValueError`.

## Sampling and JSON

`search_scopus` returns the first 100 matches by default in the order Scopus supplies. Choose 1–5,000 with `sample_size`. The client uses offset pagination with up to 25 records per request under [Elsevier's COMPLETE view limits](https://dev.elsevier.com/api_key_settings.html). The sample is not random.

The result includes the serialized query, requested sample size, UTC retrieval time, `total_results` and a list of `records`. Each record has `eid`, `title`, `abstract`, `keywords` (author keywords), and `year` (cover year). Missing values become JSON `null` or an empty keyword list.

Each file in `.scopus-cache/` contains the normalized `result` and raw response `pages`. Cache keys include query syntax, requested size, view and schema version. Cache hits work offline and do not expire. Use `refresh=True` to replace an entry after a successful fetch, or pass a different `cache_dir=Path("...")` to keep multiple snapshots. Keep the directory private because it contains queries and publication data.

Scopus HTTP errors propagate to the caller. A failed or incomplete search does not replace an existing cache entry. There are no automatic retries for Scopus.

## WP2 — Screen a WP1 sample

Set `OPENAI_API_KEY` in your environment for uncached screening. Run this example after the WP1 example above, using its `result`. In a notebook with an active event loop, use `await screen_publications(...)` directly.

```python
import asyncio
from screening import ScreeningConfig, screen_publications

config = ScreeningConfig(
    research_question="Does AI improve learning outcomes in higher education?",
    inclusion_criteria="Empirical studies measuring student learning.",
    exclusion_criteria="Reviews and studies of primary or secondary schools.",
)
report = asyncio.run(screen_publications(result.records, config, max_concurrency=5))
print(report.relevant_count, "relevant out of", report.classified_count, "classified")
print("Estimated precision", report.estimated_precision)
for row in report.records:
    print(row.eid, row.status, row.classification or row.error)
```

Only `research_question` is required. Each uncached request sends the question, optional criteria, title and abstract to the OpenAI Responses API with `store=False`. The default model is `gpt-5.4-nano`. Set `model` and `max_output_tokens` (default 256) on `ScreeningConfig` to change them. Choose a model supporting [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs). Up to five requests run concurrently by default.

| Status | Meaning | Included in estimated precision |
|---|---|---|
| `classified` | Valid `classification` with Boolean `relevant` and a short `reasoning` string | Yes |
| `insufficient_metadata` | Title or abstract is absent, blank or a recognized placeholder. No request is sent. | No |
| `failed` | API error, refusal, incomplete response or invalid output. The row contains an `error` and can be retried. | No |

Estimated precision is the number of relevant rows divided by successfully classified rows, including cached decisions. It is JSON `null` if no rows were classified. Repeated rows remain in input order and count individually, while identical inputs share a single request. This is a model-based estimate for the WP1 sample. Check a subset against human judgments before using it to guide search changes.

### Persistence and resuming

- Each successful classification is written immediately to `.screening/cache/`. The key covers EID, title, abstract, question, criteria, model, output limit and screening instructions. If EID is missing, the text identifies the publication. Concurrency does not affect the decision.
- Each completed run writes a timestamped JSON file to `.screening/runs/` with the configuration, instructions, original metadata, statuses, classifications and precision. Keep this data private. Use `output_dir=Path("...")` to choose another location.
- To resume, rerun with the same records, configuration and output directory. You can also load a report with `ScreeningReport.model_validate_json(path.read_bytes())` from `screening` and pass its `records` back to `screen_publications`. Only missing or invalid cache entries need new requests.

Run just the screening tests with `python -m unittest tests.test_screening -v`. They exercise the SDK's structured output parser against simulated HTTP responses.

## WP3 — Evaluate existing terms locally

Use the same structured WP1 query that retrieved the WP2 sample. In the examples above this is `edited`. Evaluation runs offline, leaves the original query intact and makes no removal decisions.

```python
from term_evaluation import evaluate_terms

ranking = evaluate_terms(edited, report.records)
print(ranking.to_string(index=False))
```

The pandas DataFrame contains one row per positive term in an OR group with at least two alternatives. The zero-based `group_index` identifies the term's location for WP1's `remove_term`. Terms used in multiple groups have separate rows. Negated terms constrain the local matches and never appear as candidates.

| Column | Meaning |
|---|---|
| `document_frequency` | Classified rows containing the term at least once |
| `relevant_document_frequency` | Relevant rows among those containing the term |
| `term_precision` | Relevant document frequency divided by document frequency |
| `unique_relevant_contribution` | Relevant rows that match the original query and stop matching after this one removal |
| `unique_irrelevant_contribution` | Irrelevant rows lost by the same removal |

The lowest precision comes first. Ties favor terms with fewer uniquely retrieved relevant rows. A term with no hits has undefined precision (`NaN`) and sorts last. Use `candidates_only=False` to see every positive term. A single-term concept has `removal_candidate=False`. Disabling its only term would leave the required concept unsatisfied for every baseline match.

Only WP2 rows with a successful classification count. Repeated occurrences within a record count once. Separate rows count independently, as in WP2. Frequency includes any labelled row containing the term, even if the full query misses it locally. Only baseline matches can be lost. For example, a relevant record containing both synonyms in `(AI OR "machine learning")` contributes to both frequencies and neither unique contribution. Recompute the table after each edit because individual losses can overlap.

### Local matching and Scopus

`matches_query(query, record)` checks the title, abstract and each author keyword separately. All required groups must match and any exclusion vetoes a match. Matching ignores case, uses whole-word boundaries and accepts varied whitespace within phrases. A phrase cannot span fields or separate keywords. Punctuation is literal. Within a word, `*` matches zero or more word characters and `?` matches one.

Local matching has no stemming, lemmatization or spelling expansion. Scopus can apply [lemmatization and different punctuation rules](https://www.elsevier.support/scopus/answer/search-tips-what-makes-a-scopus-search-complex), and WP1 only supplies the metadata returned for the sample. These counts estimate the effect on that sample. Verify proposed edits with a new search before drawing conclusions about the full result set.

Run `python -m unittest tests.test_term_evaluation -v` for the synthetic dataset and hand-checked counts.

## WP4 — Discover alternative search terms

Use the structured query and screening report from WP1 and WP2. The example prints only the candidates the model accepted. The full DataFrame retains rejected and unreviewed terms for inspection. No query edits are made.

```python
import asyncio
from candidate_discovery import discover_candidates

candidates = asyncio.run(discover_candidates(
    edited, report.records, report.config.research_question
))
accepted = candidates.loc[candidates["suitable"].fillna(False)]
print(accepted.to_string(index=False))
```

For offline analysis, call `rank_candidates(edited, report.records)` from `candidate_discovery`. It returns the same ranking without semantic review. Both functions accept `min_relevant_df` (default 3).

### How the ranking works

1. Keep the first successfully classified record for each known EID. Rows without an EID count independently.
2. Lowercase text, strip accents and remove English stopwords using scikit-learn. Extract unigrams, bigrams and trigrams separately from the title, abstract and each author keyword. A binary document matrix counts a candidate once per publication across all fields.
3. Exclude normalized query terms, including exclusions and terms matched by WP3's wildcard patterns. Keep candidates found in at least three relevant publications by default.
4. Calculate `precision` as `relevant_document_frequency` divided by the sum of relevant and irrelevant document frequencies. Sort by descending `score = precision * ln(1 + relevant_document_frequency)`, breaking ties alphabetically.

### Reviewing the top 20

One structured OpenAI request sends up to 20 candidate terms, the research question, numbered concept groups and exclusions. No publication records or screening justifications are sent. The default `model` is `gpt-5.4-nano`. An uncached review requires `OPENAI_API_KEY`. Successful batches are cached under `.screening/candidates/` by the exact request, model and instructions. An empty ranking requires no API call.

| `suitable` | `group_index` | `reasoning` |
|---|---|---|
| True | Zero-based WP1 concept group | Why this is alternative terminology for that concept |
| False | Missing | Why the term was rejected |
| Missing | Missing | Outside the review batch |

Every submitted term must receive exactly one decision. Refusals, incomplete reviews and invalid assignments raise an error and are not cached. The deterministic ranking remains accessible via `rank_candidates`.

Precision describes the screened sample. A high score alone does not establish synonymy or predict how many new papers an expansion would retrieve. Stopword removal can join words that were separated in the original text. Check the proposed wording and group before adding a term.

Run `python -m unittest tests.test_candidate_discovery -v` for the synthetic examples and mocked OpenAI review.

## WP5 — Optimize a query

Set `SCOPUS_API_KEY` and `OPENAI_API_KEY` for live searches and reviews. The optimizer starts from a Boolean string or a WP1 `BooleanQuery` and uses the existing WP1, WP2 and WP4 caches. A live run can make paid API requests.

```python
import asyncio
from optimizer import OptimizationConfig, optimize_query
from query import serialize_query
from screening import ScreeningConfig

run = asyncio.run(optimize_query(
    '(AI OR "machine learning") AND (education OR teaching) NOT editorial',
    ScreeningConfig(
        research_question="Does AI improve learning outcomes in higher education?",
        inclusion_criteria="Empirical studies measuring student learning.",
        exclusion_criteria="Reviews and studies of primary or secondary schools.",
    ),
    config=OptimizationConfig(max_iterations=5, max_screened_records=500),
))
for edit in run.history:
    print(edit.iteration, edit.operation, edit.term, edit.accepted, edit.justification)
print(serialize_query(run.current_query))
if run.evaluations:
    print("Final estimated precision", run.evaluations[-1].precision)
print(run.stop_reason, run.history_path)
```

### Parameters

Pass overrides to `OptimizationConfig`. Fractions use the range 0 to 1.

| Parameter | Default | Use |
|---|---:|---|
| `target_precision` | 0.50 | Below this, try reduction first. At or above it, try expansion first. |
| `min_marginal_precision` | 0.20 | Minimum precision in the expansion difference sample |
| `min_new_relevant` | 3 | Minimum relevant publications first discovered in this expansion |
| `min_relevant_retention` | 0.95 | Minimum share of all known relevant publications still matching after removal |
| `min_precision_gain` | 0.05 | Minimum absolute precision increase for a removal, in this case five percentage points |
| `max_iterations` | 5 | Each iteration can accept at most one edit |
| `max_screened_records` | 500 | Maximum distinct publications admitted to WP2 across the run |
| `max_consecutive_rejections` | 3 | Count rejected proposals, including fallbacks. An acceptance resets the count. |
| `expansion_sample_size` | 50 | Maximum records requested for a difference query |
| `sample_size` | 100 | WP1 sample size for the starting query and accepted queries |

### Decision rules

Each iteration tries the highest-ranked eligible candidate for the preferred operation. If that candidate fails or is unavailable, the optimizer tries the other operation unless a stop limit has been reached. Each attempted term is locked in its concept group for the rest of the run, preventing repeated proposals and direct reversals.

**Reduction.** WP3 ranks observed alternatives by lowest precision, then lowest unique relevant contribution. Unobserved and perfectly precise terms are skipped because removing them cannot eliminate a known false positive. The optimizer subtracts the locally verified relevant and irrelevant losses from the current classified sample. This avoids crediting an edit for records that already failed to match locally. It checks the proposed query against every known relevant record, including ones from rejected expansions. Both precision gain and known relevant retention must meet their thresholds.

**Expansion.** WP4 supplies the highest-scoring suitable alternative for an existing group. WP1 requests `(expanded query) AND NOT (current query)` with both queries fully fielded. The optimizer drops duplicate IDs and overlaps with the current sample. Previous classifications can contribute to marginal precision. Only first discoveries in this batch count toward `min_new_relevant`.

Given current and difference hit counts `H` and `D`, current precision `p` and marginal precision `m`, the estimated combined precision is `(H*p + D*m) / (H+D)`. Both marginal thresholds must pass. If the current estimate is below target, the combined estimate must equal or exceed the current estimate. Otherwise it must be strictly above target. An empty or entirely unclassified difference sample cannot pass.

**Re-evaluation.** After acceptance the updated full query is sampled again and the resulting precision guides the next iteration. It can differ from the prediction in the proposal. If validation used the last screening slot, the final evaluation uses the weighted estimate from the two disjoint samples and records `source="weighted"`.

### Budget and audit history

The optimizer identifies publications by EID, falling back to a hash of the title and abstract. It caps new WP2 batches before screening and reuses known labels. The budget counts each distinct admitted record once, including cached, failed and insufficient-metadata records. Only successful classifications contribute to precision. WP4 reviews terms separately and is skipped once the budget is exhausted.

The run stops on an iteration, screening or rejection limit, no classified sample, or no remaining candidate in either direction. A zero iteration or screening limit skips all requests. Each run checkpoints its settings, query versions, sample IDs, hit counts, cumulative records, proposals, metrics and reasons in `.optimization/<UTC timestamp>.json`. Pass `work_dir=Path("...")` to change the parent of the histories and caches. Keep these files private. Load a saved run with `OptimizationResult.model_validate_json(path.read_bytes())` from `optimizer`.

These estimates depend on Scopus ordering, local matching and model labels. Newly discovered relevant publications and known relevant retention are proxies. The total number of relevant papers is unknown, so the system cannot measure true recall.

Run `python -m unittest tests.test_optimizer -v` for offline end-to-end tests with synthetic Scopus pages and mocked OpenAI responses.
