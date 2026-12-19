# InsightForge AI development notes

Historical record of intermediate tests and configurations. For current setup, see the [project README](../README.md).

## Report sharing

This single-user application has no full user authentication or report ownership
authorization. Anyone with access to the issuance endpoint can create a token
for a completed report. Keep that endpoint and the existing report, evidence
and export routes private. Do not expose the whole API as a public sharing service.

Use `POST /reports/{run_id}/share` to get a token and its lifetime in seconds
(`expires_in`, seven days). Send the token only in the `Authorization: Bearer <token>`
header of `GET /shared/reports` over HTTPS. Anyone holding it can read that
report until expiry if it remains available and complete. Keep tokens out of URLs
and logs, including proxy logs.

## Latest Planner → Researcher validation — 28 November 2026

**Passed** in one bounded live execution, without a Groq retry:
`0d538851-47e6-46e9-ba7d-9959ae2d3833`.

- Planner generated four valid tasks and four TODOs.
- All four specialists completed through DeepAgents delegation.
- PDF specialist finished after one search. Its installed middleware now permits
  at most two searches per invocation, then lets the agent finish normally;
  a specialist-level recursion limit of 12 bounds continued model looping.
- Final status: `RESEARCH_COMPLETED`; failed tasks: zero; completed TODOs: four.
- All 28 exact references resolved: 1 SQL, 5 web, 8 PDF and 14 entity graphs.
  All 14 original references remain in the final state for downstream consumers.
- PostgreSQL run/task statuses and persisted results were read back. Entity
  graph index points were also retrieved by exact IDs from Qdrant successfully.
- All 37 offline regression tests passed (237.79 seconds), including the original
  35 tests plus PDF budget/reset and cancellation tests. The partial-failure test
  also verifies that successful TODOs complete while unsuccessful ones remain pending.

Cancellation persistence check `2b51f224-4517-44cf-954d-cad71c6799cc` also passed,
without model calls. Cancelling the actual Researcher coroutine marked the run
and unfinished task rows failed, retained a completed task's data, and prevented
late status writes from reopening failed tasks. Cleanup uses one PostgreSQL
transaction. CLI SIGTERM handling routes termination through asyncio cancellation.

Commands executed in the existing WSL environment:

```bash
HF_HUB_OFFLINE=1 uv run python -m pytest test_research_handoff.py test_entity_store.py test_contradiction_detector.py -q
HF_HUB_OFFLINE=1 uv run python test_research_handoff.py --compiled
```

Only confirmed failures were changed in this follow-up:

| Existing file | Change |
| --- | --- |
| `agent.py` | PDF search middleware limit, stopping instructions and specialist recursion limit. |
| `workflow.py` | TODO completion updates, cancellation cleanup and CLI SIGTERM handling. |
| `research_store.py` | Atomic interruption cleanup and guards against late terminal-status overwrites. |
| `test_research_handoff.py` | Search-limit/cancellation regressions; actual PostgreSQL cancellation test; bounded compiled validation and TODO/reference assertions. |
| `README.md` | Actual verification results and limitations. |

No Synthesis, Writer, Fact Checker, frontend, service interfaces, package versions
or schemas were changed. Existing deterministic handoff and async orchestration
remain in place. No new source files were added.

Limitations: SIGKILL, power loss, unavailable PostgreSQL, or forcibly terminating
the WSL host cannot guarantee cleanup because Python cannot run its handler.
Earlier interrupted validation records were not rewritten. The two-search budget
limits cost rather than guaranteeing exhaustive PDF coverage. This run covered
all 14 entity inputs, but extraction coverage can vary in future runs; the existing
coverage warnings and original-source retention remain necessary. Failed TODOs
stay pending because their existing schema has no failed status; task results and
PostgreSQL contain the failure details. Other API-dependent standalone test scripts
were not launched in addition to this single compiled live run.

## Researcher verification — 28 November 2026

The Researcher uses DeepAgents delegation. Exact source IDs are collected from
successful specialist tool results, then checked against persistent storage.
Independent SQL, web and PDF tasks run concurrently; entity extraction follows.
Only references and task metadata enter LangGraph state.

The standalone integrated run `87500772-addd-4f6a-93ea-1b46c813d475` finished as
`RESEARCH_COMPLETED`: four tasks completed, none failed. PostgreSQL records and
all 27 returned evidence references were read back successfully. Entity extraction
required one retry after a Groq `tool_use_failed` response.

### Entity extraction coverage limitation

That run returned 16 original sources (4 SQL, 4 web, 8 PDF) and 11 entity graphs.
A completed entity task means it returned validated persisted graphs; it does
**not** establish that every input received a graph or that extraction was exhaustive.
The successful attempt produced graphs for 4 SQL, 4 web and 3 PDF sources.

These five PDF sources had no graph in the successful task's returned references:

| Source ID | Saved source / section | Extraction outcome |
| --- | --- | --- |
| `11a0d5dbac58495c` | Northbridge annual report 2025 — Institutional overview | Undetermined |
| `bdc2d092b76cc2dd` | SCUF annual report 2025 — Institutional overview | Undetermined |
| `cbb1d51352625913` | SCUF student experience survey 2026 — Implications | Undetermined |
| `cee0311b2e25d81d` | Fictional university AI strategy 2026 — Student experience | Undetermined |
| `682d90619898d42c` | SCUF annual report 2025 — Annual Report 2025 | Undetermined |

The persisted task records do not retain per-input extraction outcomes, so they
cannot distinguish skipped inputs, tool failures, or inputs with no extractable
entities. Absence of a graph is not proof of any of those outcomes. Evidence
written by a failed attempt is not silently merged into the successful retry.
The workflow now records an explicit coverage warning when returned graphs do
not cover all assigned input IDs; this does not retrospectively classify the run above.

**All 16 original validated sources remain available for future Synthesis**, including
the five listed above. The Researcher aggregates successful SQL/web/PDF references
alongside graph references; entity extraction does not replace or filter them.
PostgreSQL also retains these original references in tasks T1–T3. Synthesis can
retrieve their full persisted evidence with `read_source(source_id)` independently
of entity graphs. Synthesis itself is not implemented by this change.

### Run in WSL Ubuntu

From the existing project directory:

```bash
uv run python workflow.py
uv run python test_research_handoff.py --verify-run 87500772-addd-4f6a-93ea-1b46c813d475
uv run python test_research_handoff.py --compiled
uv run python -m pytest test_research_handoff.py test_entity_store.py test_contradiction_detector.py -q
```

Run live Qdrant checks one process at a time. The local Qdrant client is shared
within a process; separate processes cannot open the same storage concurrently.
Do not close the shared client until all research tasks have finished.
No frontend, package versions, database schemas or collections were changed.

### Earlier validation results (before the follow-up fixes above)

- Focused regression suite: **35 passed** (final rerun, 202.52 seconds).
  A timing-dependent concurrency test was corrected to use an explicit event.
- Standalone Researcher: **passed**, four completed tasks, 27 validated sources.
  PostgreSQL read-back confirmed `RESEARCH_COMPLETED` and all four task statuses.
- Compiled Planner → Researcher run `6e20098e-53bf-43a0-a80c-27634de080ab`:
  **incomplete**, not a passing end-to-end result. Planner produced four valid
  tasks and TODOs; SQL and web completed. Document Reader repeatedly searched
  similar queries without finishing. The test was interrupted to bound API use;
  entity extraction did not start.
- Installed DeepAgents gives compiled specialists their own configuration, so
  the executor's recursion limit does not bound specialist execution. A focused
  specialist stopping-limit fix remains for a later session; no refactor was made.
- Interruption left that compiled test's database run at `RESEARCHING`, T1/T2
  `completed`, T3 `in_progress`, and T4 `pending`. Approval to mark the interrupted
  records as failed was declined, so those records were left unchanged. The live
  process has stopped; these statuses do not mean it is still executing.
- Three consecutive PDF-only handoffs were **not rerun on this final revision**.
  No claim of intermittent-failure elimination or complete compiled-flow readiness
  is made. Groq tool-call failures may still require the existing bounded retries.

### Existing files changed

| File | Targeted change |
| --- | --- |
| `workflow.py` | Task-attempt-scoped tool-result ID collection, continued storage validation, explicit indexing/coverage warnings and retry reasons; existing orchestration retained. |
| `deep_agent.py` | Removed executor output-formatting schema; aligned Planner source choices and entity dependency rules. |
| `agent.py` | Aligned specialist final-response instructions with tool-based evidence collection. |
| `entity_tools.py` | Bounded entity-agent input to 6,000 characters with a truncation flag; fixed URL lookup in resolver metadata. |
| `source_resolver.py` | Added original-source provenance to graph metadata and evidence-path containment checking. |
| `test_research_handoff.py` | Updated async tests; covered exact IDs, cache, concurrency, retries, validation and lifecycle statuses; added explicit compiled/run verification modes. |
| `test_entity_store.py` | Updated resolver fixture and tested mixed SQL/web/PDF persistence and bounded content. |
| `README.md` | Recorded verification outcomes, coverage limits and remaining work. |

No new source files or dependencies were introduced. Existing shared-client
ownership in `entity_store.py` and `document_tools.py` was reused, not redesigned.

## Source credibility assessment — 3 December 2026

`credibility.py` is a small, standard-library-only web-source rubric:

`score = 0.60 × domain_authority + 0.25 × publication_recency + 0.15 × author_availability`

| Domain class | Authority component |
| --- | ---: |
| Government (`.gov`, `.gov.au`) | 1.00 |
| Academic (`.edu`, `.edu.au`, `.ac.uk`) | 0.90 |
| Configured research organizations | 0.85 |
| Configured news organizations | 0.75 |
| Commercial (`.com`, `.com.au`) | 0.40 |
| Unknown domain | 0.20 |
| Invalid/missing URL | 0.00 |

These are editable policy choices, not measured authority. `DOMAIN_RULES` lists
the default research/news domains. Pass `domain_rules={"lab.example": "research"}`
to `assess_credibility` to extend or override them. Exact hosts and subdomains are
matched at dot boundaries; the longest match wins. A deceptive suffix such as
`gov.au.evil.example` does not receive government credit.

Recency is `0.5 ** (age_days / 730)`: full credit on publication day and half
credit after 730 days. Missing, invalid, incomplete year-only, or future dates
receive zero recency credit. Explicit ISO dates/timestamps and RFC news dates are
supported. The assessment uses a recorded UTC date, or the caller's `as_of` date.
It never uses `retrieved_at` as publication date. An explicit non-placeholder
author/byline receives 1.0; missing, invalid or anonymous authors receive zero.
Missing components are not reweighted. Final scores are rounded to six decimals
and stay between zero and one.

Examples:

| Source metadata | Score |
| --- | ---: |
| Government, published today, named byline | 1.000 |
| Academic, published today, named byline | 0.940 |
| Government, published 730 days ago, named byline | 0.875 |
| Government, no publication date or author | 0.600 |
| Unknown domain, no publication date or author | 0.120 |

`web_tools.py` now requests optional date metadata on the existing Tavily calls,
retains search metadata by URL, and uses available extract fields first. It saves
`published_date`, `author`, `metadata_provenance`, `credibility_score`, and
`credibility_breakdown`, alongside the unchanged source ID, URL, title, body and
retrieval timestamp. Missing dates/authors remain null. No metadata is inferred
from prose, title years, URL years or retrieval timestamps. Tool response keys and
cached source references are unchanged; cache hits do not rewrite evidence.

Tavily's `published_date` can be an estimate of publication **or last update**;
the saved provenance explicitly labels that ambiguity. A recent update can
overstate original publication recency. Author data is used only when actually
returned; the provider does not guarantee it. See the
[Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search)
and [Extract](https://docs.tavily.com/documentation/api-reference/endpoint/extract)
date-field documentation.

The source resolver already passes web metadata through; only an explanatory
comment was added there. Existing Synthesis primary selection consumes the score
without logic changes. Database/PDF scores remain unknown when absent. This is
not claim confidence, fact checking, evidence ranking, or proof of author expertise.
Default domain classifications are intentionally incomplete and should be reviewed
for your research domain. No LLM calls or new dependencies are introduced.

### Explicit backfill (WSL, from the project directory)

```bash
# Preview existing files; no files or backups are written.
uv run python backfill_credibility.py --dry-run --as-of 2026-12-03

# Apply only when intended; creates an original .json.bak before atomic replacement.
uv run python backfill_credibility.py --apply --as-of 2026-12-03

# Verify a repeat proposes no changes and reports no errors.
uv run python backfill_credibility.py --dry-run --as-of 2026-12-03

# Pure tests load no embeddings, Qdrant or LLM clients.
uv run python -m pytest tests/test_credibility.py -q
uv run python -m pytest tests/test_credibility_integration.py tests/test_evidence_processing.py -q
```

`--directory PATH` supports a copied/test evidence folder. Default mode is dry-run.
Only web JSON files are inspected; no Researcher pipeline, network requests or
models are invoked. Original IDs, content and all other metadata are preserved.
The first backup is retained and never overwritten. Invalid records and symlinks
are reported, not modified; the CLI exits nonzero when errors occur. Repeating
with the same assessment date is byte-idempotent. Without `--as-of`, existing
assessment dates are reused so daily reruns do not silently change scores; use
an explicit date to refresh recency. Stop concurrent evidence editing during an
apply run; this utility is not a multi-process database transaction.

The real-store preview found **220 files eligible for backfill, zero errors**.
No existing evidence was modified during implementation. Applying and repeating
the backfill were tested only on temporary fixtures.

Validation: **40 pure tests passed in 4.49 seconds**, and **44 offline integration
and regression tests passed in 313.97 seconds** (ingestion, resolver metadata,
primary selection, Researcher handoff and Synthesis Reduce). The latter imports
the existing ML stack, but mocks provider/storage calls and downloads no models.
No live LLM or Tavily calls were made.

### Synthesis completion and Writer context budget

The compiled workflow now ends at Synthesis. It resolves the current run's source
IDs, reuses Map/Reduce, and returns `evidence_bundle` and `synthesis_metadata` in
state. Writer and Fact Checker are not invoked. PostgreSQL records
`SYNTHESIZING`, then `SYNTHESIS_COMPLETED`, `SYNTHESIS_PARTIAL` or
`SYNTHESIS_FAILED`; original Researcher references remain in state and task storage.

Conflicts take precedence and produce LOW confidence. Otherwise, HIGH requires
two verified independent origins; MEDIUM requires credibility at least 0.75;
remaining evidence is LOW. URL variants, same-PDF chunks, repeated underlying IDs
and identical excerpts are merged; entity graphs never count as independent
evidence. Independence is conservative: metadata must explicitly contain
`independence_verified: true` and `independent_origin_id`. Existing evidence without
that provenance cannot obtain HIGH solely because it has different URLs.
Entity Extractor contradictions are also surfaced as potential source-level
conflicts, explicitly distinguished from exact claim matches. Section confidence
is the weakest evidence confidence. Sorting uses publication date, credibility,
then relevance, descending, with missing values last; retrieval dates are excluded.

`SYNTHESIS_TOKEN_BUDGET` defaults to 6000 and
`SYNTHESIS_CREDIBILITY_THRESHOLD` defaults to 0.75. The budget counts compact JSON
from `serialize_bundle()` using the existing tiktoken model encoding. It covers
the evidence bundle, not future Writer instructions or output tokens.

When over budget, one LCEL structured-output call to the existing LLM uses the
separate `BUNDLE_SUMMARIZATION_PROMPT` in `synthesis_prompt.py`. Only lower-priority,
non-conflicting claim text may be shortened. Original supporting excerpts,
source IDs, dates, scores, confidence, conflicts and ordering are validated as
unchanged; numerical values must be preserved. A bundle already within budget
makes no summarization call. The token audit records before/after counts and
changed items. If summarization fails validation or cannot save enough tokens,
complete non-conflicting items are omitted lowest-priority first, with their
references, claims and reasons logged. Conflicts are never omitted; an impossible
budget fails explicitly instead of truncating JSON or excerpts.

Because original excerpts remain intact, achievable compression can be limited.
Numeric checks do not prove semantic equivalence of non-numeric wording; the
prompt requires factual fidelity and preserved excerpts remain available for
review. No new model, dependency or storage architecture is introduced.
Reduce and summarization explicitly allow up to 16,384 completion tokens for
reasoning plus JSON; live validation exposed truncation at the provider's default
3,072 tokens. This output allowance is separate from the strict 6,000-token final
bundle limit, and does not change Map's model configuration.

```bash
# Offline regression tests (existing WSL environment).
uv run python -m pytest tests/test_synthesis_completion.py tests/test_synthesis_reduce.py tests/test_evidence_processing.py tests/test_credibility.py tests/test_credibility_integration.py tests/test_research_handoff.py -q

# Explicit live compiled validation; calls the configured providers and PostgreSQL.
PYTHONPATH=. uv run python tests/test_research_handoff.py --compiled
```

The live check validates TODO completion, original references, final bundle size
and PostgreSQL persistence, then saves `data/synthesis_validation_<run_id>.json`.

Validation on 2026-12-05: the compiled run
`d5ed15a3-cba6-4cf3-b2a5-0db7744dbc52` completed all four Researcher tasks and
retained 31 references (16 originals and 15 entity graphs). Map produced 38
claims, but Groq rejected Reduce with `json_validate_failed`. One Synthesis-only
retry reused those references without new research; it produced 31 claims, then
exhausted the provider's 3,072 completion-token default and encountered the same
JSON error. The explicit output allowance described above addresses the observed
truncation, but has not yet been verified live. PostgreSQL was independently
checked: `SYNTHESIS_FAILED`, with all four research tasks still `completed`.
No successful live final bundle or live bundle token counts are claimed for this
validation. Further live calls were stopped to bound costs. Credibility backfill
was previewed only; new web evidence already contains ingestion-time scores.

Final offline verification: **108 tests passed in 127.82 seconds** using the
regression command above. The mocked summarization fixture measures **116 → 109
tokens** with real tiktoken; excerpts and metadata remain unchanged. Tests also
cover under-budget calls making no summary request, malformed or altered output,
numeric sign/multiplicity changes, bounded fallback, protected conflicts,
confidence/ranking, and workflow success/failure status handling. These fixture
counts are not live research-bundle counts.
