# InsightForge AI

**Research with perspective**

InsightForge turns a research question into a cited report. Choose web pages, uploaded PDFs, prior reports or a university database, follow the work live, then open a citation to inspect its evidence. A watchlist can repeat a brief and surface material changes.

This capstone is a single-user application. The university dataset is synthetic. The research workflow sends selected content to hosted models. Use public or approved material.

[Demo](#project-demonstration) · [Setup](#local-setup) · [Architecture](#architecture) · [Walkthrough](#from-brief-to-exported-pdf) · [Context engineering](#context-engineering) · [Evaluation](#evaluation) · [Limitations](#known-limitations) · [Roadmap](#production-roadmap) · [Sample report](#generated-sample-report) · [Testing](#testing)

## 🎥 Project Demonstration

**Demo video:** [Watch or download the MP4](https://github.com/shahpujan/insightforge-agent/releases/download/v1.0.0/Insightforge_AI_Demo.mp4) from the [demo release](https://github.com/shahpujan/insightforge-agent/releases/tag/v1.0.0).

The demonstration follows two research briefs from submission through
live research execution to completed, evidence-backed reports.
A third scenario demonstrates how the Planner intelligently requests
clarification when a research brief is ambiguous.

## Architecture

[![InsightForge research pipeline and scheduled monitoring](docs/insightforge-workflow.svg)](docs/insightforge-workflow.svg)

<details>
<summary>View Mermaid source code</summary>

```text
flowchart TD
    UI[Next.js interface] -->|Brief and sources| API[FastAPI]
    API -->|BackgroundTasks| Start[Initialize LangGraph run]
    Scheduler[APScheduler] -->|Claim due topic| Start
    API <-->|Run status for SSE| DB[(PostgreSQL)]
    Start --> Input[NeMo input check]
    Input -->|Blocked or error| Halt[Stop without publication]
    Input -->|Allowed| Planner[DeepAgents Planner]
    Planner -->|Clarification required| Clarify[End run and ask user]
    Planner -->|Tasks and TODOs| Pool[Researcher executor]
    Pool -->|task| Web[Web search]
    Pool -->|task| PDF[Document Reader]
    Pool -->|task| SQL[University SQL]
    Pool --> Prior[Selected prior reports]
    Web & PDF & SQL & Prior --> Evidence[Collect authorized evidence IDs]
    Evidence -->|No usable evidence| Fail[Stop research]
    Evidence -->|If requested| Entities[Entity extraction]
    Evidence -->|Usable evidence| Synth[Map and Reduce]
    Entities --> Synth
    Synth --> Writer[Writer and grounding review]
    Writer --> Check[FactChecker]
    Check --> Output[NeMo output check]
    Output -->|Blocked or error| Reject[Withhold report]
    Output -->|Allowed| Save[Persist completed report]
    Save --> Viewer[Report viewer and exports]
    Save -->|First scheduled success| Base[Establish baseline]
    Save -->|Existing scheduled baseline| Diff[Diff Agent]
    Diff -->|Material change| Alert[Commit alert and advance baseline]
    Diff -->|No change| Next[Advance baseline without alert]
    Alert --> Feed[Alert feed and optional Slack]

    classDef teal fill:#E6F4F1,stroke:#087F75,color:#123B36
    classDef blue fill:#E8F0FE,stroke:#3367D6,color:#18365B
    classDef purple fill:#F0EAFE,stroke:#805AD5,color:#44337A
    classDef gold fill:#FFF3D9,stroke:#D69E2E,color:#744210
    classDef red fill:#FDE8E8,stroke:#E05252,color:#822727
    classDef green fill:#E4F4E8,stroke:#38A169,color:#22543D
    class UI,Viewer teal
    class API,Start,Save blue
    class Planner,Pool,Web,PDF,SQL,Prior,Entities,Synth,Writer,Check purple
    class DB,Evidence gold
    class Input,Output,Halt,Clarify,Fail,Reject red
    class Scheduler,Base,Diff,Next,Alert,Feed green
```

</details>

| Layer | Implementation and responsibility |
|---|---|
| Interface | Next.js, React and TypeScript. Brief entry, progress, report viewer, evidence drawer, downloads, shared view and watchlist. |
| API | [api.py](api.py) and [watchlist_api.py](watchlist_api.py). Creates a run, schedules background execution, streams status and serves persisted results. |
| Orchestration | [workflow.py](workflow.py) carries typed `ResearchState`. The API supplies the run ID. Standalone and scheduled executions can initialize their own runs. |
| Planning and delegation | [deep_agent.py](deep_agent.py) configures the Planner and the separate DeepAgents research executor. The Planner produces the task graph. The Researcher node dispatches independent work concurrently and the executor uses the `task` tool for specialist delegation. |
| Sources | Tavily for web research, Docling and hybrid Qdrant search for PDFs, selected completed reports and restricted PostgreSQL queries. [source_policy.py](source_policy.py) enforces allowed sources at execution time. |
| Synthesis and writing | [synthesis_agent.py](synthesis_agent.py) accounts for mapped claims and builds the evidence bundle. [writer_agent.py](writer_agent.py) checks citations, numerical support and semantic grounding before rendering Markdown. |
| Verification and safety | [fact_checker_agent.py](fact_checker_agent.py) checks a sample of claims against original sources. [guardrail_service.py](guardrail_service.py) applies NeMo input and output checks. Rejected output is withheld from publication and export. |
| Monitoring | [scheduler.py](scheduler.py), [watchlist_service.py](watchlist_service.py), [diff_agent.py](diff_agent.py) and [slack_service.py](slack_service.py) coordinate scheduled research, comparison and notifications. |

### Beyond the assignment — University Database Agent

I added the **University Database Agent** (`student_analytics_agent`) as an optional fourth research source alongside Web Search, Uploaded Documents and Prior Reports. It lets researchers compare internal university trends with published benchmarks and institutional plans. The capstone uses synthetic student data.

When a user selects **University Database**, the Planner can assign a `database` task. The Researcher delegates it to the specialist, which inspects the PostgreSQL schema, retrieves relevant SQL guidance and runs validated, read-only `SELECT` queries. It can analyse enrolments, withdrawals, academic results and course trends. Each saved query result receives a source ID so the report can cite internal evidence separately from web pages and PDFs.

For example, in the higher education evaluation, the database agent supplied internal enrolment and retention figures, Web Search provided Australian sector benchmarks, and the Document Reader retrieved initiatives from the uploaded AI strategy. Synthesis and Writer combined those findings into one report. For general research, users can leave University Database off.

See the [specialist registration](deep_agent.py), [SQL retrieval](student_analytics/sql_retriever.py) and [read-only query controls](student_analytics/sql_tools.py).

## Local setup

Use Ubuntu or WSL with Python 3.12, uv, Node.js 22, npm and PostgreSQL 14 or later. The commands below assume Bash in the repository root. Install PostgreSQL and its client locally or use a separate development database. PDF export uses WeasyPrint and requires its native text layout libraries.

```bash
# Ubuntu / WSL
sudo apt update
sudo apt install -y postgresql postgresql-client libpango-1.0-0 libpangoft2-1.0-0 fonts-dejavu-core
uv sync --frozen --python 3.12
(cd frontend && npm ci)
uv run python -m weasyprint --info
```

### Environment

Create a private `.env` in the project root. The example file contains a JWT placeholder. Add the remaining settings below. Keep an existing local configuration if you already have one.

```bash
cp -n .env.example .env
# Generate a private signing key and paste it into the local JWT_SECRET_KEY field.
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
```

```dotenv
GROQ_API_KEY=
GROQ_MODEL=openai/gpt-oss-120b
FACTCHECKER_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
TAVILY_API_KEY=
DB_HOST=localhost
DB_PORT=5432
DB_NAME=student_analytics
DB_USER=insightforge
DB_PASSWORD=
JWT_SECRET_KEY=
WATCHLIST_SCHEDULER_ENABLED=false
INSIGHTFORGE_SLACK_WEBHOOK=
LANGSMITH_TRACING=false
LANGSMITH_PROJECT=InsightForge-Capstone
LANGSMITH_API_KEY=
```

| Setting | When needed |
|---|---|
| `GROQ_API_KEY` | Live agents, guardrails and optional semantic evaluation. Obtain from [Groq](https://console.groq.com/keys). Ensure the account has model access and available spend. |
| `TAVILY_API_KEY` | Web search and extraction. Obtain from [Tavily](https://app.tavily.com/). |
| `DB_*` | Research runs, tasks, watchlist and university analytics. The password must match the PostgreSQL login. |
| `JWT_SECRET_KEY` | Seven-day read-only sharing. Use a strong random key of at least 32 bytes. |
| `INSIGHTFORGE_SLACK_WEBHOOK` | Optional incoming webhook URL, held only on the server. Enable Slack per topic. |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Optional tracing. Enable only for approved data because traces can contain prompts and source text. |
| `MAX_RESEARCH_TASKS` | Defaults to 6. Allowed range is 3–6. |
| `FACTCHECKER_EMBEDDING_MODEL` | Optional. Defaults to `sentence-transformers/all-MiniLM-L6-v2`. Restart the API after changing this setting. |

The frontend defaults to `http://localhost:8000`. To change that address, set `NEXT_PUBLIC_API_BASE_URL` in `frontend/.env.local`. Keep keys, passwords and webhooks out of all `NEXT_PUBLIC_*` settings. The local API permits the browser origin `http://localhost:3000`.

### PostgreSQL

For a fresh local installation, start PostgreSQL and create the development role and database once. Use the password prompt to set the value for `DB_PASSWORD`. Skip creation if you already have a configured database.

```bash
sudo service postgresql start
sudo -u postgres createuser --pwprompt insightforge
sudo -u postgres createdb --owner=insightforge student_analytics
psql -h localhost -U insightforge -d student_analytics -v ON_ERROR_STOP=1
```

In `psql`, create the core application tables before applying the watchlist migration. This bootstrap follows the local research store schema. Use an empty development database. The synthetic seed script should run only once.

```sql
CREATE SCHEMA IF NOT EXISTS insightforge;

CREATE TABLE IF NOT EXISTS insightforge.research_runs (
    run_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    research_brief text NOT NULL,
    status varchar NOT NULL DEFAULT 'PLANNING',
    needs_clarification boolean NOT NULL DEFAULT false,
    clarification_question text,
    created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS insightforge.research_tasks (
    run_id uuid NOT NULL REFERENCES insightforge.research_runs(run_id),
    task_id varchar NOT NULL,
    query text NOT NULL,
    content text NOT NULL,
    source_type varchar NOT NULL CHECK (source_type IN
        ('database','web_search','uploaded_pdf','memory','entity_extraction')),
    time_horizon varchar NOT NULL,
    priority integer NOT NULL CHECK (priority BETWEEN 1 AND 6),
    status varchar NOT NULL DEFAULT 'pending' CHECK (status IN
        ('pending','in_progress','completed','failed')),
    created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (run_id, task_id)
);
```

```text
\i student_analytics/sql/create_tables.sql
\i student_analytics/sql/insert_data.sql
\i student_analytics/sql/001_watchlist.sql
\dt insightforge.*
\q
```

The API uses `prior_report` as the source identifier. The store maps it to `memory` in the task table. For deployments beyond a local demo, provision the schema separately and restrict runtime privileges.

### Start the services

In terminal one, from the repository root:

```bash
uv run uvicorn api:app --host 127.0.0.1 --port 8000
```

In terminal two:

```bash
cd frontend
npm run dev
```

Open [InsightForge](http://localhost:3000), [API health](http://localhost:8000/health) or [Swagger](http://localhost:8000/docs). Use a single API worker with embedded Qdrant. Avoid auto-reload during research because restarting the process interrupts in-process background tasks.

PDF indexing uses local Qdrant storage under `data/qdrant_storage`. No independent Qdrant server is required for this configuration. First use can download Docling, dense embedding and sparse retrieval assets. Cache models ahead of an offline or restricted-source demo. FactChecker uses a separate in-memory collection, so its model can change without rebuilding the PDF index.

## From brief to exported PDF

1. Open **New brief** and enter “Compare AI adoption in UK hospitals. Identify three use cases, operational benefits and implementation challenges.” The form accepts up to 500 characters and shows an estimate before submission.
2. Select **Web Search** only. For a document comparison, add **Uploaded Documents** and drop in up to ten PDFs of at most 20 MB each. Check the upload status. For **Prior Reports**, select the completed reports to include. Enable **University Database** only for the supplied university analytics data.
3. Select **Run research**. FastAPI creates one PostgreSQL run and returns HTTP 202 with its ID. The progress page subscribes to the run’s SSE endpoint. The five stages and individual research tasks have separate progress indicators.
4. If the Planner requests clarification, the current execution ends. Edit the brief and resubmit as a new run with the retained selections. A blocked or failed run has no published final report.
5. On completion, inspect the executive summary, sections, confidence labels and limitations. Open a numbered citation to inspect the supporting source. Check amber **UNVERIFIED** statements manually against the source.
6. Download **PDF** or **Markdown** from the report viewer. Reopen the same report from history. The optional share action creates a read-only link that expires after seven days.

### API example

Submitting this example starts live research and may incur provider charges. For an existing report, skip the POST and set `RUN_ID` to its UUID.

```bash
BASE=http://localhost:8000
RUN_ID=$(curl -fsS "$BASE/research/run" -H 'Content-Type: application/json' \
  -d '{"research_brief":"Compare digital banking strategies during 2024.","selected_sources":["web_search"]}' \
  | uv run python -c 'import sys,json; print(json.load(sys.stdin)["run_id"])')
curl -N "$BASE/research/status/$RUN_ID"
# After COMPLETE
curl -fsS "$BASE/reports/$RUN_ID/export/pdf" -o "$RUN_ID.pdf"
curl -fsS "$BASE/reports/$RUN_ID/export/markdown" -o "$RUN_ID.md"
```

| Endpoint | Use |
|---|---|
| `POST /upload` | Send repeated multipart `files` fields. Use successfully indexed document IDs in `document_ids`. |
| `POST /research/run` | Send `research_brief`, `selected_sources`, `document_ids` and `prior_report_ids` as applicable. Source IDs are `web_search`, `uploaded_pdf`, `prior_report` and `database`. |
| `GET /research/status/{run_id}` | SSE run status, clarification question and task progress. Stops on terminal status or disconnect. |
| `GET /reports` and `GET /reports/{run_id}` | History and individual reports. |
| `GET /evidence/{source_id}` | Original evidence for the private viewer. |
| `GET /reports/{run_id}/export/{format}` | Use `pdf` or `markdown`. |
| `POST /reports/{run_id}/share` and `GET /shared/reports` | Issue a token and redeem it via the bearer header for a single completed report. |
| `GET /watchlist`, `POST /watchlist` | List schedules and scheduler status, or add a topic. |
| `GET`, `PATCH`, `DELETE /watchlist/{watchlist_id}` | Retrieve, edit, pause, resume or delete an idle topic. |
| `GET /watchlist/alerts`, `PATCH /watchlist/alerts/{alert_id}/read` | Read the alert feed and acknowledge changes. |

## Context engineering

**What crosses an agent boundary?** The Planner sends focused tasks and pending TODOs. Workers return references to saved sources. A web article, a PDF passage and a SQL result retain distinct provenance. The workflow uses the references to resolve content when a stage needs it. This keeps raw research transcripts out of the Planner’s next session.

| Boundary | Constraint | Reason |
|---|---|---|
| Historical memory | Up to three newest permitted completed summaries, with a combined serialized budget of 1,000 tokens | Reuse Writer summaries without an extra summarization call. Omit older material or whole statements to stay within budget. Prior Reports must be explicitly selected. |
| Planner → Researcher | 3–6 tasks, matching TODOs and bounded execution | Limit fan-out. Independent tasks can run in parallel. Entity extraction reads authorized evidence gathered by successful tasks. |
| Evidence → Synthesis | Map extracts evidence-backed claims. Reduce accounts for primary, duplicate, conflicting and excluded claims. | Keep disagreements visible. Missing assignments can receive bounded recovery before accounting and semantic validation. |
| Synthesis → Writer | 6,000 tokens for the serialized evidence bundle | Bound the evidence payload. Instructions, schema, correction and review calls consume additional tokens. |
| Writer → FactChecker | Executive summary capped at 150 words. Up to three Writer attempts. | Target disputed statements, retain validated claims and recheck the complete draft. |
| Verification | Random 20% sample, minimum five where available. Qdrant cosine threshold 0.85. | Check claims against authorized source passages and mark failures for review. |

**Observed context overflow.** In the 2024 banking run (`6a125322`), Map supplied 107 claims. The candidate Writer bundle measured **19,393 tokens**. The recorded count after the summarization stage was still 19,393. Budget enforcement omitted 72 items and delivered **5,953 tokens**, 47 below the limit. All four substantive tasks retained evidence. This avoided passing an oversized bundle to Writer, at the cost of losing detail. The omission audit is essential when explaining why a report cannot make a complete comparison.

**Scratch storage and isolation.** PostgreSQL tracks runs, tasks and schedule ownership. Local files under `data/web_evidence`, `data/sql_evidence` and `data/entities` store source material and derived graphs. The PDF store uses dense MiniLM and sparse retrieval. Completed JSON reports live under `data/reports`. Private snapshots under `data/writer_runs/<run_id>/` support isolated replay. The store is shared across this single-user installation. Source selection limits retrieval but does not establish tenant ownership.

## Scheduled monitoring

Set `WATCHLIST_SCHEDULER_ENABLED=true` for **one** API process and restart it. Check for overdue active topics before enabling it because they can incur live research charges.

1. Under **Watchlist**, add a topic with a daily or weekly cadence. Optionally enable Slack when the server has a webhook configured.
2. The first successful run creates a baseline. No change alert is expected yet.
3. A later successful run compares the saved reports. The Diff Agent returns added, removed and changed findings. Only material changes create an alert. Missing coverage alone does not establish that a finding was withdrawn.
4. Open an alert in **Signal feed** to inspect the comparison and mark it read. Alert persistence and baseline advancement share a transaction. Slack delivery follows commit. Delivery failure leaves the alert intact.

For a short demo, use Swagger’s `PATCH /watchlist/{watchlist_id}` to set `next_run` to a future ISO 8601 timestamp with an explicit timezone. Keep the topic unchanged between runs. A second run does not guarantee a material change. Editing the topic resets the baseline. Database claims protect against overlapping executions. After an abrupt stop, confirm the original worker is gone before releasing a stale claim through the store.

## Observability with LangSmith

InsightForge integrates LangSmith tracing to provide visibility into
multi-agent execution, agent interactions, model invocations,
token consumption and execution latency.

### End-to-End Workflow Trace

The execution trace illustrates the research pipeline, including
individual agent invocations and nested tool calls.

![LangSmith Workflow Trace](langsmith_tracing/langsmith_tracing_1.png)

### Token Consumption and Execution Latency

LangSmith provides visibility into execution duration and token usage,
supporting performance analysis and identification of processing
bottlenecks across the research pipeline.

![LangSmith Token Usage and Latency](langsmith_tracing/latency_token_consumption.png)



## Evaluation

### Five sample briefs

These are the five saved inputs used for the industry evaluation. Expected sections describe the intended coverage. Actual headings and evidence depend on the run. Each report should include a concise executive summary, cited findings, confidence labels and gaps.

#### 1. Automotive · Web + Prior Reports

> Compare BMW and Mercedes-Benz market performance in 2024 and 2026.

**Expected coverage** — BMW performance, Mercedes-Benz performance, EV market context and comparability of periods and geographies. Select a completed automotive report first.

#### 2. Banking · Web

> Give me analysis on digital banking competitive analysis for the year 2024 only.

**Expected coverage** — Competitive landscape, digital adoption, service differentiation and limits of comparisons within 2024.

#### 3. Digital marketing · Web

> Analyse different SEO strategies in Australian companies. compare between Semrush and King Kong

**Expected coverage** — Australian SEO practices, Semrush capabilities, King Kong services and differences between a platform and an agency.

#### 4. Higher education · University Database + Web + PDF

> Analyse student enrolment and retention trends at the university. Compare these findings with Australian higher education trends and identify how the uploaded AI strategy could support student outcomes.

**Expected coverage** — Institutional trends, external benchmarks, AI strategy interventions and gaps in comparable cohorts. Upload the university strategy document first.

#### 5. Healthcare · Web

> can you compare AI adoption rates across healthcare sector in UK and Identify 3 usecases with their operational benefits and implementation challenges

**Expected coverage** — UK adoption measures, three clinical or operational use cases, benefits, implementation barriers and evidence gaps.

### Recorded results

The deterministic evaluation used the completed reports saved before the FactChecker model change. All five runs completed. Writer grounding passed for each. The detailed scores below refer to those artifacts.

| Industry | Tasks completed | Claims with valid references | Bundle tokens | Summary words | FactChecker passed | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Automotive | 4/4 | 14/14 | 3,538 | 38 | 5/5 | 104.27 |
| Banking | 5/5 | 19/19 | 5,953 | 49 | 2/5 | 260.42 |
| Digital marketing | 4/4 | 18/18 | 5,953 | 11 | 0/5 | 194.64 |
| Higher education | 3/3 | 21/21 | 5,838 | 104 | 1/5 | 102.42 |
| Healthcare | 5/5 | 18/18 | 5,960 | 102 | 0/5 | 221.64 |

- **Coverage.** 21 of 21 tasks completed. All 17 substantive tasks retained evidence and had section findings. Synthesis omitted 178 items across the five reports. Mean duration was 176.68 seconds.
- **Citation validity.** All 90 claims referenced known evidence. This measures reference integrity. Verifying that each cited passage supports its statement requires separate review.
- **FactChecker.** 8 of 25 sampled claims passed (32%). The 80% target was missed. All 17 unsuccessful checks were flagged. The sample cannot establish the factual accuracy of every claim.

### LLM-as-a-judge results

Evaluation run `20261218T133730071796Z` scored **all five saved reports** against their briefs, planned tasks and authorized evidence excerpts. Scores range from 1 to 5, with higher scores indicating better performance. Each report contributes equally to the mean. No scores were missing.

| Industry | Task relevance | Synthesis quality | Report relevance | Completeness | Evidence faithfulness |
|---|---:|---:|---:|---:|---:|
| Automotive | 2 | 2 | 2 | 1 | 3 |
| Banking | 2 | 2 | 3 | 2 | 5 |
| Digital marketing | 3 | 2 | 3 | 2 | 4 |
| Higher education | 3 | 3 | 3 | 2 | 5 |
| Healthcare | 3 | 3 | 3 | 2 | 5 |
| **Mean** | **2.6** | **2.4** | **2.8** | **1.8** | **4.4** |

**Evidence faithfulness was strongest (4.4/5), while completeness was weakest (1.8/5).** The judge generally found that the reports stayed close to the supplied excerpts, but gave every report a completeness score of 2 or lower. A section with findings can still leave part of the question unanswered. For example, the automotive report compared the two manufacturers but explicitly lacked BMW’s global EV sales volume and market share for 2026.

The judge assessed whole reports against selected excerpts. FactChecker tested sampled statements against source passages at a fixed similarity threshold. Healthcare illustrates the difference: the judge awarded 5/5 for faithfulness while none of the five sampled statements cleared the FactChecker threshold. Both results warrant manual review of the underlying passages. The judge scores do not override the verification flags or establish a human-reviewed accuracy rate.

### Reproduce the evaluation

Use the following Bash array with the matching local PostgreSQL records and saved reports. On a new installation substitute your own completed IDs. IDs alone cannot recover reports from another installation.

```bash
RUNS=(
  80d4b801-cbf6-4cb5-9aa3-12f73177a92b
  6a125322-8c4f-4aca-a8f6-a20ffdb4a479
  1b941c90-f7e8-410c-a848-6a49743c75e3
  fc43f8c8-98e3-4d1f-9848-d65d9f02a5d6
  43d0153a-2cf3-4afb-a851-66ae8c3569d1
)
uv run python evaluate_reports.py "${RUNS[@]}"
```

The command above reads saved results without invoking research or an LLM. Use `--files-only` when PostgreSQL is unavailable. This omits completion and duration checks. Each invocation writes `results.json`, `reports.csv`, `aggregate.csv` and `summary.md` under a new `data/evaluations/<UTC timestamp>/` directory. These directories are Git-ignored. Publish only reviewed, sanitized evaluation results.

For optional independent semantic scoring, run the following in the same Bash session. This sends the brief, tasks, report content and authorized excerpts to Groq. Check data permissions and provider costs first.

```bash
uv run python evaluate_reports.py --judge "${RUNS[@]}"
```

The judge scores task relevance, synthesis quality, report relevance, completeness and evidence faithfulness on a 1–5 scale. Check `judge_status` for each report before interpreting averages. Missing scores remain unavailable.

## Known limitations

### FactChecker fell short of the 80% target

Across five completed reports, **8 of 25 sampled claims passed automated verification (32%)**. Meeting the 80% target would have required 20 passes. All 17 remaining claims were marked `[UNVERIFIED]` for human review. The per-claim cosine similarity threshold stayed at 0.85 throughout testing.

All 90 claims had valid citation references, but a valid reference alone cannot establish that the passage supports the statement. A paraphrase can score poorly even when it preserves the facts. A compound claim may also draw on several passages, with no single passage supporting the entire statement. The evaluation did not establish truncation as the cause of the failures. With only five spot checks per report, one verdict changes that report’s pass rate by 20 percentage points.

### Why the CPU demo uses MiniLM

An offline pilot compared 18 claims with locally available web sources. MiniLM searched 3,209 passages and selected 93 candidates for Qwen to rescore.

| FactChecker configuration | Passed | Rate |
|---|---:|---:|
| MiniLM-L6-v2 | 2/18 | 11.1% |
| Qwen3-Embedding-0.6B, plain query | 5/18 | 27.8% |
| Qwen3-Embedding-0.6B, instructed query | 1/18 | 5.6% |

Plain-query Qwen passed three additional checks in this pilot. During a subsequent live run on the development CPU, the FactChecker stage alone exceeded **10 minutes**. Given that delay, we restored MiniLM as the default. The pilot used a smaller sample and a shortlist, so it cannot replace the original five-report result or predict the outcome of a full Qwen evaluation.

### Coverage and reliability

- **Uneven source coverage.** The 6,000-token budget can preserve every research topic while omitting useful detail. In a separate university comparison, Synthesis retained 2 of 13 PDF evidence items and 36 of 38 web items. Readers should check the limitations before drawing conclusions about either institution.
- **Changing evidence.** A web page can change or become unavailable between research and verification. Repeating a brief can also produce a different random sample of claims. A controlled comparison should use the same saved source versions, claims and human-reviewed support labels.
- **Incomplete runs.** Provider limits, timeouts or unresolved grounding errors can prevent publication. The Writer has three attempts. If validation still fails, the run stops and the user receives no final report. See [operational limits](#security-and-operational-limits) for deployment and privacy considerations.

## Production roadmap

These are proposed next steps beyond the single-user capstone. The current application runs locally and uses PostgreSQL for both application state and university analytics.

1. **Measure and reduce research latency.** The five evaluation runs averaged 176.68 seconds from submission to completion. Trace time spent on retrieval, model calls, embedding, retries and verification. Benchmark model reuse, batched embeddings and caching unchanged source passages. Keep caches scoped to authorized users and source versions. Track median and 95th-percentile latency, cost per completed report and failure rate across repeated runs.

2. **Select and fine-tune models by task.** Benchmark smaller models for extraction and classification, reserving larger models for synthesis and complex comparisons. Use reviewed examples to fine-tune a smaller model where recurring errors cause retries. Measure whether fewer retries or shorter outputs reduce total runtime. Compare each candidate on held-out briefs for completeness, factual support, citation accuracy and cost before switching. Keep the FactChecker threshold fixed during comparisons.

3. **Deploy the research workflow on Amazon Bedrock AgentCore.** Keep Next.js and FastAPI as the user interface and API. Have FastAPI invoke the existing LangGraph workflow on [AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html) and use Amazon Bedrock for model inference. Trace per-agent latency and failures with AgentCore Observability. Store private documents and reports in Amazon S3 and application state in Amazon RDS for PostgreSQL. Before opening access, add user authentication, report ownership checks and tested backup recovery.

4. **Connect the analytics agent to Amazon Redshift through MCP.** Route the University Database Agent’s analytics requests through AgentCore Gateway to a Model Context Protocol (MCP) server exposing read-only query tools for approved Redshift views. Enforce source selection, user permissions, query limits and audit logging at the tool boundary. Preserve evidence references so users can trace report findings back to the authorized results. Keep transactional application data such as run status and watchlist claims in PostgreSQL.

## Testing

Use a development environment with the dependencies installed. The following selection uses mocked services or local fixtures. Some tests depend on local saved snapshots. Keep the scheduler disabled during tests. Scripts that replay live models are separate from this command.

```bash
WATCHLIST_SCHEDULER_ENABLED=false HF_HUB_OFFLINE=1 uv run python -m pytest -q \
  tests/test_background_research.py tests/test_research_status.py \
  tests/test_planner_memory.py tests/test_source_preferences.py \
  tests/test_research_handoff.py tests/test_guardrail_workflow.py \
  tests/test_synthesis_map.py tests/test_synthesis_reduce.py \
  tests/test_writer_snapshot.py tests/test_writer_evaluation.py \
  tests/test_fact_checker_matching.py tests/test_evaluate_reports.py \
  tests/test_watchlist_api.py tests/test_watchlist_service.py \
  tests/test_share_api.py tests/test_share_service.py

cd frontend
npx tsc --noEmit
npm run lint
node --experimental-strip-types --test tests/*.test.mjs
npm run build
```

To check a saved Writer input from the project root without calling a model, run `uv run python tests/test_writer_agent.py --run-id "$RUN_ID" --check-only`. Omitting `--check-only` invokes the live Writer and grounding reviewer.

## Security and operational limits

- The application assumes a trusted local user. It has no full authentication or report ownership layer. Keep the API, evidence routes, watchlist and token issuance endpoint private.
- Share links carry a seven-day HS256 token with `report:read` scope in the URL fragment. The shared viewer sends the token in the Authorization header and receives the selected completed report. Anyone holding the link can read it until expiry while the report remains available. Use HTTPS outside local development and keep tokens out of logs.
- Web-disabled verification uses saved evidence. PDFs and historical reports must be explicitly selected for scoped requests. Legacy and scheduled requests without selections use automatic planning.
- Use a restricted university database account and synthetic records. Review any data sent to Groq, Tavily, tracing, Slack or a semantic judge. Safety checks do not replace access controls.
- Keep credentials, local databases, uploads, raw evidence, private reports, execution traces and replay snapshots out of version control.

## Generated sample report

The following is the saved Markdown from the automotive evaluation run. It illustrates the report format, including the model’s limitations and confidence labels. The spot check covered five claims. Review the original sources before relying on the figures.

<details>
<summary>BMW and Mercedes-Benz market performance · generated report</summary>

# Executive Summary

In 2024 BMW sold more luxury electric vehicles than the combined total of Mercedes‑Benz and Audi, while Mercedes‑Benz’s global BEV sales fell to 204,600 units—a 22 % drop—and its overall group sales declined 4 % to 2,389,000 vehicles. [Source: www.mordorintelligence.com, 2026-01-27, credibility: 0.42362] [Source: Prior report: Compare BMW and Mercedes-Benz's market performance in 2024 and 2026, focusing on electric vehicle sales, market share and the impact of growing EV adoption., Unknown, credibility: N/A]

## BMW Market Performance
**Confidence: LOW**

BMW held a 60.8 % market share in India’s luxury EV segment in June 2026. [Source: Prior report: Compare BMW and Mercedes-Benz's market performance in 2024 and 2026, focusing on electric vehicle sales, market share and the impact of growing EV adoption., Unknown, credibility: N/A]
BMW registered 489 luxury electric vehicle units in India in June 2026. [Source: Prior report: Compare BMW and Mercedes-Benz's market performance in 2024 and 2026, focusing on electric vehicle sales, market share and the impact of growing EV adoption., Unknown, credibility: N/A]
BMW’s luxury EV registrations grew 102.1 % year‑over‑year in June 2026. [Source: Prior report: Compare BMW and Mercedes-Benz's market performance in 2024 and 2026, focusing on electric vehicle sales, market share and the impact of growing EV adoption., Unknown, credibility: N/A]

## Mercedes-Benz Market Performance
**Confidence: LOW**

Mercedes‑Benz sold 204,600 battery‑electric vehicles in 2024, a 22 % decline year‑over‑year. [Source: Prior report: Compare BMW and Mercedes-Benz's market performance in 2024 and 2026, focusing on electric vehicle sales, market share and the impact of growing EV adoption., Unknown, credibility: N/A]
Mercedes‑Benz Group worldwide sales decreased 4 % to 2,389,000 vehicles in 2024. [Source: Prior report: Compare BMW and Mercedes-Benz's market performance in 2024 and 2026, focusing on electric vehicle sales, market share and the impact of growing EV adoption., Unknown, credibility: N/A]
Mercedes‑Benz passenger car sales were 1,983,300, down 3 % in 2024. [Source: Prior report: Compare BMW and Mercedes-Benz's market performance in 2024 and 2026, focusing on electric vehicle sales, market share and the impact of growing EV adoption., Unknown, credibility: N/A]
Mercedes‑Benz sold 52,852 battery‑electric vehicles in Q2 2026, a 51 % increase year‑over‑year. [Source: Prior report: Compare BMW and Mercedes-Benz's market performance in 2024 and 2026, focusing on electric vehicle sales, market share and the impact of growing EV adoption., Unknown, credibility: N/A]
Mercedes‑Benz’s BEV share of unit sales was 12.7 % in Q2 2026. [Source: Prior report: Compare BMW and Mercedes-Benz's market performance in 2024 and 2026, focusing on electric vehicle sales, market share and the impact of growing EV adoption., Unknown, credibility: N/A]
Total Mercedes‑Benz Cars sales fell 7.9 % to 417,765 vehicles in Q2 2026. [Source: Prior report: Compare BMW and Mercedes-Benz's market performance in 2024 and 2026, focusing on electric vehicle sales, market share and the impact of growing EV adoption., Unknown, credibility: N/A]
Mercedes‑Benz forecasts an xEV (BEV+PHEV) share of 23 %–25 % for the full year 2026. [Source: Prior report: Compare BMW and Mercedes-Benz's market performance in 2024 and 2026, focusing on electric vehicle sales, market share and the impact of growing EV adoption., Unknown, credibility: N/A]
Mercedes‑Benz reported a 9 % year‑over‑year increase in BEV sales for cars in Q1 2026. [Source: Prior report: Compare BMW and Mercedes-Benz's market performance in 2024 and 2026, focusing on electric vehicle sales, market share and the impact of growing EV adoption., Unknown, credibility: N/A]

## Overall EV Market and Luxury Brand Context
**Confidence: LOW**

BMW offers the i7 and iX M70 as luxury electric sedans and SUVs with over 650 hp. [Source: pmarketresearch.com, Unknown, credibility: 0.24]
Mercedes‑Benz offers the EQS sedan, EQE, and Maybach EQS SUV as ultra‑luxury EVs with hyperscreen and Level 3 autonomy preparation. [Source: pmarketresearch.com, Unknown, credibility: 0.24]

## Gaps & Limitations

- T1: The evidence does not provide BMW’s global EV sales volume or market share for 2026, limiting a full comparison.
- T2: Comprehensive global market‑share percentages for Mercedes‑Benz in 2024 and 2026 are not available in the evidence.
- T3: Broader global EV adoption trends and their quantitative impact on luxury brands are not detailed in the evidence.
- T1: A proposed finding was omitted because its cited evidence did not support the assertion.
- T2: A proposed finding was omitted because its cited evidence did not support the assertion.
- summary: A proposed finding was omitted because its cited evidence did not support the assertion.
- T3: A proposed finding was omitted because its cited evidence did not support the assertion.

</details>

---

[Earlier development and validation notes](docs/development-notes.md) record intermediate implementations and historical test results. The setup and evaluation instructions above describe the current version.
