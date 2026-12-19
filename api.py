from fastapi import FastAPI, BackgroundTasks, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import InvalidTokenError
from share_service import generate_share_token, validate_share_token, _LIFETIME as SHARE_TTL
from writer_snapshot import _SECRET, _private_data
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from source_policy import SourceType
from pdf_export import generate_pdf
import json
import asyncio
import logging
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import UUID, uuid4
from fastapi import Request
from fastapi.responses import StreamingResponse, Response
from source_resolver import read_source

from workflow import workflow
from research_store import (
    TERMINAL_STATUSES, create_research_run, fail_unfinished_research_run,
    get_research_status,
)
from sqlalchemy.exc import SQLAlchemyError

from fastapi.responses import PlainTextResponse

from fastapi import UploadFile, File
from watchlist_api import router as watchlist_router

REPORT_DIR = Path(__file__).resolve().parent / "data" / "reports"

logger = logging.getLogger(__name__)

app = FastAPI(
    title="InsightForge AI",
    description="Multi-Agent Market Intelligence Platform",
    version="1.0.0"
)

app.include_router(watchlist_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)
class ResearchRequest(BaseModel):
    research_brief: str = Field(
        min_length=1,
        max_length=500
    )
    # Omitted preferences retain automatic planning for existing clients.
    selected_sources: list[SourceType] | None = Field(default=None, min_length=1)
    document_ids: list[UUID] = Field(default_factory=list, max_length=10)
    prior_report_ids: list[UUID] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_selections(self):
        sources = self.selected_sources or []
        if ("uploaded_pdf" in sources) != bool(self.document_ids):
            raise ValueError("Select Uploaded Documents and its document IDs together.")
        if ("prior_report" in sources) != bool(self.prior_report_ids):
            raise ValueError("Select Prior Reports and its report IDs together.")
        return self


class ResearchResponse(BaseModel):
    run_id: str
    status: str
    message: str

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "InsightForge AI"
    }

@app.get("/reports")
def list_reports():
    reports = []

    for file_path in REPORT_DIR.glob("*.json"):
        with file_path.open("r", encoding="utf-8") as file:
            report = json.load(file)

        reports.append({
            "run_id": report["run_id"],
            "research_brief": report["research_brief"],
            "verification_summary": report.get(
                "verification_summary", {}
            )
        })

    return {"reports": reports}

@app.get("/research/status/{run_id}")
async def research_status(
    run_id: UUID,
    request: Request
):
    run_id = str(run_id)

    try:
        initial_status = await asyncio.to_thread(get_research_status, run_id)
    except SQLAlchemyError as exc:
        raise HTTPException(503, "Research status unavailable") from exc

    if initial_status is None:
        raise HTTPException(
            status_code=404,
            detail="Research run not found"
        )

    async def event_generator():

        status_data = initial_status
        while status_data is not None and not await request.is_disconnected():
            yield (
                f"data: {json.dumps(status_data, default=str)}\n\n"
            )

            if status_data["status"] in TERMINAL_STATUSES:
                break

            await asyncio.sleep(1)
            if await request.is_disconnected():
                break
            try:
                status_data = await asyncio.to_thread(get_research_status, run_id)
            except SQLAlchemyError:
                yield 'event: error\ndata: {"detail":"Research status unavailable"}\n\n'
                break

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


@app.get("/reports/{run_id}")
def get_report(run_id: UUID):

    report_path = REPORT_DIR / f"{run_id}.json"

    if not report_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Report not found"
        )

    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    # Older saved reports embedded SQL in citations. Clean the viewer and export
    # without rewriting the stored report or changing its evidence references.
    for section in (report, report.get("writer_output"), report.get("fact_checker_output")):
        if section and section.get("markdown_report"):
            section["markdown_report"] = re.sub(
                r"\[Source: Database query result \([^\n]*?, credibility: [^\]\n]+\]",
                "[Source: Internal database]",
                section["markdown_report"],
            )
    return report


_NO_STORE = {"Cache-Control": "no-store"}
_share_bearer = HTTPBearer(auto_error=False)


def _shareable_report(run_id: UUID) -> dict:
    """Check availability at issuance and redemption. Only publish the final Markdown."""
    try:
        run = get_research_status(str(run_id))
    except SQLAlchemyError:
        raise HTTPException(503, "Research status unavailable", headers=_NO_STORE) from None
    if not run:
        raise HTTPException(404, "Report not found", headers=_NO_STORE)
    if run["status"] != "COMPLETE":
        raise HTTPException(409, "Report is not complete", headers=_NO_STORE)

    try:
        if (REPORT_DIR / f"{run_id}.json").is_symlink():
            raise ValueError
        report = get_report(run_id)
        brief, markdown = report["research_brief"], report["markdown_report"]
        if report["run_id"] != str(run_id) or not all(
            isinstance(value, str) and value.strip() for value in (brief, markdown)
        ):
            raise ValueError
    except (HTTPException, OSError, ValueError, KeyError, TypeError, AttributeError):
        raise HTTPException(404, "Report unavailable", headers=_NO_STORE) from None

    # Fail closed for legacy reports with residual queries or exposed secrets.
    content = brief + "\n" + markdown
    if (_private_data(content) != content
            or re.search(r"(?i)database query result\s*\(|(?:\x60{3}|~~~)sql\b|"
                         r"\bSELECT\s+[^;.!?]{1,500}\bFROM\s+\w|"
                         r"\b(?:password|api[ _-]?key|access[ _-]?token|secret)\s+is\s+\S+|"
                         r"\beyJ[\w-]+\.[\w-]+\.[\w-]+", content)
            or any(value in content for name, value in os.environ.items()
                   if len(value) >= 8 and _SECRET.search(name))):
        raise HTTPException(409, "Report unavailable for sharing", headers=_NO_STORE)
    return {"report_id": str(run_id), "research_brief": brief, "markdown_report": markdown}


@app.post("/reports/{run_id}/share")
def share_report(run_id: str, response: Response):
    """Issue a read-only token. Single-user deployment only, without ownership checks."""
    response.headers.update(_NO_STORE)
    try:
        report_id = UUID(run_id)
    except ValueError:
        raise HTTPException(422, "Invalid report UUID", headers=_NO_STORE) from None
    _shareable_report(report_id)
    try:
        token = generate_share_token(str(report_id))
    except RuntimeError:
        raise HTTPException(503, "Report sharing unavailable", headers=_NO_STORE) from None
    return {"token": token, "expires_in": SHARE_TTL}


@app.get("/shared/reports")
def shared_report(response: Response,
                  credentials: HTTPAuthorizationCredentials | None = Depends(_share_bearer)):
    """Only the signed token determines which report is returned."""
    response.headers.update(_NO_STORE)
    try:
        if credentials is None:
            raise InvalidTokenError
        report_id = validate_share_token(credentials.credentials)
    except InvalidTokenError:
        raise HTTPException(401, "Invalid or expired share token",
                            headers={**_NO_STORE, "WWW-Authenticate": "Bearer"}) from None
    except RuntimeError:
        raise HTTPException(503, "Report sharing unavailable", headers=_NO_STORE) from None
    return _shareable_report(UUID(report_id))


@app.get("/reports/{run_id}/export/pdf")
def export_report_pdf(run_id: UUID):

    report_path = Path("data/reports") / f"{run_id}.json"

    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Report not found"
        )

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    markdown_report = report.get("markdown_report")

    if not markdown_report or not markdown_report.strip():
        raise HTTPException(
            status_code=409,
            detail="Report is not ready for export"
        )

    pdf_bytes = generate_pdf(
        markdown_report=markdown_report,
        research_brief=report["research_brief"]
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition":
                f'attachment; filename="InsightForge_{run_id}.pdf"'
        }
    )


@app.get("/evidence/{source_id}")
def get_evidence(source_id: str):

    result = read_source(source_id)

    if result.get("status") == "not_found":
        raise HTTPException(
            status_code=404,
            detail="Evidence not found"
        )

    if result.get("status") == "invalid":
        raise HTTPException(
            status_code=400,
            detail="Invalid source ID"
        )

    if result.get("status") != "success":
        raise HTTPException(
            status_code=500,
            detail="Evidence retrieval failed"
        )

    return result

async def execute_research(
    run_id: str,
    research_brief: str,
    preferences: dict | None = None,
):
    initial_state = {
        **(preferences or {}),
        "run_id": run_id,
        "research_brief": research_brief,
        "status": "PLANNING",
        "source_ids": [],
        "writer_attempts": 0
    }

    try:
        result = await workflow.ainvoke(initial_state)
        if result and result.get("status") in TERMINAL_STATUSES:
            return result
        reason = "Workflow ended without a terminal status"
    except asyncio.CancelledError:
        try:
            await asyncio.to_thread(fail_unfinished_research_run, run_id, "Research run cancelled")
        except Exception:
            logger.exception("Could not close cancelled run %s", run_id)
        raise
    except Exception as exc:
        logger.exception("Research run %s failed", run_id)
        reason = f"Workflow failed: {type(exc).__name__}"

    await asyncio.to_thread(fail_unfinished_research_run, run_id, reason)

@app.post(
    "/research/run",
    response_model=ResearchResponse,
    status_code=202
)
async def start_research(
    request: ResearchRequest,
    background_tasks: BackgroundTasks
):
    research_brief = request.research_brief.strip()

    if not research_brief:
        raise HTTPException(
            status_code=400,
            detail="Research brief cannot be empty"
        )

    preferences = request.model_dump(mode="json", exclude={"research_brief"}) if request.selected_sources else {}
    for report_id in preferences.get("prior_report_ids", []):
        report = await asyncio.to_thread(read_source, "report_" + report_id)
        if report["status"] != "success":
            raise HTTPException(status_code=422, detail="Select an available completed report.")

    run_id = await asyncio.to_thread(
        create_research_run,
        research_brief
    )

    run_id = str(run_id)

    background_tasks.add_task(
        execute_research,
        run_id,
        research_brief,
        preferences,
    )

    return ResearchResponse(
        run_id=run_id,
        status="PLANNING",
        message="Research initiated successfully"
    )

@app.get("/reports/{run_id}/export/markdown")
def export_markdown(run_id: UUID):

    report = get_report(run_id)

    return PlainTextResponse(
        content=report["markdown_report"],
        media_type="text/markdown",
        headers={
            "Content-Disposition":
                f'attachment; filename="{run_id}.md"'
        }
    )

_upload_lock = Lock()


@app.post("/upload")
def upload_documents(files: list[UploadFile] = File(...)):
    """FastAPI runs this synchronous handler in its worker thread pool."""
    from vector_store import MAX_PDFS

    if not 1 <= len(files) <= MAX_PDFS:
        raise HTTPException(400, f"Upload between 1 and {MAX_PDFS} PDF files")

    # Serialize local index writes and avoid loading several model sets at once.
    with _upload_lock, TemporaryDirectory() as directory:
        results = _ingest_uploads(files, Path(directory))
    if not any(item["status"] == "indexed" for item in results):
        code = 500 if any(item["status"] == "failed" for item in results) else 400
        raise HTTPException(code, detail=results)
    return {"documents": results}


def _ingest_uploads(files, directory):
    from docling.datamodel.base_models import InputFormat
    from entity_store import get_qdrant_client
    from vector_store import (
        MAX_PDF_MB, DocumentConverter, HybridChunker, create_document_stores,
        index_documents, load_documents,
    )

    limit = MAX_PDF_MB * 1024 * 1024
    converter = chunker = stores = None
    results = []
    for upload in files:
        name = (upload.filename or "").replace("\\", "/").split("/")[-1]
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).lstrip(".")[-120:]
        document_id = str(uuid4())
        item = {"document_id": document_id, "filename": name, "status": "rejected",
                "chunk_count": 0}
        results.append(item)
        if not name.lower().endswith(".pdf") or upload.content_type not in (
            "application/pdf", "application/octet-stream", None
        ):
            item["error"] = "Only PDF files are supported"
            continue
        try:
            if upload.size is not None and upload.size > limit:
                item["error"] = f"File exceeds {MAX_PDF_MB} MB"
                continue
            data = upload.file.read(limit + 1)
            if len(data) > limit:
                item["error"] = f"File exceeds {MAX_PDF_MB} MB"
                continue
            if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-1024:]:
                item["error"] = "Invalid PDF content"
                continue

            # The loader includes the basename in its chunk IDs.
            path = directory / f"{document_id}-{name}"
            with path.open("xb") as output:
                output.write(data)
            if converter is None:
                converter = DocumentConverter(allowed_formats=[InputFormat.PDF])
            if chunker is None:
                chunker = HybridChunker()
            chunks = load_documents(path, converter=converter, chunker=chunker)
            if not chunks:
                item["error"] = "No readable PDF content"
                continue
            for chunk in chunks:
                chunk.metadata.update(document_id=document_id, source_filename=name)
            if stores is None:
                client = get_qdrant_client()
                stores = create_document_stores(client)
            index_documents(stores, chunks, rollback_client=client)
            item.update(status="indexed", chunk_count=len(chunks))
        except Exception:
            logger.exception("PDF ingestion failed for %s", document_id)
            item.update(status="failed", error="Ingestion failed")
    return results
