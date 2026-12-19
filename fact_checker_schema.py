from typing import Literal
from pydantic import BaseModel, Field


class ClaimVerification(BaseModel):
    claim_id: str
    statement: str
    evidence_ids: list[str]
    source_ids: list[str]

    similarity_score: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0
    )

    status: Literal["VERIFIED", "UNVERIFIED"]
    reason: str | None = None


class VerificationSummary(BaseModel):
    total_checked: int
    passed: int
    failed: int
    pass_rate: float = Field(ge=0, le=100)
    unverified_claims: list[ClaimVerification]


class FactCheckerResult(BaseModel):
    verification_results: list[ClaimVerification]
    verification_summary: VerificationSummary
    markdown_report: str