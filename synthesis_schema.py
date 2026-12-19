from typing import Literal
from pydantic import BaseModel, Field


Confidence = Literal["HIGH", "MEDIUM", "LOW"]


# MAP STAGE
# Findings extracted from an individual source

class EvidenceClaim(BaseModel):

    entity: str = Field(
        description="Main entity associated with the claim"
    )

    claim: str = Field(
        description="Factual finding supported by the source"
    )

    theme: str = Field(
        description="Research theme associated with the claim"
    )

    evidence_excerpt: str = Field(
        description="Supporting excerpt from the original source"
    )

    claim_date: str | None = Field(
        default=None,
        description="Date or year associated with the finding"
    )

    relevance_score: float = Field(
        ge=0,
        le=1,
        description="Relevance to the research brief"
    )


class SourceFindings(BaseModel):

    claims: list[EvidenceClaim] = Field(
        default_factory=list
    )


# REDUCE STAGE
# Consolidated evidence after deduplication

# New: retain corroborating/opposing passages and dates, not just their IDs.
class EvidenceReference(BaseModel):
    source_id: str
    claim: str
    evidence_excerpt: str
    published_date: str | None = None
    claim_date: str | None = None
    credibility_score: float | None = Field(default=None, ge=0, le=1)
    relevance_score: float | None = Field(default=None, ge=0, le=1)
    role: Literal["supporting", "conflicting"]

class RankedEvidence(BaseModel):

    entity: str

    claim: str

    primary_source_id: str

    supporting_source_ids: list[str] = Field(
        default_factory=list
    )

    conflicting_source_ids: list[str] = Field(
        default_factory=list
    )
    source_evidence: list[EvidenceReference] = Field(default_factory=list)

    evidence_excerpt: str

    published_date: str | None = None

    claim_date: str | None = None

    credibility_score: float | None = Field(
        default=None,
        ge=0,
        le=1
    )

    # New: missing relevance remains unknown rather than becoming a fabricated zero.
    relevance_score: float | None = Field(
        default=None,
        ge=0,
        le=1
    )

    confidence: Confidence

    conflict: bool = False

    conflict_details: str | None = None


# FINAL OUTPUT
# Evidence bundle passed to the Writer

class EvidenceSection(BaseModel):

    theme: str

    evidence: list[RankedEvidence]

    confidence: Confidence


class EvidenceBundle(BaseModel):

    sections: list[EvidenceSection]

# ==================================================
# Reduce Stage - Semantic Claim Grouping
# ==================================================

class ClaimGroup(BaseModel):

    theme: str

    primary_claim_id: str

    duplicate_claim_ids: list[str] = Field(
        default_factory=list
    )

    conflicting_claim_ids: list[str] = Field(
        default_factory=list
    )

    conflict_details: str | None = None


class ReduceFindings(BaseModel):

    groups: list[ClaimGroup] = Field(
        default_factory=list
    )

    excluded_claim_ids: list[str] = Field(
        default_factory=list
    )
