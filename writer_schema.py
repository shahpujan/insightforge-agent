from pydantic import BaseModel, Field, field_validator

class ReportClaim(BaseModel):
    statement: str = Field(
        description="A factual statement grounded in the evidence bundle"
    )

    evidence_ids: list[str] = Field(
        min_length=1,
        description="Evidence IDs supporting this statement"
    )


class ReportSection(BaseModel):
    task_id: str
    heading: str
    claims: list[ReportClaim]


class WriterReport(BaseModel):
    executive_summary: list[ReportClaim]
    sections: list[ReportSection]
    gaps_and_limitations: list[str]

    @field_validator("executive_summary")
    @classmethod
    def validate_summary_length(cls, claims):
        word_count = sum(
            len(claim.statement.split())
            for claim in claims
        )

        if word_count > 150:
            raise ValueError(
                "Executive summary exceeds 150 words"
            )

        return claims