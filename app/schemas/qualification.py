from typing import Literal

from pydantic import BaseModel, Field


class ScoreBreakdown(BaseModel):
    budget_score: float = Field(..., ge=0, le=20)
    experience_score: float = Field(..., ge=0, le=35)
    certifications_score: float = Field(..., ge=0, le=30)
    deadline_score: float = Field(..., ge=0, le=15)


class QualificationReport(BaseModel):
    tender_id: str
    score: int = Field(..., ge=0, le=100)
    decision: Literal["GO", "REVIEW", "NO-GO"]
    breakdown: ScoreBreakdown
    reasons: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    matched_strengths: list[str] = Field(default_factory=list)
    missing_gaps: list[str] = Field(default_factory=list)
