"""Data shapes: what the LLM must return, and what we write to disk."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TeamMember(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    title: str | None = Field(description="Role as written in the source, or null if not stated.")
    linkedin_url: str | None = Field(
        description="LinkedIn profile URL copied from the source, or null. Never guess it."
    )


class CompanyProfile(BaseModel):
    """The structured output the LLM is constrained to."""

    model_config = ConfigDict(extra="forbid")

    company_overview: str = Field(description="Exactly 2 concise sentences on what the company does.")
    target_audience: str = Field(description="Who the product is built for (the ICP).")
    contact_emails: list[str] = Field(description="Generic or public company emails found in the sources.")
    leadership: list[TeamMember] = Field(
        description="Founders, executives and other leaders of this company. Empty if none are named."
    )
    confidence_score: float = Field(description="0.0 to 1.0: quality and completeness of this record.")

    @field_validator("confidence_score")
    @classmethod
    def _clamp(cls, value: float) -> float:
        return round(min(1.0, max(0.0, value)), 2)


class Usage(BaseModel):
    model: str
    llm_calls: int = 0
    input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None


class CompanyRecord(BaseModel):
    """One entry in output.json."""

    domain: str
    # success: site read and profile extracted; partial: site read but extraction failed
    status: Literal["success", "partial", "failed"]
    profile: CompanyProfile | None = None
    emails_found_by_crawler: list[str] = []
    pages_used: list[str] = []
    raw_html_chars: int = 0
    llm_text_chars: int = 0
    usage: Usage | None = None
    warnings: list[str] = []
    error: str | None = None
    duration_seconds: float = 0.0
