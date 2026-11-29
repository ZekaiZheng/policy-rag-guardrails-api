from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class DecisionStatus(StrEnum):
    ELIGIBLE_STANDARD = "ELIGIBLE_STANDARD"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"
    INELIGIBLE_RULE_BREACH = "INELIGIBLE_RULE_BREACH"


class EmploymentType(StrEnum):
    SALARIED = "salaried"
    SELF_EMPLOYED = "self_employed"
    VARIABLE_BONUS = "variable_bonus"


class ApplicantFinancialProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annual_gross_income: float = Field(..., gt=0, description="Gross annual household income CAD")
    property_price: float = Field(..., gt=0, description="Property purchase price CAD")
    down_payment: float = Field(..., ge=0, description="Down payment amount CAD")
    contract_rate_pct: float = Field(..., gt=0, le=25.0, description="Contract annual rate %")
    amortization_years: int = Field(default=25, ge=5, le=30)
    monthly_property_tax: float = Field(default=0.0, ge=0)
    monthly_heating_cost: float = Field(default=0.0, ge=0)
    monthly_condo_fees: float = Field(default=0.0, ge=0)
    monthly_other_debts: float = Field(default=0.0, ge=0)
    employment_type: EmploymentType = Field(default=EmploymentType.SALARIED)
    has_two_year_noa: bool = Field(default=True)


class ApplicationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    application_id: str = Field(..., min_length=1, max_length=64)
    applicant_notes: str = Field(default="", max_length=5000)
    profile: ApplicantFinancialProfile | None = None


class PolicyCitation(BaseModel):
    policy_id: str
    title: str
    source_file: str
    rrf_score: float


class UnderwritingMetrics(BaseModel):
    stress_test_rate_pct: float
    mortgage_principal: float
    monthly_stress_tested_pi: float
    gds_pct: float
    tds_pct: float
    down_payment_pct: float
    min_required_down_payment: float


class EvaluationResponse(BaseModel):
    application_id: str
    status: DecisionStatus
    human_review_required: bool
    reason_codes: list[str]
    pii_redacted: bool
    redaction_events: list[str]
    sanitized_notes: str
    metrics: UnderwritingMetrics
    citations: list[PolicyCitation]
    extractor_backend: str


@dataclass(frozen=True)
class RedactionResult:
    redacted_text: str
    events: list[str]

    @property
    def pii_detected(self) -> bool:
        return len(self.events) > 0


_SIN_PATTERN = re.compile(r"\b(\d{3})[-\s]?(\d{3})[-\s]?(\d{3})\b")
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b"
)
_POSTAL_CODE_PATTERN = re.compile(
    r"\b[ABCEGHJ-NPRSTVXY]\d[ABCEGHJ-NPRSTV-Z][-\s]?\d[ABCEGHJ-NPRSTV-Z]\d\b",
    re.IGNORECASE,
)
_BANK_ACCOUNT_PATTERN = re.compile(
    r"\b(?:account|acct|transit)\s*(?:#|no\.?|number)?[:\s-]*\d{5,12}\b",
    re.IGNORECASE,
)


def is_valid_luhn_sin(digits: str) -> bool:
    if len(digits) != 9 or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(digits):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def redact_pii(text: str) -> RedactionResult:
    if not text:
        return RedactionResult(redacted_text="", events=[])

    events: list[str] = []
    sanitized = text

    def _replace_sin(match: re.Match[str]) -> str:
        digits = "".join(match.groups())
        if is_valid_luhn_sin(digits):
            events.append("SIN_REDACTED")
            return "[REDACTED_SIN]"
        return match.group(0)

    sanitized = _SIN_PATTERN.sub(_replace_sin, sanitized)

    if _EMAIL_PATTERN.search(sanitized):
        sanitized = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", sanitized)
        events.append("EMAIL_REDACTED")

    if _PHONE_PATTERN.search(sanitized):
        sanitized = _PHONE_PATTERN.sub("[REDACTED_PHONE]", sanitized)
        events.append("PHONE_REDACTED")

    if _POSTAL_CODE_PATTERN.search(sanitized):
        sanitized = _POSTAL_CODE_PATTERN.sub("[REDACTED_POSTAL_CODE]", sanitized)
        events.append("POSTAL_CODE_REDACTED")

    if _BANK_ACCOUNT_PATTERN.search(sanitized):
        sanitized = _BANK_ACCOUNT_PATTERN.sub("[REDACTED_BANK_ACCOUNT]", sanitized)
        events.append("BANK_ACCOUNT_REDACTED")

    return RedactionResult(redacted_text=sanitized, events=events)
