from __future__ import annotations

from dataclasses import dataclass

from src.guardrails import (
    ApplicantFinancialProfile,
    DecisionStatus,
    EmploymentType,
    PolicyCitation,
    UnderwritingMetrics,
)

OSFI_FLOOR_RATE_PCT = 5.25
STRESS_BUFFER_PCT = 2.0
GDS_MAX_PCT = 39.0
GDS_BORDERLINE_PCT = 37.0
TDS_MAX_PCT = 44.0
TDS_BORDERLINE_PCT = 42.0
MIN_RRF_CONFIDENCE = 0.015


@dataclass(frozen=True)
class RulesDecision:
    status: DecisionStatus
    human_review_required: bool
    reason_codes: list[str]
    metrics: UnderwritingMetrics


def calculate_minimum_down_payment(property_price: float) -> float:
    if property_price >= 1_500_000:
        return round(property_price * 0.20, 2)
    if property_price <= 500_000:
        return round(property_price * 0.05, 2)
    return round(500_000 * 0.05 + (property_price - 500_000) * 0.10, 2)


def calculate_stress_test_rate(contract_rate_pct: float) -> float:
    return round(max(OSFI_FLOOR_RATE_PCT, contract_rate_pct + STRESS_BUFFER_PCT), 4)


def calculate_monthly_mortgage_payment(
    principal: float,
    annual_rate_pct: float,
    amortization_years: int,
) -> float:
    if principal <= 0:
        return 0.0
    n_months = amortization_years * 12
    semi_annual_rate = (annual_rate_pct / 100.0) / 2.0
    monthly_rate = (1.0 + semi_annual_rate) ** (1.0 / 6.0) - 1.0
    if monthly_rate == 0:
        return round(principal / n_months, 2)
    factor = (1.0 + monthly_rate) ** n_months
    payment = principal * (monthly_rate * factor) / (factor - 1.0)
    return round(float(payment), 2)


def evaluate_underwriting(
    profile: ApplicantFinancialProfile,
    citations: list[PolicyCitation],
    pii_redacted: bool,
) -> RulesDecision:
    stress_rate = calculate_stress_test_rate(profile.contract_rate_pct)
    principal = max(0.0, profile.property_price - profile.down_payment)
    monthly_pi = calculate_monthly_mortgage_payment(
        principal=principal,
        annual_rate_pct=stress_rate,
        amortization_years=profile.amortization_years,
    )

    gross_monthly_income = profile.annual_gross_income / 12.0
    housing_costs = (
        monthly_pi
        + profile.monthly_property_tax
        + profile.monthly_heating_cost
        + 0.5 * profile.monthly_condo_fees
    )
    total_debt_costs = housing_costs + profile.monthly_other_debts

    gds_pct = round((housing_costs / gross_monthly_income) * 100.0, 2)
    tds_pct = round((total_debt_costs / gross_monthly_income) * 100.0, 2)
    min_down = calculate_minimum_down_payment(profile.property_price)
    down_pct = round((profile.down_payment / profile.property_price) * 100.0, 2)

    metrics = UnderwritingMetrics(
        stress_test_rate_pct=stress_rate,
        mortgage_principal=round(principal, 2),
        monthly_stress_tested_pi=monthly_pi,
        gds_pct=gds_pct,
        tds_pct=tds_pct,
        down_payment_pct=down_pct,
        min_required_down_payment=min_down,
    )

    breach_codes: list[str] = []
    review_codes: list[str] = []

    if profile.down_payment < min_down:
        breach_codes.append("DOWN_PAYMENT_BELOW_MINIMUM")
    if gds_pct > GDS_MAX_PCT:
        breach_codes.append("GDS_EXCEEDS_39_PCT")
    if tds_pct > TDS_MAX_PCT:
        breach_codes.append("TDS_EXCEEDS_44_PCT")

    if GDS_BORDERLINE_PCT <= gds_pct <= GDS_MAX_PCT:
        review_codes.append("BORDERLINE_GDS_RATIO")
    if TDS_BORDERLINE_PCT <= tds_pct <= TDS_MAX_PCT:
        review_codes.append("BORDERLINE_TDS_RATIO")
    if (
        profile.employment_type in (EmploymentType.SELF_EMPLOYED, EmploymentType.VARIABLE_BONUS)
        and not profile.has_two_year_noa
    ):
        review_codes.append("UNVERIFIED_VARIABLE_OR_SELF_EMPLOYED_INCOME")

    top_score = citations[0].rrf_score if citations else 0.0
    if not citations or top_score < MIN_RRF_CONFIDENCE:
        review_codes.append("LOW_RETRIEVAL_CONFIDENCE")

    if pii_redacted:
        review_codes.append("PII_REDACTED_AUDIT_REVIEW")

    if breach_codes:
        return RulesDecision(
            status=DecisionStatus.INELIGIBLE_RULE_BREACH,
            human_review_required=False,
            reason_codes=breach_codes + review_codes,
            metrics=metrics,
        )

    if review_codes:
        return RulesDecision(
            status=DecisionStatus.NEEDS_HUMAN_REVIEW,
            human_review_required=True,
            reason_codes=review_codes,
            metrics=metrics,
        )

    return RulesDecision(
        status=DecisionStatus.ELIGIBLE_STANDARD,
        human_review_required=False,
        reason_codes=["STANDARD_ELIGIBLE"],
        metrics=metrics,
    )
