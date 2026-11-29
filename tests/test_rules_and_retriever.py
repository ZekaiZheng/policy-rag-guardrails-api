from __future__ import annotations

from pathlib import Path

import pytest

from src.guardrails import (
    ApplicantFinancialProfile,
    DecisionStatus,
    EmploymentType,
    PolicyCitation,
)
from src.retriever import FakeHashEmbedder, HybridPolicyRetriever
from src.rules_engine import (
    calculate_minimum_down_payment,
    calculate_stress_test_rate,
    evaluate_underwriting,
)

POLICIES_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


def _sample_citations(score: float = 0.032) -> list[PolicyCitation]:
    return [
        PolicyCitation(
            policy_id="POL-B20",
            title="Policy POL-B20: OSFI Guideline B-20 Mortgage Stress Test",
            source_file="osfi_b20_stress_test.md",
            rrf_score=score,
        )
    ]


def test_hybrid_retriever_returns_policy_citations() -> None:
    retriever = HybridPolicyRetriever(POLICIES_DIR, embedder=FakeHashEmbedder())
    results = retriever.search("OSFI B-20 stress test qualifying rate", top_k=2)

    assert len(results) == 2
    assert results[0].policy_id == "POL-B20"
    assert results[0].rrf_score > 0


def test_stress_test_rate_and_minimum_down_payment() -> None:
    assert calculate_stress_test_rate(2.5) == 5.25
    assert calculate_stress_test_rate(4.89) == 6.89
    assert calculate_minimum_down_payment(400_000) == 20_000.0
    assert calculate_minimum_down_payment(700_000) == 45_000.0
    assert calculate_minimum_down_payment(1_600_000) == 320_000.0


def test_eligible_standard_decision() -> None:
    profile = ApplicantFinancialProfile(
        annual_gross_income=160_000,
        property_price=650_000,
        down_payment=130_000,
        contract_rate_pct=4.79,
        monthly_property_tax=350,
        monthly_heating_cost=120,
    )
    decision = evaluate_underwriting(profile, _sample_citations(), pii_redacted=False)
    assert decision.status == DecisionStatus.ELIGIBLE_STANDARD
    assert decision.human_review_required is False
    assert decision.reason_codes == ["STANDARD_ELIGIBLE"]


def test_needs_human_review_for_unverified_self_employed() -> None:
    profile = ApplicantFinancialProfile(
        annual_gross_income=160_000,
        property_price=650_000,
        down_payment=130_000,
        contract_rate_pct=4.79,
        employment_type=EmploymentType.SELF_EMPLOYED,
        has_two_year_noa=False,
    )
    decision = evaluate_underwriting(profile, _sample_citations(), pii_redacted=False)
    assert decision.status == DecisionStatus.NEEDS_HUMAN_REVIEW
    assert decision.human_review_required is True
    assert "UNVERIFIED_VARIABLE_OR_SELF_EMPLOYED_INCOME" in decision.reason_codes


def test_ineligible_rule_breach_on_down_payment_and_ratios() -> None:
    profile = ApplicantFinancialProfile(
        annual_gross_income=70_000,
        property_price=700_000,
        down_payment=30_000,
        contract_rate_pct=5.2,
        monthly_property_tax=450,
        monthly_heating_cost=150,
        monthly_other_debts=800,
    )
    decision = evaluate_underwriting(profile, _sample_citations(), pii_redacted=False)
    assert decision.status == DecisionStatus.INELIGIBLE_RULE_BREACH
    assert "DOWN_PAYMENT_BELOW_MINIMUM" in decision.reason_codes
    assert "GDS_EXCEEDS_39_PCT" in decision.reason_codes
    assert "TDS_EXCEEDS_44_PCT" in decision.reason_codes


@pytest.mark.integration
def test_real_fastembed_recall_at_3() -> None:
    retriever = HybridPolicyRetriever(POLICIES_DIR)
    results = retriever.search("self-employed bonus income verification tax return", top_k=3)
    policy_ids = [item.policy_id for item in results]
    assert "POL-INCOME" in policy_ids
