from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.guardrails import ApplicantFinancialProfile, is_valid_luhn_sin, redact_pii


def test_luhn_sin_validation() -> None:
    assert is_valid_luhn_sin("046454286") is True
    assert is_valid_luhn_sin("123456789") is False


def test_redact_canadian_pii_with_audit_events() -> None:
    text = (
        "Applicant SIN 046-454-286, ref 123-456-789, email jane.doe@example.ca, "
        "phone (416) 555-0199, postal L4B 1A1, Account # 98765432."
    )
    result = redact_pii(text)

    assert result.pii_detected is True
    assert "[REDACTED_SIN]" in result.redacted_text
    assert "123-456-789" in result.redacted_text
    assert "[REDACTED_EMAIL]" in result.redacted_text
    assert "[REDACTED_PHONE]" in result.redacted_text
    assert "[REDACTED_POSTAL_CODE]" in result.redacted_text
    assert "[REDACTED_BANK_ACCOUNT]" in result.redacted_text
    assert result.events == [
        "SIN_REDACTED",
        "EMAIL_REDACTED",
        "PHONE_REDACTED",
        "POSTAL_CODE_REDACTED",
        "BANK_ACCOUNT_REDACTED",
    ]


def test_pydantic_forbids_extra_fields_and_invalid_income() -> None:
    with pytest.raises(ValidationError):
        ApplicantFinancialProfile.model_validate(
            {
                "annual_gross_income": 120000,
                "property_price": 600000,
                "down_payment": 120000,
                "contract_rate_pct": 4.9,
                "unexpected_field": "hack",
            }
        )

    with pytest.raises(ValidationError):
        ApplicantFinancialProfile(
            annual_gross_income=-50000,
            property_price=600000,
            down_payment=120000,
            contract_rate_pct=4.9,
        )
