from __future__ import annotations

import json
import os
import re
from typing import Protocol

import httpx

from src.guardrails import ApplicantFinancialProfile, EmploymentType


class LLMExtractorProtocol(Protocol):
    backend_name: str

    def extract(self, sanitized_notes: str) -> ApplicantFinancialProfile:
        ...


def _extract_amount(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        return None
    raw = match.group(1).replace(",", "").strip()
    return float(raw)


class OfflineDeterministicExtractor:
    backend_name: str = "offline_deterministic"

    def extract(self, sanitized_notes: str) -> ApplicantFinancialProfile:
        if not sanitized_notes.strip():
            raise ValueError(
                "applicant_notes is empty and no structured profile was provided."
            )

        income = _extract_amount(
            r"(?:annual\s*(?:gross\s*)?income|income)\s*(?:of|is|:|=)?\s*\$?([\d,]+(?:\.\d+)?)",
            sanitized_notes,
        )
        price = _extract_amount(
            r"(?:property\s*price|purchase\s*price|home\s*price)\s*(?:of|is|:|=)?\s*\$?([\d,]+(?:\.\d+)?)",
            sanitized_notes,
        )
        down = _extract_amount(
            r"(?:down\s*payment)\s*(?:of|is|:|=)?\s*\$?([\d,]+(?:\.\d+)?)",
            sanitized_notes,
        )
        rate = _extract_amount(
            r"(?:contract\s*rate|interest\s*rate|rate)\s*(?:of|is|:|=)?\s*(\d+(?:\.\d+)?)\s*%?",
            sanitized_notes,
        )

        missing = [
            name
            for name, val in [
                ("annual_gross_income", income),
                ("property_price", price),
                ("down_payment", down),
                ("contract_rate_pct", rate),
            ]
            if val is None
        ]
        if missing:
            raise ValueError(
                f"Could not extract required financial fields from notes: {', '.join(missing)}"
            )

        amort_val = _extract_amount(r"(\d{1,2})\s*(?:-|\s)?years?\s*amort", sanitized_notes)
        prop_tax = _extract_amount(
            r"(?:property\s*tax)\s*(?:of|is|:|=)?\s*\$?([\d,]+(?:\.\d+)?)",
            sanitized_notes,
        )
        heating = _extract_amount(
            r"(?:heating(?:\s*cost)?)\s*(?:of|is|:|=)?\s*\$?([\d,]+(?:\.\d+)?)",
            sanitized_notes,
        )
        condo = _extract_amount(
            r"(?:condo\s*fees?)\s*(?:of|is|:|=)?\s*\$?([\d,]+(?:\.\d+)?)",
            sanitized_notes,
        )
        other_debts = _extract_amount(
            r"(?:other\s*debts?|monthly\s*debts?)\s*(?:of|is|:|=)?\s*\$?([\d,]+(?:\.\d+)?)",
            sanitized_notes,
        )

        lowered = sanitized_notes.lower()
        employment = EmploymentType.SALARIED
        if "self-employed" in lowered or "self employed" in lowered:
            employment = EmploymentType.SELF_EMPLOYED
        elif "bonus" in lowered or "commission" in lowered or "variable" in lowered:
            employment = EmploymentType.VARIABLE_BONUS

        has_noa = True
        if any(
            phrase in lowered
            for phrase in ("without 2-year noa", "no 2-year noa", "missing noa", "lacks noa")
        ):
            has_noa = False

        assert income is not None and price is not None and down is not None and rate is not None
        return ApplicantFinancialProfile(
            annual_gross_income=income,
            property_price=price,
            down_payment=down,
            contract_rate_pct=rate,
            amortization_years=int(amort_val) if amort_val is not None else 25,
            monthly_property_tax=prop_tax if prop_tax is not None else 0.0,
            monthly_heating_cost=heating if heating is not None else 0.0,
            monthly_condo_fees=condo if condo is not None else 0.0,
            monthly_other_debts=other_debts if other_debts is not None else 0.0,
            employment_type=employment,
            has_two_year_noa=has_noa,
        )


class OpenAICompatibleExtractor:
    backend_name: str = "openai_compatible"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model

    def extract(self, sanitized_notes: str) -> ApplicantFinancialProfile:
        system_prompt = (
            "Extract Canadian mortgage applicant financial metrics into strict JSON with keys: "
            "annual_gross_income, property_price, down_payment, contract_rate_pct, "
            "amortization_years, monthly_property_tax, monthly_heating_cost, "
            "monthly_condo_fees, monthly_other_debts, employment_type "
            "(salaried|self_employed|variable_bonus), has_two_year_noa (bool)."
        )
        payload = {
            "model": self._model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": sanitized_notes},
            ],
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
        data = json.loads(content)
        return ApplicantFinancialProfile.model_validate(data)


def build_extractor() -> LLMExtractorProtocol:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    force_offline = os.getenv("USE_OFFLINE_EXTRACTOR", "0") == "1"
    if api_key and not force_offline:
        return OpenAICompatibleExtractor(
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        )
    return OfflineDeterministicExtractor()
