from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import create_app
from src.extractor import OfflineDeterministicExtractor
from src.guardrails import DecisionStatus
from src.retriever import FakeHashEmbedder, HybridPolicyRetriever

POLICIES_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


def _make_test_client() -> TestClient:
    retriever = HybridPolicyRetriever(POLICIES_DIR, embedder=FakeHashEmbedder())
    app = create_app(retriever=retriever, extractor=OfflineDeterministicExtractor())
    return TestClient(app)


def test_health_endpoint() -> None:
    with _make_test_client() as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["policies_loaded"] == 4
    assert body["extractor_backend"] == "offline_deterministic"


def test_evaluate_application_eligible() -> None:
    with _make_test_client() as client:
        resp = client.post(
            "/evaluate-application",
            json={
                "application_id": "APP-100",
                "applicant_notes": (
                    "Annual income $160,000, property price $650,000, "
                    "down payment $130,000, contract rate 4.79%, "
                    "property tax $350, heating $120."
                ),
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == DecisionStatus.ELIGIBLE_STANDARD
    assert body["human_review_required"] is False
    assert body["pii_redacted"] is False
    assert len(body["citations"]) == 3


def test_evaluate_application_pii_and_self_employed_escalation() -> None:
    with _make_test_client() as client:
        resp = client.post(
            "/evaluate-application",
            json={
                "application_id": "APP-200",
                "applicant_notes": (
                    "SIN 046-454-286, postal L4B 1A1. Self-employed without 2-year NOA. "
                    "Annual income $160,000, property price $650,000, "
                    "down payment $130,000, contract rate 4.79%."
                ),
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == DecisionStatus.NEEDS_HUMAN_REVIEW
    assert body["human_review_required"] is True
    assert body["pii_redacted"] is True
    assert "[REDACTED_SIN]" in body["sanitized_notes"]
    assert "[REDACTED_POSTAL_CODE]" in body["sanitized_notes"]
    assert "UNVERIFIED_VARIABLE_OR_SELF_EMPLOYED_INCOME" in body["reason_codes"]
    assert "PII_REDACTED_AUDIT_REVIEW" in body["reason_codes"]


def test_evaluate_application_missing_fields_returns_422() -> None:
    with _make_test_client() as client:
        resp = client.post(
            "/evaluate-application",
            json={
                "application_id": "APP-400",
                "applicant_notes": "Looking to buy a home in Toronto.",
            },
        )
    assert resp.status_code == 422
