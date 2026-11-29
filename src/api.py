from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from src.extractor import LLMExtractorProtocol, build_extractor
from src.guardrails import (
    ApplicationRequest,
    EvaluationResponse,
    PolicyCitation,
    redact_pii,
)
from src.retriever import HybridPolicyRetriever
from src.rules_engine import evaluate_underwriting

DEFAULT_POLICIES_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


def create_app(
    retriever: HybridPolicyRetriever | None = None,
    extractor: LLMExtractorProtocol | None = None,
    policies_dir: Path = DEFAULT_POLICIES_DIR,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.retriever = retriever or HybridPolicyRetriever(policies_dir)
        application.state.extractor = extractor or build_extractor()
        yield

    application = FastAPI(
        title="Policy RAG & Underwriting Guardrails API",
        version="0.1.0",
        description="Hybrid RAG + Canadian PII Guardrails + Deterministic OSFI B-20 Underwriting",
        lifespan=lifespan,
    )

    @application.get("/health")
    def health_check(request: Request) -> dict[str, object]:
        active_retriever: HybridPolicyRetriever = request.app.state.retriever
        active_extractor: LLMExtractorProtocol = request.app.state.extractor
        return {
            "status": "ok",
            "policies_loaded": len(active_retriever.chunks),
            "extractor_backend": active_extractor.backend_name,
        }

    @application.post("/evaluate-application", response_model=EvaluationResponse)
    def evaluate_application(
        payload: ApplicationRequest,
        request: Request,
    ) -> EvaluationResponse:
        active_retriever: HybridPolicyRetriever = request.app.state.retriever
        active_extractor: LLMExtractorProtocol = request.app.state.extractor

        pre_redaction = redact_pii(payload.applicant_notes)

        if payload.profile is not None:
            profile = payload.profile
        else:
            try:
                profile = active_extractor.extract(pre_redaction.redacted_text)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        retrieval_query = (
            f"OSFI B-20 stress test GDS TDS {profile.employment_type.value} "
            f"income verification {pre_redaction.redacted_text}"
        ).strip()
        retrieved = active_retriever.search(retrieval_query, top_k=3)
        citations = [
            PolicyCitation(
                policy_id=item.policy_id,
                title=item.title,
                source_file=item.source_file,
                rrf_score=item.rrf_score,
            )
            for item in retrieved
        ]

        decision = evaluate_underwriting(
            profile=profile,
            citations=citations,
            pii_redacted=pre_redaction.pii_detected,
        )

        post_redaction = redact_pii(pre_redaction.redacted_text)
        all_events = list(dict.fromkeys(pre_redaction.events + post_redaction.events))

        return EvaluationResponse(
            application_id=payload.application_id,
            status=decision.status,
            human_review_required=decision.human_review_required,
            reason_codes=decision.reason_codes,
            pii_redacted=bool(all_events),
            redaction_events=all_events,
            sanitized_notes=post_redaction.redacted_text,
            metrics=decision.metrics,
            citations=citations,
            extractor_backend=active_extractor.backend_name,
        )

    return application


app = create_app()
