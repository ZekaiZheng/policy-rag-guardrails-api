# Policy RAG & Underwriting Guardrails API

[[https://github.com/ZekaiZheng/policy-rag-guardrails-api/actions/workflows/ci.yml/badge.svg]](https://github.com/ZekaiZheng/policy-rag-guardrails-api/actions/workflows/ci.yml)

A reproducible, offline-capable **Neuro-Symbolic Reference Architecture** for Canadian residential mortgage policy retrieval, PII redaction guardrails, deterministic OSFI B-20 underwriting calculations, and Human-in-the-Loop (HITL) escalation routing.

> **Disclaimer:** All policy documents in `data/policies/` are synthetic educational summaries derived from publicly available Canadian mortgage lending standards (OSFI Guideline B-20, GDS/TDS limits). No proprietary, client, or real-world PII data is included.

## Architecture

```mermaid
flowchart LR
    A[POST /evaluate-application] --> B[Pre-Redaction Guardrail\nLuhn SIN, Phone, Email, Postal, Account]
    B --> C{Structured Profile\nProvided?}
    C -- No --> D[Strategy Extractor\nOfflineDeterministic / OpenAI-Compatible]
    C -- Yes --> E[Pydantic v2 Schema Validation]
    D --> E
    E --> F[Hybrid Policy Retriever\nBM25 + FastEmbed BAAI/bge-small-en-v1.5 + RRF]
    F --> G[Deterministic Rules Engine\nOSFI B-20 Stress Test, Semi-Annual P&I, GDS/TDS]
    G --> H{Three-State Routing}
    H --> I[ELIGIBLE_STANDARD]
    H --> J[NEEDS_HUMAN_REVIEW\nBorderline / Unverified / PII / Low RRF]
    H --> K[INELIGIBLE_RULE_BREACH]
```

## Key Engineering Decisions & Tradeoffs

1. **Neuro-Symbolic Separation (LLM Extraction vs. Deterministic Math):** Unstructured note parsing is isolated behind `LLMExtractorProtocol`, while financial ratios (Canadian semi-annual compounding P&I, OSFI `max(5.25%, contract + 2.0%)`, GDS <= 39%, TDS <= 44%) are computed deterministically in pure Python.
2. **Hybrid Retrieval with RRF:** Combines `rank-bm25` (exact policy codes like `POL-B20`, `GDS`, `T4`) with `fastembed` (`BAAI/bge-small-en-v1.5`) dense cosine similarity fused via Reciprocal Rank Fusion (`k=60`).
3. **ONNX Memory Safety:** `HybridPolicyRetriever` is initialized once inside FastAPI's `lifespan` hook and stored on `app.state.retriever` rather than per-request, preventing `onnxruntime` CPU memory arena growth.
4. **Offline-First CI & Layered Testing:** `OfflineDeterministicExtractor` and `FakeHashEmbedder` allow the full unit and API test suite to run in `<1s` with zero external API keys or network downloads; real embedding recall tests are marked `@pytest.mark.integration`.
5. **Canadian PII Guardrails:** SIN detection applies Luhn checksum validation to avoid false positives on 9-digit reference numbers, alongside regex masking for Canadian postal codes, phone numbers, emails, and bank account numbers.

## Quickstart (Local)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

make lint
make test
make run
```

Test the live endpoint:

```bash
curl -X POST http://127.0.0.1:8000/evaluate-application \
  -H "Content-Type: application/json" \
  -d '{
    "application_id": "APP-001",
    "applicant_notes": "Annual income $160,000, property price $650,000, down payment $130,000, contract rate 4.79%, property tax $350, heating $120."
  }'
```

## Docker (Pre-baked Embedding Model)

```bash
make docker-build
docker run -p 8000:8000 policy-rag-guardrails-api
```
