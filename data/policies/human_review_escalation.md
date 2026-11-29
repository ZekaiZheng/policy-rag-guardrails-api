# Policy POL-ESCALATION: Human-in-the-Loop Underwriter Escalation

## Mandatory Escalation Triggers
An application must set `human_review_required = true` when any of the following occur:
1. **Borderline Debt Ratios**: GDS is between 37.0% and 39.0%, or TDS is between 42.0% and 44.0%.
2. **Unverified Variable/Self-Employed Income**: Borrower relies on bonus, commission, or self-employment without 2-year NOA history.
3. **Low Policy Retrieval Confidence**: Hybrid retriever top relevance score falls below `0.15`.
4. **PII Redaction Triggered**: Sensitive identifiers (SIN, phone, email) were detected in free-text notes and redacted prior to downstream processing.
