# MongoDB Schema Design — NNP-AI Platform

> **Version:** 3.1
> **Date:** 2026-03-03
> **Status:** DRAFT — Pending stakeholder approval
> **Database:** MongoDB (local dev) → AWS DocumentDB (production)
> **ORM:** Beanie ODM (async, Pydantic v2 native)

---

## Table of Contents

1. [Design Rationale](#1-design-rationale)
2. [Pipeline Phases & Data Ownership](#2-pipeline-phases--data-ownership)
3. [The Authentication Gate — Multi-Check Framework](#3-the-authentication-gate--multi-check-framework)
4. [Collections Overview](#4-collections-overview)
5. [Collection Schemas](#5-collection-schemas)
6. [Indexes](#6-indexes)
7. [Relationships & Data Flow Diagram](#7-relationships--data-flow-diagram)
8. [Query Patterns](#8-query-patterns)
9. [Data Lifecycle & Retention](#9-data-lifecycle--retention)
10. [Extensibility — Adding New Checks](#10-extensibility--adding-new-checks)
11. [Migration from SQLite](#11-migration-from-sqlite)

---

## 1. Design Rationale

### The core problem

The current SQLite schema stores everything — extracted fields, signature results, AI traces, feedback — as JSON blobs inside a single `documents` row. This works for a prototype, but:

| Problem | Solution |
|---|---|
| Document list loads 50KB+ per row (includes base64 blobs) | Lean `documents` (~2KB) with denormalized summaries |
| Can't query "which fields does AI get wrong?" | `field_extractions` with structured per-field data |
| Signature detection and authentication are mashed together | Separate `signature_detections` (AI finds sigs) from `signature_validations` (human compares against ISV) |
| No way to add Account Check, Fraud Check, etc. without restructuring | Generic `authentication_checks` collection — each check type is a record |
| Adding check #6, #7 means schema changes | Discriminated by `check_type` — plug in new checks without touching existing data |

### Core Principles

1. **One collection per concern** — extraction, detection, authentication checks, audit, traces
2. **Generic check framework** — all authentication checks (signature, account, fraud, CoP, duplicate) share one collection with type-specific `details`
3. **Lean core document** — summaries only; drill into detail collections when needed
4. **Append-only** — every attempt, every check run, every decision is preserved
5. **Compliance by default** — full provenance for regulatory audit

---

## 2. Pipeline Phases & Data Ownership

```
PHASE 1: EXTRACTION           What it does                          Collection
────────────────────────────────────────────────────────────────────────────────
 Fields Extraction             AI extracts payment fields            → field_extractions
 Signature Detection           AI finds + crops signature regions    → signature_detections

── KEYER REVIEW ──             Human reviews, edits fields           → feedback

PHASE 2: VALIDATION / AUTHENTICATION    (Multi-Check Gate)
────────────────────────────────────────────────────────────────────────────────
 Account Check                 External API → account validity       → authentication_checks
 Duplicate Check               Internal query → matching docs        → authentication_checks
 Confirmation of Payee         External API → name match (CoP)       → authentication_checks
 Signature Validation          AI + Human → M1-M7 per tile           → authentication_checks (summary)
                               Per-tile forensic detail              → signature_validations
 Fraud Check                   AI/Rules/API → risk score             → authentication_checks

── AUTHENTICATOR REVIEW ──     Human reviews checks, overrides FLAGs → feedback

PHASE 3: VERIFICATION
────────────────────────────────────────────────────────────────────────────────
 Final Decision                Verifier accepts or rejects           → feedback + audit_log

── ACROSS ALL PHASES ──
 AI model responses            Thinking traces, tokens, raw          → ai_traces
 Every action                  Status changes, edits, decisions      → audit_log
 LangGraph state               Workflow checkpoints, timings         → workflow_runs
```

---

## 3. The Authentication Gate — Multi-Check Framework

### Why a generic framework?

The Authenticator phase runs **multiple independent checks** against the document. Today there are 5, tomorrow there could be 8. Each check:

- Has its own trigger (automatic, manual, or external API callback)
- Produces its own PASS / FLAG / FAIL decision
- Has type-specific detail data (M1-M7 metrics for signatures, CoP match status for payee, risk score for fraud)
- Can be re-run independently
- Must be auditable

**Design choice:** One `authentication_checks` collection where `check_type` discriminates the detail shape. This means:

- Adding "Sanctions Check" = inserting records with `check_type: "sanctions_check"` — zero schema changes
- The frontend TABS array maps 1:1 to `check_type` values
- Cross-check queries ("what's the overall authentication pass rate?") are trivial
- Per-check queries ("fraud check fail rate this month?") use the `check_type` index

### Check Type Registry

| check_type | Source | Trigger | Detail Shape |
|---|---|---|---|
| `account_check` | External API (account validation service) | Automatic on workflow start | Account validity, status, holder name match |
| `duplicate_check` | Internal DB query | Automatic on workflow start | Matching document IDs, similarity scores, match criteria |
| `confirmation_of_payee` | External API (CoP service / Pay.UK) | Automatic on workflow start | Name match result (MATCH / CLOSE_MATCH / NO_MATCH) |
| `signature_validation` | AI (Gemini) + Human (Authenticator) | Manual per-tile (one `signature_validations` record per tile per reference) | Summary of all tiles; per-tile detail in `signature_validations` |
| `fraud_check` | AI/Rules engine / External API | Automatic + manual override | Risk score, triggered rules, velocity data, anomalies |

### Future Checks (plug in without schema changes)

| check_type | Description |
|---|---|
| `sanctions_check` | Screen payee/payer against sanctions lists (OFAC, EU, UN) |
| `aml_check` | Anti-money laundering pattern detection |
| `velocity_check` | Transaction frequency/volume anomaly detection |
| `amount_threshold_check` | Business rule: amounts above X require additional approval |
| `mandate_check` | Verify payment matches account mandate rules |
| `beneficiary_check` | New payee detection, payee history analysis |

---

## 4. Collections Overview

```
11 Collections
══════════════

CORE
  ├── documents                       Lean document record (metadata + summaries)
  ├── workflow_runs                   LangGraph execution state per processing run

AI OUTPUT (processing phase)
  ├── field_extractions               AI extraction attempts → payment fields
  ├── signature_detections            AI detection attempts → found signatures + crops

AUTHENTICATION GATE (multi-check)
  ├── authentication_checks           Generic: one record per check per document
  ├── signature_validations       Detail: per-tile M1-M7 + FIV scoring (signature_validation drill-down)

REFERENCE DATA
  ├── reference_signatures            ISV reference signature blobs + signer metadata

HUMAN INPUT
  ├── feedback                        Human feedback, field corrections, decisions per phase

OBSERVABILITY
  ├── audit_log                       Immutable append-only event log (compliance)
  ├── ai_traces                       Verbose AI responses, thinking, tokens (debugging)

FUTURE
  └── users                           User accounts, roles, preferences
```

---

## 5. Collection Schemas

---

### 5.1 `documents`

**Intentionally lean.** Summaries only — enough to render the document list and know where the document stands. No blobs, no raw AI output, no per-check detail.

```json
{
  "_id": "uuid-string",

  // ── Identity ──
  "source": "manual_upload | network_drive | s3_bucket | email | api",
  "uploaded_by": "keyer@natwest.com",

  // ── Status ──
  "status": "INGESTED | PROCESSING | PENDING_KEYER | PENDING_AUTH | PENDING_VERIFIER | CONFIRMED | REJECTED",

  // ── File ──
  "file": {
    "original_name": "payment_instruction_march.pdf",
    "stored_path": "/data/uploads/abc123.pdf",
    "mime_type": "application/pdf",
    "size_bytes": 245760,
    "page_count": 1,
    "checksum_sha256": "e3b0c44298fc..."
  },

  // ── Denormalized Summaries ──
  "extraction_summary": {
    "creditor_name": "ACME Corporation",
    "debtor_name": "NatWest Holdings",
    "amount": "10000.00",
    "currency": "GBP",
    "payment_date": "2026-03-15",
    "payment_type": "CHAPS",
    "overall_confidence": 0.92,
    "fields_requiring_review": 1,
    "fields_edited_by_human": ["debtor_name"]
  },

  "detection_summary": {
    "signatures_found": 2,
    "signature_types": ["customer", "bank_authenticator"],
    "detection_confidence_avg": 0.91
  },

  // ── Authentication Gate Summary (aggregate of ALL checks) ──
  "authentication_summary": {
    "checks_total": 5,
    "checks_completed": 3,
    "checks_passed": 2,
    "checks_flagged": 1,
    "checks_failed": 0,
    "checks_pending": 2,
    "overall_decision": "PENDING",
    "gate_blocked_by": ["duplicate_check", "fraud_check"],

    "per_check": {
      "account_check":              { "status": "PASS",    "headline": "Account valid and active" },
      "duplicate_check":            { "status": "PENDING", "headline": null },
      "confirmation_of_payee":      { "status": "FLAG",    "headline": "Close match — name differs slightly" },
      "signature_validation":   { "status": "PASS",    "headline": "2/2 signatures validated, lowest FIV: 85.3" },
      "fraud_check":                { "status": "PENDING", "headline": null }
    }
  },

  // ── Workflow Link ──
  "workflow": {
    "thread_id": "doc_abc123",
    "current_step": "auth_review",
    "is_paused": true,
    "run_count": 1
  },

  // ── Status History (embedded — bounded, max ~15 transitions) ──
  "status_history": [
    {
      "from": null,
      "to": "INGESTED",
      "at": "2026-03-03T10:00:00Z",
      "by": "keyer@natwest.com",
      "reason": "Document uploaded"
    }
  ],

  "tags": [],
  "metadata": {},
  "created_at": "2026-03-03T10:00:00Z",
  "updated_at": "2026-03-03T10:35:00Z"
}
```

**Key design:** `authentication_summary.per_check` gives the frontend everything it needs to render tab badges (green tick, yellow warning, red cross, grey pending) **without** fetching `authentication_checks`.

---

### 5.2 `workflow_runs`

LangGraph workflow execution state. One document can have multiple runs (reprocessing).

```json
{
  "_id": "ObjectId",
  "document_id": "uuid-string",
  "thread_id": "doc_uuid-string",
  "run_number": 1,

  "state": {
    "current_step": "auth_review",
    "target_phase": "authentication",
    "is_paused": true,
    "awaiting_approval": true,
    "retry_count": 0,
    "max_retries": 3
  },

  "human_inputs": {
    "keyer": {
      "edited_fields": { "debtor_name": "ACME Corporation" },
      "submitted_at": "2026-03-03T10:20:00Z"
    },
    "authenticator": {
      "checks_reviewed": ["account_check", "signature_validation", "confirmation_of_payee"],
      "checks_overridden": [],
      "submitted_at": "2026-03-03T10:30:00Z"
    },
    "verifier": {
      "decision": null,
      "submitted_at": null
    }
  },

  "node_timings": {
    "extraction":          { "started_at": "...", "completed_at": "...", "duration_ms": 3200 },
    "signature_detection": { "started_at": "...", "completed_at": "...", "duration_ms": 4500 },
    "keyer_review":        { "paused_at": "...", "resumed_at": "...", "wait_duration_ms": 1187000 },
    "auth_checks":         { "started_at": "...", "completed_at": "...", "duration_ms": 8200 },
    "auth_review":         { "paused_at": "...", "resumed_at": null },
    "verifier_review":     { "paused_at": null, "resumed_at": null },
    "completion":          { "completed_at": null }
  },

  // ── Config Snapshot (what rules/thresholds were active) ──
  "config_snapshot": {
    "llm_model": "gemini-3-flash-preview",
    "llm_temperature": 0.0,
    "fiv_version": "1.0",
    "approve_threshold": 80,
    "flag_threshold": 60,
    "extraction_min_confidence": 0.70,
    "max_amount_no_review": 50000,
    "checks_enabled": ["account_check", "duplicate_check", "confirmation_of_payee", "signature_validation", "fraud_check"]
  },

  "errors": [],
  "started_at": "2026-03-03T10:00:05Z",
  "completed_at": null
}
```

---

### 5.3 `field_extractions`

Every AI extraction attempt with full per-field detail.

```json
{
  "_id": "ObjectId",
  "document_id": "uuid-string",
  "run_number": 1,
  "attempt_number": 1,
  "success": true,

  "fields": {
    "creditor_name":     { "value": "ACME Corporation", "confidence": 0.95, "source": "ai", "location": "Page 1, top-right", "bounding_box": { "x1": 0.55, "y1": 0.10, "x2": 0.90, "y2": 0.15, "page": 1 } },
    "creditor_account":  { "value": "12345678", "confidence": 0.98, "source": "ai", "location": "Page 1, line 4", "bounding_box": { "x1": 0.55, "y1": 0.16, "x2": 0.80, "y2": 0.20, "page": 1 } },
    "creditor_sort_code":{ "value": "60-01-01", "confidence": 0.97, "source": "ai", "location": "...", "bounding_box": {} },
    "creditor_bank":     { "value": "Barclays Bank PLC", "confidence": 0.90, "source": "ai", "location": "...", "bounding_box": {} },
    "debtor_name":       { "value": "NatWest Holdings", "confidence": 0.93, "source": "ai", "location": "...", "bounding_box": {} },
    "debtor_account":    { "value": "98765432", "confidence": 0.96, "source": "ai", "location": "...", "bounding_box": {} },
    "debtor_sort_code":  { "value": "60-02-02", "confidence": 0.95, "source": "ai", "location": "...", "bounding_box": {} },
    "debtor_bank":       { "value": "NatWest", "confidence": 0.99, "source": "ai", "location": "...", "bounding_box": {} },
    "amount":            { "value": "10000.00", "confidence": 0.99, "source": "ai", "location": "...", "bounding_box": {} },
    "currency":          { "value": "GBP", "confidence": 0.98, "source": "ai", "location": "...", "bounding_box": {} },
    "payment_type":      { "value": "CHAPS", "confidence": 0.88, "source": "ai", "location": "...", "bounding_box": {} },
    "payment_date":      { "value": "15/03/2026", "confidence": 0.91, "source": "ai", "location": "...", "bounding_box": {} }
  },

  "additional_fields": {
    "form_reference": { "value": "MP-2026-0042", "confidence": 0.95, "location": "Header" },
    "branch_code":    { "value": "601", "confidence": 0.90, "location": "Top-left" },
    "value_date":     { "value": "15/03/2026", "confidence": 0.88, "location": "Payment details" },
    "charges_account":{ "value": "OUR", "confidence": 0.85, "location": "Bottom section" }
  },

  "validation": {
    "passed": true,
    "rules_checked": 8,
    "violations": [],
    "warnings": []
  },

  "human_edits": [
    {
      "field": "debtor_name",
      "original_value": "NatWest Hldgs",
      "original_confidence": 0.72,
      "edited_value": "NatWest Holdings",
      "edited_by": "keyer@natwest.com",
      "edited_at": "2026-03-03T10:18:00Z"
    }
  ],

  "ai_metadata": {
    "model_used": "gemini-3-flash-preview",
    "processing_time_ms": 3200,
    "trace_id": "ObjectId-ref"
  },

  "created_at": "2026-03-03T10:00:08Z"
}
```

---

### 5.4 `signature_detections`

What the AI **found** in the document — signature regions, crops, types. This is the detection phase output. Separate from authentication.

```json
{
  "_id": "ObjectId",
  "document_id": "uuid-string",
  "run_number": 1,
  "attempt_number": 1,
  "success": true,

  "detections": [
    {
      "index": 0,
      "bounding_box": { "x1": 0.10, "y1": 0.75, "x2": 0.45, "y2": 0.90, "page": 1 },
      "page": 1,
      "signature_type": "customer",
      "signer_role": "AUTHORISED_SIGNATORY",
      "signer_name": "Valerie Hando",
      "confidence": 0.93,
      "description": "Signature box, bottom-left quadrant",
      "crop": {
        "image_path": "/data/signatures/abc123_sig_0.png",
        "image_blob": "base64...",
        "mime_type": "image/png",
        "crop_dpi": 300,
        "dimensions": { "width_px": 480, "height_px": 180 }
      }
    },
    {
      "index": 1,
      "bounding_box": { "x1": 0.55, "y1": 0.75, "x2": 0.90, "y2": 0.90, "page": 1 },
      "page": 1,
      "signature_type": "bank_authenticator",
      "signer_role": "BANK_OFFICER",
      "signer_name": null,
      "confidence": 0.88,
      "description": "Signature box, bottom-right quadrant",
      "crop": {
        "image_path": "/data/signatures/abc123_sig_1.png",
        "image_blob": "base64...",
        "mime_type": "image/png",
        "crop_dpi": 300,
        "dimensions": { "width_px": 520, "height_px": 195 }
      }
    }
  ],

  "quality_validation": {
    "all_crops_valid": true,
    "issues": []
  },

  "ai_metadata": {
    "model_used": "gemini-3-flash-preview",
    "detection_passes": 1,
    "processing_time_ms": 4500,
    "trace_id": "ObjectId-ref"
  },

  "created_at": "2026-03-03T10:00:12Z"
}
```

---

### 5.5 `authentication_checks` — The Multi-Check Collection

**This is the core design change.** One record per check type per document run. The `check_type` field discriminates the shape of `details`.

Every check shares a common envelope (status, decision, timing, actor) but has type-specific `details` and `input_data`.

#### Common Envelope (all check types)

```json
{
  "_id": "ObjectId",
  "document_id": "uuid-string",
  "run_number": 1,

  // ── Check Identity ──
  "check_type": "account_check | duplicate_check | confirmation_of_payee | signature_validation | fraud_check",
  "check_version": "1.0",

  // ── Execution ──
  "trigger": "automatic | manual | re_run",
  "attempt_number": 1,

  // ── Result ──
  "status": "PENDING | RUNNING | PASS | FLAG | FAIL | ERROR | SKIPPED | OVERRIDDEN",
  "decision": "APPROVE | FLAG_FOR_REVIEW | REJECT | PENDING",
  "headline": "Short human-readable summary for the UI tab badge",
  "confidence": 0.92,

  // ── Override (human can override any check result) ──
  "override": {
    "overridden": false,
    "original_status": null,
    "original_decision": null,
    "override_reason": null,
    "overridden_by": null,
    "overridden_at": null
  },

  // ── Input Data (what was fed into this check — for audit) ──
  "input_data": {},

  // ── Type-Specific Details ──
  "details": {},

  // ── Timing ──
  "started_at": "2026-03-03T10:20:01Z",
  "completed_at": "2026-03-03T10:20:03Z",
  "processing_time_ms": 1800,

  // ── Actor ──
  "triggered_by": "system | authenticator@natwest.com",
  "completed_by": "system | authenticator@natwest.com",

  // ── AI Metadata (if AI was involved) ──
  "ai_metadata": {
    "model_used": null,
    "trace_id": null
  },

  "created_at": "2026-03-03T10:20:01Z"
}
```

Now here's what `input_data` and `details` look like **per check type**:

---

#### 5.5.1 Account Check

```json
{
  "check_type": "account_check",
  "status": "PASS",
  "decision": "APPROVE",
  "headline": "Account valid and active",
  "confidence": 1.0,

  "input_data": {
    "creditor_account": "12345678",
    "creditor_sort_code": "60-01-01",
    "creditor_name": "ACME Corporation",
    "debtor_account": "98765432",
    "debtor_sort_code": "60-02-02",
    "debtor_name": "NatWest Holdings"
  },

  "details": {
    "creditor": {
      "account_exists": true,
      "account_active": true,
      "account_type": "BUSINESS_CURRENT",
      "holder_name_on_record": "ACME CORPORATION LTD",
      "name_match_score": 0.92,
      "sort_code_valid": true,
      "bank_name": "Barclays Bank PLC",
      "account_opened_date": "2019-06-15",
      "flags": []
    },
    "debtor": {
      "account_exists": true,
      "account_active": true,
      "account_type": "BUSINESS_CURRENT",
      "holder_name_on_record": "NATWEST HOLDINGS PLC",
      "name_match_score": 0.95,
      "sort_code_valid": true,
      "bank_name": "NatWest",
      "flags": []
    },
    "api_response_code": "200",
    "api_provider": "internal_account_service"
  }
}
```

---

#### 5.5.2 Duplicate Check

```json
{
  "check_type": "duplicate_check",
  "status": "FLAG",
  "decision": "FLAG_FOR_REVIEW",
  "headline": "Potential duplicate found — 1 similar payment in last 7 days",
  "confidence": 0.78,

  "input_data": {
    "creditor_account": "12345678",
    "creditor_sort_code": "60-01-01",
    "debtor_account": "98765432",
    "amount": "10000.00",
    "currency": "GBP",
    "payment_date": "2026-03-15",
    "lookback_days": 7
  },

  "details": {
    "duplicates_found": 1,
    "match_criteria": ["same_creditor_account", "same_debtor_account", "same_amount", "within_7_days"],

    "matches": [
      {
        "document_id": "uuid-previous-doc",
        "similarity_score": 0.78,
        "matched_fields": {
          "creditor_account": { "match": true, "this": "12345678", "other": "12345678" },
          "debtor_account":   { "match": true, "this": "98765432", "other": "98765432" },
          "amount":           { "match": true, "this": "10000.00", "other": "10000.00" },
          "currency":         { "match": true, "this": "GBP", "other": "GBP" },
          "payment_date":     { "match": false, "this": "2026-03-15", "other": "2026-03-10", "days_apart": 5 },
          "creditor_name":    { "match": false, "this": "ACME Corporation", "other": "ACME Corp", "name_similarity": 0.89 }
        },
        "other_doc_status": "CONFIRMED",
        "other_doc_created_at": "2026-03-08T14:30:00Z"
      }
    ],

    "rules_applied": {
      "lookback_window_days": 7,
      "min_similarity_threshold": 0.60,
      "exact_match_fields": ["creditor_account", "debtor_account", "amount", "currency"],
      "fuzzy_match_fields": ["creditor_name", "debtor_name"]
    }
  }
}
```

---

#### 5.5.3 Confirmation of Payee (CoP)

```json
{
  "check_type": "confirmation_of_payee",
  "status": "FLAG",
  "decision": "FLAG_FOR_REVIEW",
  "headline": "Close match — registered name differs slightly",
  "confidence": 0.85,

  "input_data": {
    "payee_name_stated": "ACME Corporation",
    "payee_account": "12345678",
    "payee_sort_code": "60-01-01",
    "payment_type": "CHAPS"
  },

  "details": {
    "cop_result": "CLOSE_MATCH",
    "name_on_account": "ACME CORPORATION LIMITED",
    "name_stated": "ACME Corporation",
    "name_match_type": "CLOSE_MATCH",
    "name_similarity_score": 0.88,
    "reason_code": "CLOSE",
    "reason_description": "The name is a close match to the name on the account",

    "account_classification": "BUSINESS",
    "account_type_match": true,

    "cop_provider": "pay_uk",
    "cop_request_id": "cop-req-uuid",
    "cop_response_time_ms": 450
  }
}
```

**CoP result values** (per UK Pay.UK standard):
- `MATCH` — exact or very close match → PASS
- `CLOSE_MATCH` — name differs slightly → FLAG
- `NO_MATCH` — name doesn't match → FAIL
- `ACCOUNT_NOT_FOUND` — account doesn't exist → FAIL
- `NOT_AVAILABLE` — CoP service unavailable → SKIPPED

---

#### 5.5.4 Signature Validation (Summary)

This record summarises the **overall** signature validation result across **all detected signatures**. A document can have 1-N signatures (up to `max_signatures_per_doc` in business config). Each signature is independently validated against an ISV reference, producing **one `signature_validations` record per tile per comparison**. This summary aggregates all of them.

The gate PASS/FLAG/FAIL depends on ALL tiles passing — one failed tile means the whole check fails.

```json
{
  "check_type": "signature_validation",
  "status": "PASS",
  "decision": "APPROVE",
  "headline": "2/2 signatures validated — lowest FIV score: 85.3",
  "confidence": 0.85,

  "input_data": {
    "signatures_detected": 2,
    "signatures_to_validate": 2,
    "isv_account_sort_code": "60-01-01",
    "isv_account_number": "12345678"
  },

  "details": {
    "tiles_total": 2,
    "tiles_validated": 2,
    "tiles_passed": 2,
    "tiles_flagged": 0,
    "tiles_failed": 0,

    "tile_summary": [
      {
        "signature_index": 0,
        "signature_type": "customer",
        "signer_name_detected": "Valerie Hando",
        "reference_sig_id": "SIG001",
        "reference_signer": "MS VALERIE HANDO",
        "fiv_score": 92.3,
        "decision": "APPROVE",
        "confidence_band": "HIGH",
        "vetoed": false,
        "validation_id": "ObjectId-ref-to-signature_validations"
      },
      {
        "signature_index": 1,
        "signature_type": "bank_authenticator",
        "signer_name_detected": null,
        "reference_sig_id": "SIG002",
        "reference_signer": "MR TONY MURPHY",
        "fiv_score": 85.3,
        "decision": "APPROVE",
        "confidence_band": "HIGH",
        "vetoed": false,
        "validation_id": "ObjectId-ref-to-signature_validations"
      }
    ],

    "lowest_fiv_score": 85.3,
    "any_veto": false,
    "fiv_version": "1.0"
  }
}
```

---

#### 5.5.5 Fraud Check

```json
{
  "check_type": "fraud_check",
  "status": "PASS",
  "decision": "APPROVE",
  "headline": "No fraud indicators detected — risk score 12/100",
  "confidence": 0.95,

  "input_data": {
    "creditor_account": "12345678",
    "creditor_sort_code": "60-01-01",
    "creditor_name": "ACME Corporation",
    "debtor_account": "98765432",
    "amount": "10000.00",
    "currency": "GBP",
    "payment_type": "CHAPS"
  },

  "details": {
    "risk_score": 12,
    "risk_band": "LOW",
    "risk_threshold_approve": 30,
    "risk_threshold_flag": 70,

    "rules_evaluated": 15,
    "rules_triggered": 0,
    "triggered_rules": [],

    "velocity": {
      "payments_last_24h": 2,
      "payments_last_7d": 5,
      "total_amount_last_24h": "15000.00",
      "total_amount_last_7d": "42000.00",
      "velocity_anomaly": false,
      "velocity_percentile": 45
    },

    "amount_analysis": {
      "amount": "10000.00",
      "is_round_number": true,
      "exceeds_daily_limit": false,
      "exceeds_weekly_limit": false,
      "daily_limit": 100000,
      "weekly_limit": 500000,
      "amount_anomaly": false,
      "amount_percentile": 62
    },

    "payee_analysis": {
      "is_new_payee": false,
      "first_payment_to_payee": "2025-09-20",
      "total_payments_to_payee": 12,
      "payee_on_watchlist": false,
      "payee_risk_score": 5
    },

    "behavioral_flags": [],

    "model_used": "rule_engine_v1",
    "external_api_provider": null
  }
}
```

**Example of a FLAGGED fraud check:**
```json
{
  "status": "FLAG",
  "decision": "FLAG_FOR_REVIEW",
  "headline": "Elevated risk — unusual amount + new payee",

  "details": {
    "risk_score": 65,
    "risk_band": "MEDIUM",
    "rules_triggered": [
      { "rule_id": "FR-003", "rule_name": "new_payee_high_value", "severity": "MEDIUM", "description": "First payment to this payee exceeds £5,000" },
      { "rule_id": "FR-007", "rule_name": "round_number_anomaly", "severity": "LOW", "description": "Exact round number payment of £50,000" }
    ],
    "velocity": { "velocity_anomaly": true, "velocity_percentile": 95 },
    "payee_analysis": { "is_new_payee": true, "payee_on_watchlist": false }
  }
}
```

---

### 5.6 `signature_validations`

**One record per signature tile per comparison attempt.** If a document has 3 detected signatures, there will be (at least) 3 records here — one for each tile validated against its chosen ISV reference. If the Authenticator re-validates a tile against a different reference, that's a new record (the old one is preserved for audit).

Contains the full M1-M7 forensic metrics and FIV 1.0 scoring. Referenced from `authentication_checks` (check_type=`signature_validation`) via `tile_summary[].validation_id`.

```json
{
  "_id": "ObjectId",
  "document_id": "uuid-string",
  "run_number": 1,
  "check_id": "ObjectId-ref-to-authentication_checks",

  // ── What was compared ──
  "signature_index": 0,
  "attempt_number": 1,

  // ── Questioned Signature (from detection) ──
  "questioned": {
    "blob": "base64...",
    "mime_type": "image/png",
    "signer_name_detected": "Valerie Hando",
    "signature_type": "customer",
    "detection_confidence": 0.93,
    "page": 1
  },

  // ── Reference Signature (from ISV) ──
  "reference": {
    "sig_id": "SIG001",
    "signer_name": "MS VALERIE HANDO",
    "signer_role": "AUTHORISED_SIGNATORY",
    "group_code": "A",
    "blob": "base64...",
    "mime_type": "image/gif",
    "account": { "sort_code": "60-01-01", "account_number": "12345678" }
  },

  // ── Result ──
  "result": {
    "match": true,
    "confidence": 0.923,
    "recommendation": "APPROVE",
    "reasoning": "Strong match across all metrics. Consistent stroke patterns and pressure.",
    "risk_indicators": []
  },

  // ── FIV 1.0 Scoring ──
  "fiv_scoring": {
    "fiv_version": "1.0",
    "base_score": 100.0,
    "final_score": 92.3,
    "decision": "APPROVE",
    "confidence_band": "HIGH",
    "decision_reason": "Score 92.3/100 after 2 penalties totalling -7.7 points",

    "veto": { "vetoed": false, "veto_metric": null, "veto_reason": null },

    "metrics": {
      "M1_global_form":        { "aspect_ratio_reference": 2.35, "aspect_ratio_questioned": 2.42, "aspect_ratio_delta": 0.07, "score": 93.0, "status": "PASS", "notes": "" },
      "M2_line_quality":       { "tremor_detected": false, "hesitation_marks": 0, "quality_score_reference": 88.0, "quality_score_questioned": 85.0, "score": 90.0, "status": "PASS", "notes": "" },
      "M3_slant_angle":        { "slant_angle_reference": 12.5, "slant_angle_questioned": 14.0, "slant_delta_degrees": 1.5, "score": 95.0, "status": "PASS", "notes": "" },
      "M4_baseline_stability": { "drift_reference": 0.02, "drift_questioned": 0.03, "drift_delta": 0.01, "score": 95.0, "status": "PASS", "notes": "" },
      "M5_terminal_strokes":   { "match_status": "MATCH", "markers_matched": ["upward_hook", "trailing_flourish"], "score": 100.0, "status": "PASS", "notes": "" },
      "M6_spacing_density":    { "density_reference": 0.35, "density_questioned": 0.38, "density_delta": 0.03, "score": 92.0, "status": "PASS", "notes": "" },
      "M7_pressure_inference": { "pressure_mean_reference": 120.0, "pressure_mean_questioned": 128.0, "pressure_delta": 8.0, "score": 88.0, "status": "PASS", "notes": "" }
    },

    "penalties": [
      { "metric": "M1", "label": "M1_Shape", "points": -4.0, "reason": "delta=0.07" },
      { "metric": "M7", "label": "M7_Pressure", "points": -3.7, "reason": "pressure_delta=8.0" }
    ],
    "bonuses": [],

    "thresholds_applied": {
      "m1_tolerance": 0.10, "m1_veto": 0.50,
      "m3_tolerance": 5.0, "m3_veto": 45.0,
      "approve_threshold": 80, "flag_threshold": 60
    }
  },

  "validated_by": "authenticator@natwest.com",
  "validated_at": "2026-03-03T10:28:00Z",

  "ai_metadata": {
    "model_used": "gemini-3-flash-preview",
    "processing_time_ms": 5200,
    "trace_id": "ObjectId-ref"
  },

  "created_at": "2026-03-03T10:28:00Z"
}
```

---

### 5.7 `reference_signatures`

ISV reference signature blobs. Shared across documents.

```json
{
  "_id": "ObjectId",
  "sig_id": "SIG001",
  "customer_id": "CUST-001",

  "signer": {
    "name": "MS VALERIE HANDO",
    "role": "AUTHORISED_SIGNATORY",
    "group_code": "A",
    "des_code": 0
  },

  "account": {
    "sort_code": "60-01-01",
    "account_number": "12345678",
    "account_name": "ACME Corporation",
    "account_type": "T9",
    "rule_code": "99",
    "freeform_rule": "Any one to sign"
  },

  "signature_blob": "base64...",
  "blob_mime_type": "image/gif",
  "status": "ACTIVE",
  "verified_flag": true,
  "source": "isv_api | isv_mock | manual_upload",

  "created_at": "2025-01-15T00:00:00Z",
  "updated_at": "2025-01-15T00:00:00Z",
  "expires_at": null
}
```

---

### 5.8 `feedback`

One record per human interaction per phase per document.

```json
{
  "_id": "ObjectId",
  "document_id": "uuid-string",
  "run_number": 1,

  "phase": "keyer | authenticator | verifier",
  "role": "keyer | authenticator | verifier",
  "submitted_by": "keyer@natwest.com",

  "rating": { "thumbs": "up | down", "score": null },
  "comment": "Fixed typo in debtor name. AI missed the branch code.",

  "field_corrections": [
    {
      "field": "debtor_name",
      "original_value": "NatWest Hldgs",
      "corrected_value": "NatWest Holdings",
      "original_confidence": 0.72,
      "original_source": "ai"
    }
  ],

  // ── Check Overrides (authenticator phase) ──
  "check_overrides": [
    {
      "check_type": "duplicate_check",
      "original_status": "FLAG",
      "override_to": "PASS",
      "reason": "Confirmed not a duplicate — different payment instruction reference"
    }
  ],

  "decision": null,
  "rejection_reason": null,
  "returned_from": null,

  "submitted_at": "2026-03-03T10:20:00Z"
}
```

---

### 5.9 `audit_log`

Immutable, append-only. Every significant action.

```json
{
  "_id": "ObjectId",
  "document_id": "uuid-string",

  "event_type": "STATUS_CHANGE | FIELD_EDIT | SIGNATURE_DETECTED | CHECK_COMPLETED | CHECK_OVERRIDDEN | WORKFLOW_START | WORKFLOW_RESUME | DECISION | FEEDBACK_SUBMITTED | DOCUMENT_UPLOADED | DOCUMENT_REPROCESSED | ERROR",

  "actor": {
    "user_id": "authenticator@natwest.com",
    "role": "authenticator",
    "ip_address": "10.0.1.42"
  },

  "details": {},

  "timestamp": "2026-03-03T10:28:00Z"
}
```

**New event types for checks:**

| event_type | details |
|---|---|
| `CHECK_COMPLETED` | `{ "check_type": "account_check", "status": "PASS", "decision": "APPROVE", "processing_time_ms": 1800 }` |
| `CHECK_COMPLETED` | `{ "check_type": "fraud_check", "status": "FLAG", "risk_score": 65, "rules_triggered": 2 }` |
| `CHECK_COMPLETED` | `{ "check_type": "signature_validation", "status": "PASS", "tiles_total": 2, "tiles_passed": 2, "lowest_fiv": 85.3 }` |
| `CHECK_OVERRIDDEN` | `{ "check_type": "duplicate_check", "original_status": "FLAG", "override_to": "PASS", "reason": "Not a duplicate" }` |

---

### 5.10 `ai_traces`

Verbose AI model responses. TTL auto-cleanup.

```json
{
  "_id": "ObjectId",
  "document_id": "uuid-string",
  "run_number": 1,
  "step": "field_extraction | signature_detection | signature_validation | fraud_check | validation",
  "attempt_number": 1,

  "model": {
    "provider": "gemini",
    "model_id": "gemini-3-flash-preview",
    "temperature": 0.0,
    "top_k": 1,
    "top_p": 0.1
  },

  "thinking": {
    "enabled": true,
    "budget": -1,
    "thoughts": ["..."],
    "thoughts_token_count": 342,
    "thinking_budget_used": 4000
  },

  "tokens": {
    "prompt_tokens": 1250,
    "completion_tokens": 480,
    "thinking_tokens": 342,
    "total_tokens": 2072
  },

  "prompt_snapshot": {
    "system_prompt_hash": "sha256:abc...",
    "system_prompt_version": "extraction_v2",
    "user_prompt_preview": "Extract the following..."
  },

  "raw_response": {},
  "processing_time_ms": 3200,
  "created_at": "2026-03-03T10:00:08Z"
}
```

---

### 5.11 `users` (Future)

```json
{
  "_id": "ObjectId",
  "user_id": "keyer@natwest.com",
  "display_name": "John Smith",
  "roles": ["keyer"],
  "department": "Manual Payments Operations",
  "is_active": true,
  "preferences": {
    "default_status_filter": "PENDING_KEYER",
    "items_per_page": 25
  },
  "last_login_at": "2026-03-03T09:00:00Z",
  "created_at": "2026-01-01T00:00:00Z"
}
```

---

## 6. Indexes

```javascript
// ══════════════════════════════════════════
// documents
// ══════════════════════════════════════════
db.documents.createIndex({ "status": 1, "created_at": -1 })
db.documents.createIndex({ "uploaded_by": 1, "created_at": -1 })
db.documents.createIndex({ "workflow.thread_id": 1 }, { unique: true })
db.documents.createIndex({ "created_at": -1 })
db.documents.createIndex({
  "extraction_summary.creditor_name": "text",
  "extraction_summary.debtor_name": "text"
})

// ══════════════════════════════════════════
// workflow_runs
// ══════════════════════════════════════════
db.workflow_runs.createIndex({ "document_id": 1, "run_number": -1 })
db.workflow_runs.createIndex({ "thread_id": 1 }, { unique: true })

// ══════════════════════════════════════════
// field_extractions
// ══════════════════════════════════════════
db.field_extractions.createIndex({ "document_id": 1, "run_number": 1, "attempt_number": -1 })

// ══════════════════════════════════════════
// signature_detections
// ══════════════════════════════════════════
db.signature_detections.createIndex({ "document_id": 1, "run_number": 1, "attempt_number": -1 })

// ══════════════════════════════════════════
// authentication_checks  (THE KEY COLLECTION)
// ══════════════════════════════════════════
db.authentication_checks.createIndex({ "document_id": 1, "check_type": 1, "run_number": 1 })    // Primary lookup
db.authentication_checks.createIndex({ "document_id": 1, "run_number": 1 })                      // All checks for a doc
db.authentication_checks.createIndex({ "check_type": 1, "status": 1, "created_at": -1 })         // Per-check analytics
db.authentication_checks.createIndex({ "check_type": 1, "decision": 1 })                          // Decision analytics
db.authentication_checks.createIndex({ "status": 1, "created_at": -1 })                           // Cross-check dashboard
db.authentication_checks.createIndex({ "triggered_by": 1, "created_at": -1 })                     // User activity

// ══════════════════════════════════════════
// signature_validations (per-tile detail)
// ══════════════════════════════════════════
db.signature_validations.createIndex({ "document_id": 1, "signature_index": 1 })
db.signature_validations.createIndex({ "document_id": 1, "run_number": 1 })
db.signature_validations.createIndex({ "check_id": 1 })
db.signature_validations.createIndex({ "reference.sig_id": 1 })
db.signature_validations.createIndex({ "fiv_scoring.decision": 1 })

// ══════════════════════════════════════════
// reference_signatures
// ══════════════════════════════════════════
db.reference_signatures.createIndex({ "account.sort_code": 1, "account.account_number": 1 })
db.reference_signatures.createIndex({ "sig_id": 1 }, { unique: true })
db.reference_signatures.createIndex({ "customer_id": 1 })

// ══════════════════════════════════════════
// feedback
// ══════════════════════════════════════════
db.feedback.createIndex({ "document_id": 1, "phase": 1 })
db.feedback.createIndex({ "phase": 1, "submitted_at": -1 })
db.feedback.createIndex({ "rating.thumbs": 1, "phase": 1 })
db.feedback.createIndex({ "field_corrections.field": 1 })

// ══════════════════════════════════════════
// audit_log
// ══════════════════════════════════════════
db.audit_log.createIndex({ "document_id": 1, "timestamp": -1 })
db.audit_log.createIndex({ "event_type": 1, "timestamp": -1 })
db.audit_log.createIndex({ "actor.user_id": 1, "timestamp": -1 })
db.audit_log.createIndex({ "timestamp": -1 })

// ══════════════════════════════════════════
// ai_traces
// ══════════════════════════════════════════
db.ai_traces.createIndex({ "document_id": 1, "step": 1, "attempt_number": -1 })
db.ai_traces.createIndex({ "model.model_id": 1, "step": 1 })
db.ai_traces.createIndex({ "created_at": 1 }, { expireAfterSeconds: 7776000 })   // 90-day TTL
```

---

## 7. Relationships & Data Flow Diagram

```
                              ┌─────────────────────────────────┐
                              │           documents              │
                              │  ─────────────────────────────── │
                              │  _id                             │
                              │  status                          │
                              │  file                            │
                              │  extraction_summary              │
                              │  detection_summary               │
                              │  authentication_summary ─────────┼──── per_check { status, headline }
                              │  workflow { thread_id }          │     for each tab badge
                              │  status_history[]                │
                              └──────────────┬──────────────────┘
                                             │ document_id
         ┌──────────┬──────────┬─────────────┼──────────┬──────────┬──────────┐
         │          │          │             │          │          │          │
         ▼          ▼          ▼             ▼          ▼          ▼          ▼
  ┌────────────┐┌──────────┐┌──────────┐┌──────────┐┌────────┐┌────────┐┌───────┐
  │ workflow_  ││ field_   ││signature_││ auth     ││feedback││audit_  ││ai_    │
  │ runs      ││ extract- ││detect-   ││ checks   ││        ││log     ││traces │
  │           ││ ions     ││ions      ││          ││        ││        ││       │
  │ thread_id ││ fields{} ││detect[]  ││ check_   ││ phase  ││event_  ││step   │
  │ state     ││ human_   ││ crops    ││  type    ││ rating ││type    ││tokens │
  │ config_   ││ edits    ││          ││ status   ││ comment││actor   ││raw    │
  │ snapshot  ││          ││          ││ details  ││corrects││details ││       │
  └────────────┘└──────────┘└──────────┘│ override ││overrides│└────────┘└───────┘
                                        └─────┬────┘└────────┘
                                              │
                         check_type = "signature_validation"
                                              │
                                              ▼
                                    ┌──────────────────────┐
                                    │ signature_            │
                                    │ authentications        │         ┌──────────────────┐
                                    │ (per-tile M1-M7       │────────→│ reference_       │
                                    │  FIV 1.0 detail)      │ ref     │ signatures       │
                                    │                       │ sig_id  │                  │
                                    │ questioned blob       │         │ sig_id           │
                                    │ reference blob        │         │ signer           │
                                    │ fiv_scoring           │         │ account          │
                                    │   metrics M1-M7       │         │ signature_blob   │
                                    │   penalties           │         └──────────────────┘
                                    │   thresholds_applied  │
                                    └──────────────────────┘
```

### How Phase 2 (Validation / Authentication Gate) flows:

```
                    ┌─────────────────────────────────────────────────────┐
                    │              AUTHENTICATION GATE                     │
                    │  (5 checks run during PENDING_AUTH phase)            │
                    │                                                     │
                    │   ┌─────────────┐  ┌─────────────┐                 │
                    │   │ Account     │  │ Duplicate   │                 │
                    │   │ Check       │  │ Check       │                 │
 auto-triggered ──────→│ PASS ✓      │  │ FLAG ⚠      │                 │
 on workflow start │   └─────────────┘  └─────────────┘                 │
                    │   ┌─────────────┐  ┌──────────────────────────┐    │
                    │   │ Confirm.    │  │ Signature Validation     │    │
                    │   │ of Payee    │  │ (per-tile, N signatures) │    │
 auto-triggered ──────→│ FLAG ⚠      │  │ PASS ✓ (2/2 tiles)      │◄──── manual per-tile
                    │   └─────────────┘  └──────────────────────────┘    │
                    │   ┌─────────────┐                                  │
                    │   │ Fraud       │                                  │
                    │   │ Check       │                                  │
 auto-triggered ──────→│ PASS ✓      │                                  │
                    │   └─────────────┘                                  │
                    │                                                     │
                    │   GATE RESULT: 3 PASS, 2 FLAG, 0 FAIL              │
                    │   → Authenticator reviews FLAGs, can override       │
                    │   → Clicks "Proceed" when satisfied                 │
                    └─────────────────────────────────────────────────────┘
                                          │
                                          ▼
                                   documents (PENDING_VERIFIER)
```

---

## 8. Query Patterns

### Get all checks for a document (Authenticator landing)
```javascript
db.authentication_checks.find(
  { document_id: docId, run_number: latestRun }
).sort({ check_type: 1 })
// Returns: 5 records (one per check type), each with status + headline
```

### Get per-tile signature detail (when user clicks Signature Validation tab)
```javascript
db.signature_validations.find(
  { document_id: docId, run_number: latestRun }
).sort({ signature_index: 1 })
```

### Document list with authentication gate status
```javascript
db.documents.find(
  { status: "PENDING_AUTH" },
  {
    "file.original_name": 1,
    status: 1,
    extraction_summary: 1,
    "authentication_summary.per_check": 1,
    "authentication_summary.checks_passed": 1,
    "authentication_summary.checks_total": 1,
    created_at: 1
  }
).sort({ created_at: -1 })
```

### Check pass rate by type (analytics dashboard)
```javascript
db.authentication_checks.aggregate([
  { $match: { created_at: { $gte: ISODate("2026-01-01") } } },
  { $group: {
    _id: { check_type: "$check_type", decision: "$decision" },
    count: { $sum: 1 }
  }},
  { $sort: { "_id.check_type": 1, count: -1 } }
])
```

### Override rate by check type
```javascript
db.authentication_checks.aggregate([
  { $match: { "override.overridden": true } },
  { $group: {
    _id: "$check_type",
    override_count: { $sum: 1 },
    override_reasons: { $push: "$override.override_reason" }
  }}
])
```

### Fraud rules triggered most often
```javascript
db.authentication_checks.aggregate([
  { $match: { check_type: "fraud_check", "details.rules_triggered.0": { $exists: true } } },
  { $unwind: "$details.triggered_rules" },
  { $group: {
    _id: "$details.triggered_rules.rule_id",
    rule_name: { $first: "$details.triggered_rules.rule_name" },
    trigger_count: { $sum: 1 }
  }},
  { $sort: { trigger_count: -1 } }
])
```

### Duplicate check — find all flagged duplicates
```javascript
db.authentication_checks.aggregate([
  { $match: { check_type: "duplicate_check", status: "FLAG" } },
  { $project: {
    document_id: 1,
    duplicate_count: "$details.duplicates_found",
    match_doc_ids: "$details.matches.document_id",
    created_at: 1
  }},
  { $sort: { created_at: -1 } }
])
```

### CoP match rate
```javascript
db.authentication_checks.aggregate([
  { $match: { check_type: "confirmation_of_payee" } },
  { $group: {
    _id: "$details.cop_result",
    count: { $sum: 1 }
  }}
])
// Returns: { MATCH: 450, CLOSE_MATCH: 80, NO_MATCH: 15, NOT_AVAILABLE: 5 }
```

---

## 9. Data Lifecycle & Retention

| Collection | Retention | Notes |
|---|---|---|
| `documents` | Permanent | Core business record |
| `workflow_runs` | 1 year → archive | Debugging, can be archived |
| `field_extractions` | Permanent | Audit trail for AI decisions |
| `signature_detections` | Permanent | Audit trail |
| `authentication_checks` | **7 years** | **Regulatory** — all check decisions |
| `signature_validations` | **7 years** | **Regulatory** — signature comparison detail |
| `reference_signatures` | Until revoked | ISV master data |
| `feedback` | Permanent | ML training data |
| `audit_log` | **7 years** | **Regulatory** — full event trail |
| `ai_traces` | **90 days** TTL | High volume, debugging only |
| `users` | Permanent | User management |

---

## 10. Extensibility — Adding New Checks

### To add "Sanctions Check" (example):

**Step 1:** No schema changes. Just insert records:
```python
await db.authentication_checks.insert_one({
    "document_id": doc_id,
    "run_number": 1,
    "check_type": "sanctions_check",
    "check_version": "1.0",
    "trigger": "automatic",
    "status": "PASS",
    "decision": "APPROVE",
    "headline": "No sanctions matches found",
    "details": {
        "lists_checked": ["OFAC_SDN", "EU_CONSOLIDATED", "UN_SANCTIONS", "UK_HMT"],
        "matches_found": 0,
        "closest_match": null,
        "screening_provider": "refinitiv_world_check",
        "screening_id": "scr-uuid"
    },
    ...
})
```

**Step 2:** Add tab in frontend:
```javascript
const TABS = [
    { id: 'account_check', label: 'Account Check', wip: false },
    { id: 'duplicate_check', label: 'Duplicate Check', wip: false },
    { id: 'confirmation_payee', label: 'Confirmation of Payee', wip: false },
    { id: 'signature_validation', label: 'Signature Validation', wip: false },
    { id: 'fraud_check', label: 'Fraud Check', wip: false },
    { id: 'sanctions_check', label: 'Sanctions Check', wip: false },  // NEW
]
```

**Step 3:** Add MCP tool + agent node for the check.

**Step 4:** Update `documents.authentication_summary.per_check` to include the new type.

**That's it.** No new collections, no migration, no schema change.

### The `check_type` acts as a discriminator

```
authentication_checks
├── check_type: "account_check"         → details.creditor, details.debtor
├── check_type: "duplicate_check"       → details.matches[], details.rules_applied
├── check_type: "confirmation_of_payee" → details.cop_result, details.name_similarity_score
├── check_type: "signature_validation"  → details.tile_summary[] (N tiles for N detected signatures)
│                                          └→ drill into signature_validations (1 record per tile)
├── check_type: "fraud_check"           → details.risk_score, details.triggered_rules[]
├── check_type: "sanctions_check"       → details.lists_checked, details.matches_found
├── check_type: "aml_check"            → details.patterns_detected, details.risk_level
├── check_type: "velocity_check"       → details.transaction_count, details.anomaly_detected
└── check_type: "mandate_check"        → details.mandate_rules, details.compliant
```

Each `details` object is type-specific but the **envelope is always the same** — `status`, `decision`, `headline`, `confidence`, `override`, `timing`, `actor`. The frontend can render any check tab generically with the common fields and use `check_type` to switch the detail renderer.

---

## 11. Migration from SQLite

| Current SQLite | MongoDB Collection | Notes |
|---|---|---|
| `documents.extracted_data` | `field_extractions` + `documents.extraction_summary` | Split detail vs summary |
| `documents.signature_result` | `signature_detections` + `signature_validations` + `authentication_checks` | 3-way split: found vs compared vs gate |
| `documents.authentication_result` | `authentication_checks` | Now supports all check types, not just signatures |
| `documents.thinking_traces` | `ai_traces` | Isolated with TTL |
| `documents.feedback` | `feedback` | Per-phase records |
| `document_status_history` table | `documents.status_history[]` | Embedded (bounded) |
| `operations` table | `audit_log` | Enhanced with CHECK_COMPLETED, CHECK_OVERRIDDEN events |
| `checkpoints.db` | MongoDB via `langgraph-checkpoint-mongodb` | Same DB |
