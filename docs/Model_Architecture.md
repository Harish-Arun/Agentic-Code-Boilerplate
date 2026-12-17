# Model Architecture — Extraction and Signature Verification

## 1. Payment Data Extraction

For the data extraction task, **Gemini 2.5 Pro operates as a single end-to-end component**. No ensemble is applied.

The document (PDF) is passed directly to Gemini Vision via a single REST API call. In one inference pass, the model reads the payment instrument and returns a structured JSON response containing all payment fields (creditor name, account number, sort code, amount, payment date, etc.) along with normalised bounding box co-ordinates for each field on the page. There is no secondary model, no voting mechanism, and no aggregation across multiple model runs. A single prompt → single model → single structured response.

---

## 2. Signature Verification

For signature verification, **Gemini 2.5 Pro operates as a single end-to-end vision model**. No ensemble is applied.

The verification pipeline works in two stages, but only the first uses an AI model:

### Stage 1 — AI Analysis (single Gemini call)

Both images — the questioned signature (from the payment instrument) and the reference signature (from the ISV / mandate system) — are submitted together to Gemini Vision in a single prompt. In one inference pass, the model performs visual comparison and simultaneously extracts seven quantitative feature metrics (M1–M7):

| Metric | What it measures |
|--------|-----------------|
| **M1 — Global Form** | Bounding box aspect ratio delta between questioned and reference signatures |
| **M2 — Line Quality** | Pen stroke smoothness; detection of tremor, hesitation marks, or shakiness |
| **M3 — Slant Angle** | Dominant stroke angle (PCA-derived); difference in degrees between the two |
| **M4 — Baseline Stability** | Writing baseline drift and slope variance across the signature |
| **M5 — Terminal Strokes** | Presence and match of distinctive personal quirks — hooks, loops, flourishes, pen lifts |
| **M6 — Spacing & Density** | Ink density ratio (proportion of dark pixels) between the two signatures |
| **M7 — Pressure Inference** | Grayscale intensity as a proxy for pen pressure; mean and variance comparison |

### Stage 2 — Deterministic Scoring Engine (FIV 1.0 — no AI)

The M1–M7 metric values output by Gemini are passed into a deterministic rule-based scoring engine. This is pure algorithmic code — not a second model. The engine applies:

- **Veto checks** — M1 shape mismatch, M3 slant reversal, or M5 complete terminal stroke absence triggers an immediate REJECT with score = 0
- **Weighted penalty deductions** — per metric that exceeds its configured tolerance threshold
- **Final confidence score** (0–100) with a three-band decision: **APPROVE / FLAG / REJECT**

### Summary

The architecture is: **one model (Gemini 2.5 Pro) + one deterministic rule engine**.
No model ensemble, no secondary AI classifier, and no voting across multiple inferences.
