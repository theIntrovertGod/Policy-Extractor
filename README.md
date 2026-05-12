# Policy Rule Extraction Pipeline

A pipeline that extracts structured, machine-readable rules from natural-language policy documents using Claude (Anthropic LLM).

---

## How to Run

### Prerequisites
- Python 3.9+
- An Anthropic API key

### Setup

```bash
pip install anthropic
```

### Set API key

```bash
# Mac/Linux
export ANTHROPIC_API_KEY=your_key_here

# Windows
set ANTHROPIC_API_KEY=your_key_here
```

### Run

```bash
python extract.py
```

Output JSON files are written to the `output/` directory:
- `output/sample_1_eligibility.json`
- `output/sample_2_concentration.json`
- `output/sample_3_fees.json`
- `output/all_samples_combined.json`

---

## Approach and Design Decisions

### Why LLM, not regex or rule-based parsing?

Policy text is written by lawyers, not engineers. The three samples alone demonstrate the variety:

- Section 5.1 uses lettered clauses `(a), (b) ...`
- Section 7.3 uses roman numerals `(i), (ii) ...`
- Section 12.2 uses fee names before clauses: `Processing Fee: ...`
- Rules embed conditions mid-sentence: *"shall not exceed 40%, or 45% if the applicant has a co-signer..."*

A regex approach would need a separate pattern for every document structure, and would completely miss conditional logic or exceptions buried in prose. It breaks the moment the document format changes slightly.

A pure regex approach would capture ~60% of simple thresholds but would fail entirely on:
- Clause `5.1-d` (conditional DTI limit)
- Clause `5.1-g` (exception for assistance program enrollees)
- Clause `12.2-d` (formula fee referencing another fee)

**An LLM reads the text the same way an analyst does** — understanding intent, not just pattern-matching. With a well-designed prompt, it reliably extracts both the base rule and its conditions/exceptions in one pass.

### Why Claude specifically?

Claude (Opus) follows complex structured output instructions reliably. The prompt asks for a specific nested JSON schema — model had to extract subject, operator, value, unit, conditions, and exceptions simultaneously. Claude produces valid JSON consistently without a JSON-mode API.

### Schema design

The schema is designed for a downstream system that needs to **programmatically evaluate rules against applicants or portfolios**, not just display them.

Key decisions:

| Field | Rationale |
|-------|-----------|
| `constraint.subject` | Dotted snake_case path (e.g. `applicant.credit_score`) maps directly to a database column. A downstream engine can evaluate `row["credit_score"] >= 680` without NLP. |
| `constraint.operator` | Explicit operator (`>=`, `<=`, `must_be`) makes rules evaluable in code. |
| `conditions[]` | Conditional overrides (e.g. DTI relaxes to 45% with co-signer) are first-class, not buried in a text blob. |
| `exceptions[]` | Carve-outs (e.g. income floor drops for assistance program) are separated from the base rule so a system can check eligibility in layers. |
| `fee_details` | Fee rules have a fundamentally different shape — they define a calculation, not a pass/fail threshold. Separate structure keeps the schema clean. |
| `raw_text` | Always preserved for human audit and dispute resolution. |
| `rule_type` | Categorical enum lets downstream filter by type: run all `threshold` checks first, then `portfolio_limit` checks. |

**One design choice worth noting:** Clause `5.1-c` contains both an applicant-level constraint and a portfolio-level constraint in a single sentence. I split these into `5.1-c1` and `5.1-c2` so each object represents exactly one enforceable rule. A system should not need to parse a single JSON object to enforce two different things.

---

## What the LLM Does Well — and Where It Struggles

### Does well

**Complex conditional logic (5.1-d)**
> *"The debt-to-income ratio shall not exceed 40%, or 45% if the applicant has a co-signer with a credit score above 750."*

This is one sentence with two thresholds, each valid under different conditions. The LLM correctly identifies the base rule (40%) and the conditional override (45% if cosigner credit score > 750), and populates the `conditions` array. A regex would extract only the first number it finds.

**Exception carve-outs (5.1-g)**
> *"No applicant shall have an annual income below $35,000, unless the applicant is enrolled in an approved assistance program, in which case the minimum income shall be $25,000."*

The LLM correctly maps `$35,000` as the base minimum and `$25,000` as the exception value, and correctly identifies the exception condition. It does not confuse which threshold applies to which case.

**Format-agnostic extraction (all samples)**
The LLM handles lettered clauses, roman numerals, and fee-name-prefixed clauses without any structural changes to the prompt or code.

**Embedding semantics into schema fields (all samples)**
When asked to produce `applicant.credit_score`, `portfolio.weighted_avg_dti_ratio` etc., it correctly infers the semantic subject of each rule from natural language.

### Struggles

**Dual-constraint clauses (5.1-c)**
> *"The applicant must have a credit score of at least 680, provided that no more than 15% of the total portfolio value may consist of policies for applicants with credit scores between 680 and 700."*

Without explicit instruction, the LLM treats this as one rule. It may model only the applicant constraint and bury the portfolio limit in a `conditions` entry — which is semantically wrong since the portfolio limit applies globally, not just when evaluating a specific applicant. The prompt must explicitly instruct it to split dual-constraint clauses. Even then, the split is sometimes inconsistent.

**Cross-referencing fees (12.2-d)**
> *"...a fee equal to 3 months of the annual service fee."*

The LLM cannot resolve this formula without knowing what "annual service fee" evaluates to (0.35% × outstanding balance ÷ 12). It correctly flags `formula` as the fee structure but cannot compute the numeric value — it just describes the formula in text. A production system would need a resolution step.

**Non-determinism in field names**
If you run the same document twice, the `subject` field may vary: `applicant.credit_score` vs `credit_score` vs `applicant.creditScore`. This is the core reliability problem with LLM extraction — the output schema is only as stable as the prompt.

**Confidence is invisible**
The model does not tell you when it is guessing. For ambiguous clauses (e.g. "as of the Review Date" in 5.1-e — what date exactly?), it picks an interpretation silently. There is no uncertainty score.

---

## How to Evaluate Accuracy at Scale (500 Documents)

The core challenge: ground truth is expensive to create.

### Step 1 — Build a ground truth dataset
Have domain experts (compliance analysts) annotate 50–100 documents manually using a structured form that mirrors the JSON schema. This becomes the gold standard.

For the remaining documents, use the LLM output as a starting point and have annotators correct it — this is faster than annotating from scratch (correction is 3–5x faster than creation).

### Step 2 — Define evaluation metrics

**Field-level precision and recall** (most important):
- For each extracted rule, check if `constraint.subject`, `operator`, `value`, and `unit` match ground truth exactly.
- Precision = correct extractions / total extractions
- Recall = correct extractions / total rules in document

**Schema validity**: Every output should pass a JSON schema validator. Malformed outputs = 0 score, not partial credit.

**Clause coverage**: Did the model extract the right number of rules? Missing rules (low recall) are more dangerous than extra rules (low precision) in a compliance context.

**Condition/exception fidelity**: Separately score whether conditions and exceptions were captured, since these are the hardest and highest-stakes parts.

### Step 3 — Track error categories
- Missed clause (recall failure)
- Wrong value extracted
- Wrong operator (>= vs >)
- Missing condition/exception
- Hallucinated rule (precision failure)

This breakdown tells you whether to fix the prompt, add post-processing validation, or flag certain document types for human review.

### Step 4 — Regression testing
Every prompt change gets run against the full annotated set before deployment. Track metric trends over time, not just point-in-time accuracy.

---

## What I Would Change for a Production System

**1. Structured output / JSON mode**
Use the Anthropic API's structured output feature (or a library like `instructor`) to guarantee the response matches the schema. Currently, the script strips markdown fences and hopes for valid JSON. That works for demos, not for production.

**2. Validation layer**
After extraction, run a schema validator and a set of domain rules:
- All `value` fields in numeric constraints must be numbers
- `operator` must be one of the allowed enum values
- Fee rules must have `fee_details` populated and `constraint` null

Invalid outputs get flagged for human review instead of silently passed downstream.

**3. Confidence scoring and human-in-the-loop**
For complex clauses (conditions, exceptions, formula fees), add a second LLM call that asks: *"Is this extraction correct? What is your confidence?"* Route low-confidence extractions to an analyst queue.

**4. Document chunking strategy**
Real policy documents can be 200+ pages. Chunk by section using a heading detector, extract section by section, then merge. Feeding 200 pages into one prompt both exceeds context limits and degrades accuracy.

**5. Prompt versioning and A/B testing**
The prompt is the core artifact, not the code. Version control it separately. Run challenger prompts against the evaluation set before promoting. Track which prompt version produced each extracted rule.

**6. Cost and latency management**
`claude-opus-4-6` is accurate but expensive. Route simple, well-structured sections (like fee schedules) to a cheaper/faster model. Reserve Opus for complex eligibility rules with nested conditions.

**7. Audit trail**
Store the raw LLM response alongside the parsed output, plus the model version, prompt version, and timestamp. When a rule is disputed 6 months later, you need to know exactly what the model saw and said.

---

## Bonus: Evaluation Approach

I did not have a pre-existing ground truth dataset for these 3 samples, so I cannot report numeric precision/recall here.

**How I would create one:**

1. Treat my own extractions as "candidate ground truth" — I manually verified each extracted rule against the source text.
2. Define "correct" at the field level: a rule extraction is correct if `rule_type`, `constraint.subject`, `constraint.operator`, `constraint.value`, and `constraint.unit` all match.
3. For conditions and exceptions, score them as a set: did the model capture all of them? Did it add any that don't exist?

**What I expect to find:**
- Simple threshold rules (5.1-a, 5.1-b, all of 7.3): near-perfect precision and recall
- Conditional rules (5.1-d): high recall, occasional operator confusion (> vs >=)
- Dual-constraint clauses (5.1-c): recall ~70% without explicit split instruction in prompt
- Formula fees (12.2-d): correct structure, but `fixed_amount` will always be null since it requires resolution
