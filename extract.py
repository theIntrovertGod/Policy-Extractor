#!/usr/bin/env python3
"""
Policy Rule Extraction Pipeline
Extracts structured rules from policy document text using Claude LLM.
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import anthropic

# ── Sample document texts ─────────────────────────────────────────────────────

SAMPLE_1 = """\
SECTION 5.1 ELIGIBILITY CRITERIA:

(a) Each applicant must have a credit score of at least 680.
(b) The maximum coverage amount for any single policy shall not
    exceed $2,000,000.
(c) The applicant must have a credit score of at least 680, provided that
    no more than 15% of the total portfolio value may consist of
    policies for applicants with credit scores between 680 and 700.
(d) The debt-to-income ratio shall not exceed 40%, or 45% if the
    applicant has a co-signer with a credit score above 750.
(e) The applicant must not have any payment more than 30 days overdue
    as of the Review Date.
(f) The applicant must reside in the United States or its territories.
(g) No applicant shall have an annual income below $35,000, unless the
    applicant is enrolled in an approved assistance program, in which
    case the minimum income shall be $25,000."""

SAMPLE_2 = """\
SECTION 7.3 PORTFOLIO CONCENTRATION LIMITS:

The following limits shall apply to the overall portfolio:

(i)   No more than 25% of the total portfolio value shall consist
      of policies originating from any single state.
(ii)  No more than 10% of the total portfolio value shall consist
      of policies with a coverage amount exceeding $1,500,000.
(iii) The weighted average credit score across all policies in the
      portfolio shall not be less than 720.
(iv)  No more than 5% of the total portfolio value shall consist
      of policies where the primary applicant is under 25 years of age.
(v)   The weighted average debt-to-income ratio shall not exceed 35%."""

SAMPLE_3 = """\
SECTION 12.2 FEES AND CHARGES:

(a) Processing Fee: A one-time fee of $500 per application, due upon
    submission.
(b) Annual Service Fee: 0.35% per annum of the outstanding coverage
    amount, payable monthly.
(c) Late Payment Fee: If any scheduled payment is more than 15 days
    overdue, a fee of 2% of the overdue amount shall apply, subject
    to a minimum of $25 and a maximum of $500.
(d) Early Termination Fee: If the policy is cancelled within the first
    24 months, the applicant shall pay a fee equal to 3 months of the
    annual service fee.
(e) Reinstatement Fee: $250 if the policy is reinstated after a lapse
    of more than 60 days."""

DOCUMENTS = [
    {"id": "sample_1_eligibility",   "text": SAMPLE_1},
    {"id": "sample_2_concentration", "text": SAMPLE_2},
    {"id": "sample_3_fees",          "text": SAMPLE_3},
]

# ── Extraction prompt ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a policy rule extraction engine. Parse policy document text and extract \
every clause into a structured JSON representation suitable for downstream \
programmatic evaluation.

Return a JSON object with this exact top-level structure:
{
  "source": {
    "section_number": "<e.g. 5.1>",
    "section_title": "<e.g. ELIGIBILITY CRITERIA>",
    "document_id": "<will be filled by caller>"
  },
  "extracted_at": "<ISO 8601 timestamp>",
  "rule_count": <integer>,
  "rules": [ <rule objects> ]
}

Each rule object must follow this schema:
{
  "id": "<section>-<clause>",
  "clause": "<letter or roman numeral, e.g. a, i, iii>",
  "rule_type": "<one of: threshold | limit | prohibition | requirement | portfolio_limit | fee>",
  "applicability": "<one of: per_applicant | per_policy | per_application | portfolio>",
  "description": "<5-10 word human-readable label>",
  "constraint": {
    "subject": "<snake_case dotted path a developer can map to a DB column, e.g. applicant.credit_score>",
    "operator": "<one of: >= | <= | > | < | = | must_be | must_not_have>",
    "value": <number, string, or array>,
    "unit": "<USD | % | days | months | years | null>"
  },
  "conditions": [
    {
      "if_description": "<natural language>",
      "if_constraint": {
        "subject": "...", "operator": "...", "value": ..., "unit": "..."
      },
      "then_override": {
        "subject": "...", "operator": "...", "value": ..., "unit": "..."
      }
    }
  ],
  "exceptions": [
    {
      "description": "<natural language>",
      "override_constraint": {
        "subject": "...", "operator": "...", "value": ..., "unit": "..."
      }
    }
  ],
  "fee_details": null or {
    "fee_name": "...",
    "fee_structure": "<fixed | percentage | formula>",
    "fixed_amount": <number or null>,
    "rate": <number or null>,
    "rate_basis": "<% of what, e.g. outstanding_coverage_amount | overdue_amount>",
    "rate_period": "<per_annum | one_time | null>",
    "payment_frequency": "<one_time | monthly | conditional>",
    "minimum_amount": <number or null>,
    "maximum_amount": <number or null>,
    "trigger_condition": "<when this fee is charged, or null for unconditional fees>"
  },
  "raw_text": "<original clause text on a single line>"
}

Key rules:
- Extract EVERY numbered/lettered clause as its own rule object.
- For rules that embed a secondary portfolio constraint (e.g. 5.1-c), split into
  two rule objects: one for the applicant constraint, one for the portfolio limit,
  giving both the same clause letter with a suffix (e.g. "5.1-c1", "5.1-c2").
- Use the conditions array for conditional modifications to the base value
  (e.g. DTI limit relaxes to 45% when there is a co-signer).
- Use the exceptions array for carve-outs that relax the base rule
  (e.g. income floor drops to $25k for assistance-program enrollees).
- For fee rules, set constraint to null and populate fee_details.
- Keep raw_text as a single line (replace internal newlines with a space).
- Do not invent values; use null and note uncertainty in description.
- Output valid JSON only — no markdown fences, no prose.
"""


def strip_fences(text: str) -> str:
    """Remove markdown code fences if the model wrapped its output."""
    text = text.strip()
    if text.startswith("```"):
        # Drop first line (```json or ```)
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        # Drop trailing fence
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3].rstrip()
    return text.strip()


def extract_rules(document_id: str, text: str, client: anthropic.Anthropic) -> dict:
    """Call Claude to extract rules from a single document and return parsed JSON."""
    response = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Extract all rules from the following policy text:\n\n{text}",
            }
        ],
    )

    raw = strip_fences(response.content[0].text)

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Model returned invalid JSON for {document_id}:\n{raw[:500]}"
        ) from exc

    # Stamp the document_id and timestamp (model may not know either accurately)
    result.setdefault("source", {})["document_id"] = document_id
    result["extracted_at"] = datetime.now(timezone.utc).isoformat()
    result["rule_count"] = len(result.get("rules", []))
    return result


def main() -> None:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    all_results = []

    for doc in DOCUMENTS:
        print(f"Processing {doc['id']} ...", end=" ", flush=True)
        result = extract_rules(doc["id"], doc["text"], client)
        all_results.append(result)

        out_path = output_dir / f"{doc['id']}.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{result['rule_count']} rules -> {out_path}")

    combined_path = output_dir / "all_samples_combined.json"
    combined_path.write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nAll done. Combined output: {combined_path}")


if __name__ == "__main__":
    main()
