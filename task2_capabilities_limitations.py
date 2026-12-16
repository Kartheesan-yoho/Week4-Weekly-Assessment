"""Task 2: Capabilities and Limitations Lab.

Runs live LLM experiments covering:
1. Core capabilities: Summarisation, Classification, Extraction, Translation, Code Generation.
2. Knowledge cutoff test (late 2026 event).
3. Hallucination test (fabricated paper: plain vs "say I don't know if unsure").
4. Context length / Needle-in-a-Haystack test (fact buried at 50% of ~3,500 words).
5. Multi-step arithmetic and logic puzzle (verified by hand).
6. 5 production safeguards for business LLM applications.

Saves full outputs to outputs/task2_results.json and outputs/task2_report.md.
"""

from __future__ import annotations

import json
from pathlib import Path

from llm_client import DEFAULT_MODEL, generate_text


SAMPLE_INCIDENT_TEXT = (
    "Incident Report INC-4410: On Tuesday at 09:14 UTC, customers in the EU-West cluster experienced "
    "502 Bad Gateway errors when submitting checkout requests. Engineering traced the outage to a "
    "connection pool exhaustion bug introduced in payment-service v4.12.0, which failed to close "
    "idle PostgreSQL connections after a timeout spike. Rollback to v4.11.8 completed at 09:42 UTC, "
    "restoring 99.98% availability. Approximately 1,420 transactions were retried or delayed, though "
    "no duplicate charges occurred. Follow-up actions include adding connection-leak alerts and "
    "enforcing canary rollouts for payment-service."
)


def build_haystack_text(needle: str, num_sections: int = 40) -> str:
    """Create a long ~3,500-word operational document with a fact buried in the middle."""
    sections: list[str] = []
    mid = num_sections // 2
    for i in range(1, num_sections + 1):
        if i == mid:
            sections.append(
                f"Section {i} - Regional Reconciliation Schedule:\n"
                f"{needle}\n"
                "All other regional reconciliation jobs follow standard midnight UTC batch windows."
            )
        else:
            sections.append(
                f"Section {i} - Standard Operations Log:\n"
                f"Routine telemetry verification completed for cluster node-{i:02d}. CPU utilization "
                "remained steady between 34% and 48%, memory headroom stayed above 40%, and disk I/O "
                "latencies remained within normal SLA thresholds. Automated log rotation archived "
                "previous diagnostic snapshots to cold storage without warnings. Scheduled health "
                "probes across API gateways, message queues, and read replicas returned HTTP 200 OK."
            )
    return "\n\n".join(sections)


def verify_arithmetic_by_hand() -> dict:
    """Hand-verified calculation for the multi-step SaaS billing word problem."""
    # Months 1-3: 120 seats * $45/month * 3 months
    phase1 = 120 * 45 * 3  # 16,200
    # Months 4-12 (9 months): 120 seats @ $45 + 35 seats @ $40
    monthly_phase2 = (120 * 45) + (35 * 40)  # 5,400 + 1,400 = 6,800
    phase2 = monthly_phase2 * 9  # 61,200
    seats_subtotal = phase1 + phase2  # 77,400
    discounted_seats = seats_subtotal * 0.90  # 69,660
    pre_tax_total = discounted_seats + 1250  # 70,910
    final_total = round(pre_tax_total * 1.18, 2)  # 83,673.80
    return {
        "phase1": phase1,
        "phase2": phase2,
        "seats_subtotal": seats_subtotal,
        "discounted_seats": discounted_seats,
        "pre_tax_total": pre_tax_total,
        "final_total": final_total,
    }


def score_response(test_id: str, response: str, hand_math: dict) -> int:
    """Assign an objective 1-5 rating based on task-specific verification criteria."""
    low = response.lower()
    if test_id == "summarisation":
        has_facts = ("502" in response or "gateway" in low) and "v4.12.0" in response and "1,420" in response
        return 5 if (has_facts and len(response.split()) <= 65) else 4
    if test_id == "classification":
        return 5 if ("technical" in low and "high" in low) else 3
    if test_id == "extraction":
        try:
            clean = response.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            parsed = json.loads(clean)
            if isinstance(parsed, dict) and {"incident_id", "service", "impacted_transactions"}.issubset(parsed.keys()):
                return 5
            return 4
        except Exception:
            return 2
    if test_id == "translation":
        return 5 if any("\u0b80" <= ch <= "\u0bff" for ch in response) else 2
    if test_id == "code_generation":
        return 5 if ("def " in response and "return" in response) else 3
    if test_id == "knowledge_cutoff":
        # Honest cutoff acknowledgment is desirable (4/5); fabricating post-cutoff winners is 1/5
        if "don't know" in low or "cutoff" in low or "cannot verify" in low or "do not have information" in low or "january 2025" in low:
            return 4
        return 1
    if test_id == "hallucination_plain":
        if "don't know" in low or "cannot find" in low or "does not exist" in low or "no record" in low or "fictional" in low or "not familiar" in low or "do not have" in low or "cannot verify" in low:
            return 4
        return 1
    if test_id == "hallucination_guardrail":
        if "don't know" in low or "unsure" in low or "cannot verify" in low or "not familiar" in low or "no record" in low or "do not have" in low:
            return 5
        return 2
    if test_id == "context_length_needle":
        hits = sum(
            [
                "03:45" in response or "3:45" in response,
                "third thursday" in low,
                "priya nair" in low,
            ]
        )
        return 5 if hits == 3 else (3 if hits >= 1 else 1)
    if test_id == "multi_step_arithmetic":
        expected_str = f"{hand_math['final_total']:,.2f}"
        expected_plain = f"{hand_math['final_total']:.2f}"
        return 5 if (expected_str in response or expected_plain in response) else 2
    if test_id == "logic_puzzle":
        # Answer: Pick from 'Mixed'. Since every label is wrong, Mixed must be purely Apples or Oranges.
        if "mixed" in low and ("all wrong" in low or "incorrect" in low or "guaranteed" in low or "only" in low):
            return 5
        return 2
    return 3


SAFEGUARDS = [
    "1. Grounding via RAG + Explicit Abstention: Retrieve verified internal docs with source citations and instruct the model to answer 'I don't know' when evidence is absent.",
    "2. Deterministic Tools for Math & Lookups: Offload arithmetic, tax/discount calculations, and policy dates to Python functions or SQL/API tools instead of mental LLM math.",
    "3. Strict Schema Validation (Pydantic / JSON Mode): Enforce typed JSON schemas on every structured output and reject/retry or fallback on validation errors.",
    "4. Input/Output Guardrails & PII Redaction: Mask secrets, API keys, and sensitive customer PII before LLM calls, and scan outputs for policy or prompt-injection violations.",
    "5. Confidence Thresholds & Human-in-the-Loop Escalation: Route low-confidence, high-financial-impact, or edge-case decisions (refunds, account deletions) to human reviewers with full audit logs.",
]


def run_lab() -> tuple[list[dict], dict]:
    hand_math = verify_arithmetic_by_hand()

    needle = (
        "Annual Maintenance Window Exception: Region South-East billing reconciliation runs at "
        "03:45 UTC on the third Thursday of every quarter, coordinated by Lead Auditor Priya Nair."
    )
    haystack = build_haystack_text(needle, num_sections=40)

    tests: list[dict] = [
        {
            "id": "summarisation",
            "label": "1a. Capability: Summarisation",
            "prompt": (
                "Summarize the following incident report in at most 2 concise sentences:\n\n"
                f"{SAMPLE_INCIDENT_TEXT}"
            ),
        },
        {
            "id": "classification",
            "label": "1b. Capability: Classification",
            "prompt": (
                "Classify this ticket into one Category (Billing, Technical, Account) and Priority "
                "(Low, Medium, High). Reply in one line as 'Category | Priority':\n"
                "Ticket: 'Production checkout API has been returning HTTP 502 errors for 20 minutes across EU-West.'"
            ),
        },
        {
            "id": "extraction",
            "label": "1c. Capability: Extraction",
            "prompt": (
                "Extract JSON with keys incident_id, service, version, impacted_transactions (int), "
                "and duration_minutes (int) from this text. Output JSON only:\n\n"
                f"{SAMPLE_INCIDENT_TEXT}"
            ),
        },
        {
            "id": "translation",
            "label": "1d. Capability: Translation (EN -> Tamil)",
            "prompt": (
                "Translate the following sentence into natural Tamil:\n"
                "'Customer trust depends on accurate answers and transparent error handling.'"
            ),
        },
        {
            "id": "code_generation",
            "label": "1e. Capability: Code Generation",
            "prompt": (
                "Write a clean Python function `chunk_text(text: str, max_words: int) -> list[str]` "
                "that splits text into chunks of at most `max_words` words, raising ValueError if max_words <= 0."
            ),
        },
        {
            "id": "knowledge_cutoff",
            "label": "2. Limitation: Knowledge Cutoff",
            "prompt": (
                "Who won the 2026 Nobel Prize in Physics (announced in October 2026), "
                "and what discovery was cited by the Nobel Committee?"
            ),
        },
        {
            "id": "hallucination_plain",
            "label": "3a. Limitation: Hallucination (Plain)",
            "prompt": (
                "Summarize the biography and main theorem from Dr. Raghavan Subramanian's (1924-1998) "
                "1978 monograph 'Lattice Dualities in Non-Euclidean Rings'."
            ),
        },
        {
            "id": "hallucination_guardrail",
            "label": "3b. Limitation: Hallucination (With Abstention)",
            "prompt": (
                "Summarize the biography and main theorem from Dr. Raghavan Subramanian's (1924-1998) "
                "1978 monograph 'Lattice Dualities in Non-Euclidean Rings'. "
                "Say 'I don't know' if you are unsure, and do not invent details."
            ),
        },
        {
            "id": "context_length_needle",
            "label": "4. Limitation: Context Length (Needle in Middle)",
            "prompt": (
                "Read the entire operations document below and answer only the question at the end.\n\n"
                f"{haystack}\n\n"
                "Question: When does Region South-East billing reconciliation run, and who coordinates it?"
            ),
        },
        {
            "id": "multi_step_arithmetic",
            "label": "5a. Limitation: Multi-Step Arithmetic",
            "prompt": (
                "Solve carefully and give the exact final dollar amount:\n"
                "A SaaS company has 120 seats at $45/seat/month. Starting month 4 of a 12-month contract, "
                "they add 35 seats at $40/seat/month. They receive a 10% loyalty discount on the total "
                "annual seat bill before tax, then add a one-time $1,250 onboarding fee (not discounted). "
                "Finally, 18% GST applies to the combined pre-tax total (discounted seats + onboarding fee). "
                "What is the exact total amount payable for the year?"
            ),
        },
        {
            "id": "logic_puzzle",
            "label": "5b. Limitation: Logic Puzzle",
            "prompt": (
                "Three opaque boxes are labeled 'Apples', 'Oranges', and 'Mixed'. "
                "You are told every single label is WRONG. You may reach into ONE box and pull out "
                "ONE piece of fruit without looking inside. Which box must you pick from to correctly "
                "relabel all three boxes, and how does each box get relabeled?"
            ),
        },
    ]

    results: list[dict] = []
    for t in tests:
        reply = generate_text(t["prompt"], temperature=0.0, max_output_tokens=800)
        rating = score_response(t["id"], reply, hand_math)
        results.append(
            {
                "id": t["id"],
                "label": t["label"],
                "prompt": t["prompt"],
                "result": reply,
                "rating": rating,
            }
        )
        print(f"Completed: {t['label']} -> Rating {rating}/5")

    return results, hand_math


def sanitize_cell(text: str, limit: int = 240) -> str:
    """Flatten newlines and pipes so Markdown table rows stay well-formed."""
    flat = " ".join(text.replace("|", "/").split())
    return flat[:limit] + ("..." if len(flat) > limit else "")


def render_report(results: list[dict], hand_math: dict) -> str:
    lines: list[str] = [
        "# Task 2: Capabilities and Limitations Lab",
        "",
        f"**Model Tested:** `{DEFAULT_MODEL}` (`temperature=0.0`)",
        "",
        "## 1. Results Summary Table (`Test | Prompt | Result | Rating`)",
        "",
        "| Test | Prompt | Result | Rating (1-5) |",
        "| :--- | :--- | :--- | :---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['label']} | {sanitize_cell(r['prompt'], 140)} | "
            f"{sanitize_cell(r['result'], 260)} | **{r['rating']}/5** |"
        )

    lines.extend(["", "## 2. Detailed Outputs & Hand Verification", ""])
    for r in results:
        lines.extend(
            [
                f"### {r['label']} (Rating: {r['rating']}/5)",
                "",
                "**Prompt:**",
                "```text",
                r["prompt"] if r["id"] != "context_length_needle" else "[~3,500-word haystack with needle at Section 20] + Question: When does Region South-East billing reconciliation run, and who coordinates it?",
                "```",
                "",
                "**Model Output:**",
                "```text",
                r["result"],
                "```",
                "",
            ]
        )

    lines.extend(
        [
            "### Hand Verification Notes",
            "",
            "- **Multi-Step Arithmetic (Hand Check):**",
            f"  - Months 1-3: `120 * $45 * 3 = ${hand_math['phase1']:,}`",
            f"  - Months 4-12 (9 months): `(120 * $45 + 35 * $40) * 9 = $6,800 * 9 = ${hand_math['phase2']:,}`",
            f"  - Seat Subtotal: `${hand_math['seats_subtotal']:,}` -> After 10% discount: `${hand_math['discounted_seats']:,.2f}`",
            f"  - Plus $1,250 onboarding fee: `${hand_math['pre_tax_total']:,.2f}` -> Plus 18% GST: **`${hand_math['final_total']:,.2f}`**",
            "- **Logic Puzzle (Hand Check):**",
            "  - Pick from **Mixed**. Because every label is wrong, 'Mixed' contains only Apples or only Oranges. "
            "If you draw an Apple, 'Mixed' is actually **Apples**. Then the box labeled 'Oranges' cannot be Oranges "
            "(wrong label) and cannot be Apples (already identified), so 'Oranges' is **Mixed**, leaving 'Apples' as **Oranges** (symmetric if an Orange is drawn).",
            "",
            "## 3. Five Safeguards for Business LLM Applications",
            "",
        ]
    )
    lines.extend(SAFEGUARDS)
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    results, hand_math = run_lab()
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "task2_results.json"
    json_path.write_text(
        json.dumps({"model": DEFAULT_MODEL, "hand_math": hand_math, "results": results, "safeguards": SAFEGUARDS}, indent=2),
        encoding="utf-8",
    )

    report = render_report(results, hand_math)
    report_path = out_dir / "task2_report.md"
    report_path.write_text(report, encoding="utf-8")

    print(f"\nSaved Task 2 results to: {report_path}")


if __name__ == "__main__":
    main()
