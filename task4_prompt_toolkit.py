"""Task 4: Prompt Engineering Toolkit.

Implements and measures:
1. Ticket classification accuracy across 3 prompt versions stored as files
   (prompts/v1_basic.txt, v2_structured.txt, v3_few_shot.txt) on 15 golden
   tickets at temperature=0.
2. Chain-of-thought evaluation on 5 tricky multi-step word problems with and
   without "think step by step".
3. Sampling diversity comparison: 5 runs each at temperature 0, 0.7, 1.2 and
   top-p 0.3 vs 0.95.
4. Structured resume extraction {name, skills[], years_experience} on 5 golden
   resumes with and without JSON mode, validated strictly with Pydantic.
5. Three deliberately bad prompts rewritten with clear constraints and tested
   live side-by-side.

Outputs results to outputs/task4_results.json and outputs/task4_report.md.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from llm_client import DEFAULT_MODEL, generate_text
from table_utils import format_ascii_table, write_csv


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
PROMPTS_DIR = ROOT_DIR / "prompts"
OUT_DIR = ROOT_DIR / "outputs"


class ResumeExtraction(BaseModel):
    name: str = Field(min_length=1)
    skills: list[str] = Field(min_length=1)
    years_experience: float = Field(ge=0.0)


def parse_ticket_prediction(raw: str) -> tuple[str | None, str | None, bool]:
    """Parse category and priority from LLM output; track whether strict JSON succeeded."""
    text = raw.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            cat = str(obj.get("category", "")).strip().title()
            pri = str(obj.get("priority", "")).strip().title()
            return cat or None, pri or None, True
    except Exception:
        pass

    # Fallback regex extraction for prose/markdown outputs (marks strict_json=False)
    cat_match = re.search(r"\b(Billing|Technical|Account)\b", text, re.IGNORECASE)
    pri_match = re.search(r"\b(Low|Medium|High)\b", text, re.IGNORECASE)
    cat = cat_match.group(1).title() if cat_match else None
    pri = pri_match.group(1).title() if pri_match else None
    return cat, pri, False


def evaluate_ticket_prompts() -> dict:
    """Evaluate v1, v2, v3 prompt templates on the 15-ticket golden set at temp=0."""
    tickets = json.loads((DATA_DIR / "golden_tickets.json").read_text(encoding="utf-8"))
    versions = [
        ("v1_basic", PROMPTS_DIR / "v1_basic.txt"),
        ("v2_structured", PROMPTS_DIR / "v2_structured.txt"),
        ("v3_few_shot", PROMPTS_DIR / "v3_few_shot.txt"),
    ]

    summary: dict[str, dict] = {}
    for name, path in versions:
        template = path.read_text(encoding="utf-8")
        cat_ok = 0
        pri_ok = 0
        joint_ok = 0
        json_ok = 0
        rows: list[dict] = []

        for t in tickets:
            prompt = template.format(ticket_text=t["text"])
            raw = generate_text(prompt, temperature=0.0, max_output_tokens=128)
            pred_cat, pred_pri, is_json = parse_ticket_prediction(raw)

            c_match = pred_cat == t["category"]
            p_match = pred_pri == t["priority"]
            j_match = c_match and p_match

            cat_ok += int(c_match)
            pri_ok += int(p_match)
            joint_ok += int(j_match)
            json_ok += int(is_json)

            rows.append(
                {
                    "id": t["id"],
                    "expected": f"{t['category']} / {t['priority']}",
                    "predicted": f"{pred_cat} / {pred_pri}",
                    "joint_match": j_match,
                    "strict_json": is_json,
                    "raw": raw,
                }
            )

        total = len(tickets)
        summary[name] = {
            "total": total,
            "category_correct": cat_ok,
            "priority_correct": pri_ok,
            "joint_correct": joint_ok,
            "joint_accuracy_pct": round(100.0 * joint_ok / total, 1),
            "strict_json_count": json_ok,
            "rows": rows,
        }
        print(
            f"[Tickets] {name}: joint {joint_ok}/{total} ({summary[name]['joint_accuracy_pct']}%), "
            f"cat {cat_ok}/{total}, pri {pri_ok}/{total}, strict_json {json_ok}/{total}"
        )
    return summary


WORD_PROBLEMS = [
    {
        "id": "WP1",
        "question": (
            "A store marks up a $200 jacket by 25%, then applies a 20% seasonal discount on the "
            "marked-up price, and finally adds 10% sales tax. What is the final price in dollars?"
        ),
        "answer": 220.0,
    },
    {
        "id": "WP2",
        "question": (
            "A snail is at the bottom of a 14-meter well. Each day it climbs up 4 meters, and each "
            "night it slips back 2 meters. On which day number does the snail first reach the top?"
        ),
        "answer": 6.0,
    },
    {
        "id": "WP3",
        "question": (
            "A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. "
            "How many cents does the ball cost?"
        ),
        "answer": 5.0,
    },
    {
        "id": "WP4",
        "question": (
            "Three identical servers take 12 minutes to process 300 batch jobs. At the same rate per "
            "server, how many minutes do 6 servers take to process 900 batch jobs?"
        ),
        "answer": 18.0,
    },
    {
        "id": "WP5",
        "question": (
            "Maya is currently 3 times as old as Leo. In 12 years, Maya will be twice as old as Leo. "
            "How many years old is Leo right now?"
        ),
        "answer": 12.0,
    },
]


def extract_final_number(text: str) -> float | None:
    """Extract numeric answer from FINAL ANSWER tag or last number in output."""
    m = re.search(r"FINAL ANSWER\s*:\s*\$?(-?\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        return float(m.group(1))
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return float(nums[-1]) if nums else None


def evaluate_cot() -> dict:
    """Compare direct answering vs 'think step by step' on 5 word problems."""
    results: dict[str, dict] = {"direct": {"correct": 0, "items": []}, "cot": {"correct": 0, "items": []}}

    for wp in WORD_PROBLEMS:
        direct_prompt = (
            "Answer with ONLY the single final number (no words, no explanation, no steps):\n"
            f"{wp['question']}"
        )
        direct_raw = generate_text(direct_prompt, temperature=0.0, max_output_tokens=32)
        direct_num = extract_final_number(direct_raw)
        direct_ok = direct_num is not None and abs(direct_num - wp["answer"]) < 1e-6
        results["direct"]["correct"] += int(direct_ok)
        results["direct"]["items"].append(
            {
                "id": wp["id"],
                "expected": wp["answer"],
                "predicted": direct_num,
                "correct": direct_ok,
                "raw": direct_raw,
            }
        )

        cot_prompt = (
            "Think step by step and show your calculations carefully, then end with a line in the exact "
            "format 'FINAL ANSWER: <number>'.\n"
            f"{wp['question']}"
        )
        cot_raw = generate_text(cot_prompt, temperature=0.0, max_output_tokens=512)
        cot_num = extract_final_number(cot_raw)
        cot_ok = cot_num is not None and abs(cot_num - wp["answer"]) < 1e-6
        results["cot"]["correct"] += int(cot_ok)
        results["cot"]["items"].append(
            {
                "id": wp["id"],
                "expected": wp["answer"],
                "predicted": cot_num,
                "correct": cot_ok,
                "raw": cot_raw,
            }
        )

    print(
        f"[CoT] Direct: {results['direct']['correct']}/5 | "
        f"Chain-of-Thought: {results['cot']['correct']}/5"
    )
    return results


def evaluate_sampling() -> dict:
    """Run one creative prompt 5 times across temperature and top-p settings."""
    creative_prompt = (
        "Write a punchy, imaginative 2-sentence launch tagline and micro-pitch for BrewMind, "
        "an AI-powered smart coffee mug."
    )

    configs = [
        ("temp_0.0", {"temperature": 0.0, "top_p": 0.95}),
        ("temp_0.7", {"temperature": 0.7, "top_p": 0.95}),
        ("temp_1.2", {"temperature": 1.2, "top_p": 0.95}),
        ("top_p_0.3_temp_1.0", {"temperature": 1.0, "top_p": 0.3}),
        ("top_p_0.95_temp_1.0", {"temperature": 1.0, "top_p": 0.95}),
    ]

    sampling_results: dict[str, dict] = {}
    for label, params in configs:
        outputs: list[str] = []
        for _ in range(5):
            txt = generate_text(
                creative_prompt,
                temperature=params["temperature"],
                top_p=params["top_p"],
                max_output_tokens=120,
            )
            outputs.append(txt)

        unique_outputs = len(set(outputs))
        vocab = set()
        for o in outputs:
            vocab.update(re.findall(r"[a-zA-Z']+", o.lower()))

        sampling_results[label] = {
            "params": params,
            "unique_outputs": unique_outputs,
            "unique_word_count": len(vocab),
            "outputs": outputs,
        }
        print(
            f"[Sampling] {label}: {unique_outputs}/5 unique responses, "
            f"{len(vocab)} unique vocabulary words"
        )
    return {"prompt": creative_prompt, "runs": sampling_results}


def evaluate_structured_extraction() -> dict:
    """Extract {name, skills[], years_experience} with and without JSON mode; validate with Pydantic."""
    resumes = json.loads((DATA_DIR / "golden_resumes.json").read_text(encoding="utf-8"))

    plain_results: list[dict] = []
    plain_invalid = 0
    plain_exact_years = 0

    json_mode_results: list[dict] = []
    json_mode_invalid = 0
    json_mode_exact_years = 0

    for item in resumes:
        # 1. Without JSON mode (plain text prompt, no response_mime_type / response_schema)
        plain_prompt = (
            "Extract the candidate's name, technical skills list, and years_experience from this bio. "
            "Format the output as JSON with keys name, skills, years_experience.\n\n"
            f"{item['paragraph']}"
        )
        raw_plain = generate_text(plain_prompt, temperature=0.0, max_output_tokens=256)
        plain_error = None
        plain_parsed = None
        try:
            # Strict parse without stripping markdown wrappers (shows raw format fragility)
            data = json.loads(raw_plain)
            validated = ResumeExtraction.model_validate(data)
            plain_parsed = validated.model_dump()
            if abs(validated.years_experience - item["expected"]["years_experience"]) < 1e-6:
                plain_exact_years += 1
        except (json.JSONDecodeError, ValidationError, Exception) as exc:
            plain_invalid += 1
            plain_error = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"

        plain_results.append(
            {
                "id": item["id"],
                "valid": plain_error is None,
                "error": plain_error,
                "parsed": plain_parsed,
                "raw": raw_plain,
            }
        )

        # 2. With JSON mode + Pydantic response_schema
        schema_prompt = (
            "Extract the candidate's full name, technical skills (exclude hobbies or soft traits), "
            "and total years_experience as a numeric float (convert months to years if needed, e.g., 18 months = 1.5).\n\n"
            f"{item['paragraph']}"
        )
        raw_json = generate_text(
            schema_prompt,
            temperature=0.0,
            max_output_tokens=256,
            response_mime_type="application/json",
            response_schema=ResumeExtraction,
        )
        json_error = None
        json_parsed = None
        try:
            validated_j = ResumeExtraction.model_validate_json(raw_json)
            json_parsed = validated_j.model_dump()
            if abs(validated_j.years_experience - item["expected"]["years_experience"]) < 1e-6:
                json_mode_exact_years += 1
        except (ValidationError, Exception) as exc:
            json_mode_invalid += 1
            json_error = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"

        json_mode_results.append(
            {
                "id": item["id"],
                "valid": json_error is None,
                "error": json_error,
                "parsed": json_parsed,
                "raw": raw_json,
            }
        )

    print(
        f"[Extraction] Plain: {plain_invalid}/5 invalid Pydantic/JSON | "
        f"JSON Mode: {json_mode_invalid}/5 invalid Pydantic/JSON"
    )
    return {
        "total": len(resumes),
        "plain_invalid_count": plain_invalid,
        "plain_exact_years_count": plain_exact_years,
        "json_mode_invalid_count": json_mode_invalid,
        "json_mode_exact_years_count": json_mode_exact_years,
        "plain_results": plain_results,
        "json_mode_results": json_mode_results,
    }


BAD_TO_GOOD_PROMPTS = [
    {
        "title": "1. Customer Apology Email",
        "bad_prompt": "write email to customer about delay",
        "good_prompt": (
            "Role: Senior Customer Success Manager at CloudShip.\n"
            "Task: Write a 3-sentence apology email to enterprise customer Priya Nair regarding a "
            "4-hour shipping API outage today.\n"
            "Constraints: Acknowledge the root cause was resolved, offer a $50 service credit on the "
            "next invoice, keep an empathetic professional tone, and include no placeholders like [Name].\n"
            "Output Format: Subject line followed by the email body."
        ),
        "why_better": "Replaces a vague 6-word request with specific persona, audience, facts, credit resolution, length limit, and zero bracketed placeholders.",
    },
    {
        "title": "2. Password Validator Function",
        "bad_prompt": "make a function to check password",
        "good_prompt": (
            "Write a Python 3.12 function `validate_password(password: str) -> tuple[bool, list[str]]` "
            "that checks: (1) length >= 12, (2) at least one uppercase letter, (3) one lowercase letter, "
            "(4) one digit, (5) one special character from '!@#$%^&*'. Return `(True, [])` if valid, or "
            "`(False, reasons)` listing every failed rule. Include a concise docstring and no extra prose."
        ),
        "why_better": "Eliminates language ambiguity, defines an exact typed signature and return contract, enumerates concrete rules, and suppresses filler text.",
    },
    {
        "title": "3. Invoice Data Extraction",
        "bad_prompt": "get all important info from this invoice quickly maybe table or json idk: 'Invoice #991, Date: 2026-11-10, Vendor: Acme Cloud, Amount: $420.50, Tax: $32.10'",
        "good_prompt": (
            "Extract invoice fields from the text below into a single valid JSON object with exact keys: "
            "`invoice_id` (string), `date` (YYYY-MM-DD string), `vendor` (string), `total_usd` (float), "
            "`tax_usd` (float), and `po_number` (string or null if missing). Output JSON only.\n"
            "Text: 'Invoice #991, Date: 2026-11-10, Vendor: Acme Cloud, Amount: $420.50, Tax: $32.10'"
        ),
        "why_better": "Removes conflicting format instructions ('table or json idk'), defines exact keys, types, and null-handling for missing values.",
    },
]


def evaluate_bad_prompt_rewrites() -> list[dict]:
    """Run 3 deliberately bad prompts vs rewritten structured prompts."""
    comparisons: list[dict] = []
    for item in BAD_TO_GOOD_PROMPTS:
        bad_out = generate_text(item["bad_prompt"], temperature=0.0, max_output_tokens=220)
        good_out = generate_text(item["good_prompt"], temperature=0.0, max_output_tokens=260)
        comparisons.append(
            {
                "title": item["title"],
                "bad_prompt": item["bad_prompt"],
                "bad_output": bad_out,
                "good_prompt": item["good_prompt"],
                "good_output": good_out,
                "why_better": item["why_better"],
            }
        )
        print(f"[Rewrite] Completed: {item['title']}")
    return comparisons


def export_tables(
    ticket_eval: dict,
    cot_eval: dict,
    sampling_eval: dict,
    extraction_eval: dict,
    rewrites: list[dict],
) -> list[Path]:
    """Export all Task 4 evaluation results to structured CSV tables."""
    saved: list[Path] = []
    file_map = {
        "v1_basic": "prompts/v1_basic.txt",
        "v2_structured": "prompts/v2_structured.txt",
        "v3_few_shot": "prompts/v3_few_shot.txt",
    }

    # 1a. Ticket accuracy summary table
    t_acc_headers = [
        "Prompt_Version",
        "File",
        "Category_Correct",
        "Priority_Correct",
        "Joint_Exact_Match",
        "Total",
        "Joint_Accuracy_Pct",
        "Strict_JSON_Compliance",
    ]
    t_acc_rows = []
    t_pred_headers = ["Prompt_Version", "Ticket_ID", "Expected", "Predicted", "Joint_Match", "Strict_JSON"]
    t_pred_rows = []
    for key in ["v1_basic", "v2_structured", "v3_few_shot"]:
        s = ticket_eval[key]
        t_acc_rows.append(
            [
                key,
                file_map[key],
                s["category_correct"],
                s["priority_correct"],
                s["joint_correct"],
                s["total"],
                s["joint_accuracy_pct"],
                f"{s['strict_json_count']}/{s['total']}",
            ]
        )
        for r in s["rows"]:
            t_pred_rows.append([key, r["id"], r["expected"], r["predicted"], r["joint_match"], r["strict_json"]])

    saved.append(write_csv(OUT_DIR / "task4_ticket_accuracy.csv", t_acc_headers, t_acc_rows))
    saved.append(write_csv(OUT_DIR / "task4_ticket_predictions.csv", t_pred_headers, t_pred_rows))

    # 2. Chain-of-Thought table
    cot_headers = ["Problem_ID", "Expected", "Direct_Answer", "Direct_Correct", "CoT_Answer", "CoT_Correct"]
    cot_rows = [
        [d["id"], d["expected"], d["predicted"], d["correct"], c["predicted"], c["correct"]]
        for d, c in zip(cot_eval["direct"]["items"], cot_eval["cot"]["items"])
    ]
    saved.append(write_csv(OUT_DIR / "task4_cot_comparison.csv", cot_headers, cot_rows))

    # 3. Sampling table
    samp_headers = [
        "Setting",
        "Temperature",
        "Top_P",
        "Unique_Outputs_of_5",
        "Unique_Vocab_Words",
        "Run_1",
        "Run_2",
        "Run_3",
        "Run_4",
        "Run_5",
    ]
    samp_rows = []
    for label, info in sampling_eval["runs"].items():
        p = info["params"]
        samp_rows.append(
            [
                label,
                p["temperature"],
                p["top_p"],
                info["unique_outputs"],
                info["unique_word_count"],
                *[" ".join(o.split()) for o in info["outputs"]],
            ]
        )
    saved.append(write_csv(OUT_DIR / "task4_sampling_comparison.csv", samp_headers, samp_rows))

    # 4. Resume extraction table
    resumes = json.loads((DATA_DIR / "golden_resumes.json").read_text(encoding="utf-8"))
    ext_headers = [
        "Resume_ID",
        "Plain_Valid",
        "Plain_Error",
        "JSON_Mode_Valid",
        "Extracted_Name",
        "Extracted_Skills",
        "Extracted_Years_Experience",
        "Expected_Years_Experience",
    ]
    ext_rows = []
    for pr, jr, gold in zip(
        extraction_eval["plain_results"],
        extraction_eval["json_mode_results"],
        resumes,
    ):
        parsed = jr["parsed"] or {}
        ext_rows.append(
            [
                pr["id"],
                "Yes" if pr["valid"] else "No",
                pr["error"] or "Valid",
                "Yes" if jr["valid"] else "No",
                parsed.get("name", ""),
                ", ".join(parsed.get("skills", [])),
                parsed.get("years_experience", ""),
                gold["expected"]["years_experience"],
            ]
        )
    saved.append(write_csv(OUT_DIR / "task4_resume_extraction.csv", ext_headers, ext_rows))

    # 5. Prompt rewrites table
    rw_headers = ["Case", "Bad_Prompt", "Bad_Output", "Rewritten_Prompt", "Improved_Output", "Why_Better"]
    rw_rows = [
        [
            rw["title"],
            rw["bad_prompt"],
            " ".join(rw["bad_output"].split()),
            " ".join(rw["good_prompt"].split()),
            " ".join(rw["good_output"].split()),
            rw["why_better"],
        ]
        for rw in rewrites
    ]
    saved.append(write_csv(OUT_DIR / "task4_prompt_rewrites.csv", rw_headers, rw_rows))

    print("\n=== Task 4.1: Ticket Classification Accuracy (N=15, temp=0.0) ===")
    print(format_ascii_table(t_acc_headers, t_acc_rows))
    print("\n=== Task 4.2: Chain-of-Thought Evaluation (N=5, temp=0.0) ===")
    print(format_ascii_table(cot_headers, cot_rows))
    print("\n=== Task 4.3: Sampling Comparison (5 runs each) ===")
    print(format_ascii_table(samp_headers[:6], [r[:6] for r in samp_rows], max_col_width=40))
    print("\n=== Task 4.4: Structured Resume Extraction (N=5) ===")
    print(format_ascii_table(ext_headers, ext_rows, max_col_width=32))
    print("\n=== Task 4.5: Bad Prompt Rewrites ===")
    print(format_ascii_table(["Case", "Bad_Prompt", "Why_Better"], [[r[0], r[1], r[5]] for r in rw_rows], max_col_width=50))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 4: Prompt Engineering Toolkit")
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Re-export CSV tables from existing outputs/task4_results.json without calling API.",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results_json_path = OUT_DIR / "task4_results.json"

    if args.export_only and results_json_path.exists():
        payload = json.loads(results_json_path.read_text(encoding="utf-8"))
        ticket_eval = payload["ticket_classification"]
        cot_eval = payload["chain_of_thought"]
        sampling_eval = payload["sampling"]
        extraction_eval = payload["structured_extraction"]
        rewrites = payload["prompt_rewrites"]
    else:
        ckpt_path = OUT_DIR / "task4_checkpoint.json"
        ckpt: dict = {}
        if ckpt_path.exists():
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))

        def save_ckpt() -> None:
            ckpt_path.write_text(json.dumps(ckpt, indent=2), encoding="utf-8")

        if "ticket_classification" not in ckpt:
            ckpt["ticket_classification"] = evaluate_ticket_prompts()
            save_ckpt()
        if "chain_of_thought" not in ckpt:
            ckpt["chain_of_thought"] = evaluate_cot()
            save_ckpt()
        if "sampling" not in ckpt:
            ckpt["sampling"] = evaluate_sampling()
            save_ckpt()
        if "structured_extraction" not in ckpt:
            ckpt["structured_extraction"] = evaluate_structured_extraction()
            save_ckpt()
        if "prompt_rewrites" not in ckpt:
            ckpt["prompt_rewrites"] = evaluate_bad_prompt_rewrites()
            save_ckpt()

        ticket_eval = ckpt["ticket_classification"]
        cot_eval = ckpt["chain_of_thought"]
        sampling_eval = ckpt["sampling"]
        extraction_eval = ckpt["structured_extraction"]
        rewrites = ckpt["prompt_rewrites"]

        payload = {
            "model": DEFAULT_MODEL,
            "ticket_classification": ticket_eval,
            "chain_of_thought": cot_eval,
            "sampling": sampling_eval,
            "structured_extraction": extraction_eval,
            "prompt_rewrites": rewrites,
        }
        results_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if ckpt_path.exists():
            ckpt_path.unlink()

    saved = export_tables(ticket_eval, cot_eval, sampling_eval, extraction_eval, rewrites)
    print("\nSaved Task 4 CSV tables:")
    for p in saved:
        print(f" - {p}")


if __name__ == "__main__":
    main()
