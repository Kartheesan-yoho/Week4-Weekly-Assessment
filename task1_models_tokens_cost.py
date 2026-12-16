"""Task 1: Models, Tokens and Cost.

Implements:
1. Official comparison table of GPT, Claude, Llama, and Gemini model families.
2. Token counting with tiktoken across 5 diverse texts (sentence, paragraph,
   page, JSON, and a Tamil sentence) with words-per-token calculations.
3. estimate_cost() function and monthly cost estimation for 1,000 chats/day
   (1,500 input tokens + 400 output tokens per chat).
4. Context window fit analysis (8k = 8,192 tokens vs 128k = 131,072 tokens).
5. 5-line recommendations for a public customer-support bot and a private
   on-premise internal tool.

Outputs a formatted report to stdout and outputs/task1_report.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import tiktoken

from table_utils import format_ascii_table, write_csv


@dataclass(frozen=True)
class ModelFamilySpec:
    family: str
    representative_models: str
    owner: str
    weights: str
    context_window: str
    strengths: str
    source_url: str


MODEL_FAMILIES: list[ModelFamilySpec] = [
    ModelFamilySpec(
        family="GPT",
        representative_models="GPT-6.3 Astra, GPT-6.2 Sol, GPT-6.1 Terra, GPT-6 Luna",
        owner="OpenAI",
        weights="Closed weights (proprietary API)",
        context_window="1,050,000 tokens (1.05M) input; up to 128k output",
        strengths="Tool calling, agentic coding, structured outputs, prompt caching",
        source_url="https://platform.openai.com/docs/models , https://openai.com/api/pricing/",
    ),
    ModelFamilySpec(
        family="Claude",
        representative_models="Claude Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5",
        owner="Anthropic",
        weights="Closed weights (proprietary API)",
        context_window="1,000,000 tokens (1M) input; up to 128k output",
        strengths="Long-context reasoning, software engineering, nuanced instruction adherence, safety",
        source_url="https://platform.claude.com , https://www.anthropic.com/pricing",
    ),
    ModelFamilySpec(
        family="Llama",
        representative_models="Llama 4 Scout / Maverick / Behemoth, Llama 3.3 70B",
        owner="Meta",
        weights="Open weights (Meta Llama Community License)",
        context_window="128k-131k (Llama 3.3) up to 10M tokens (Llama 4 Scout)",
        strengths="On-premise privacy, fine-tuning/customizability, zero per-token API fees, multimodal MoE (Llama 4)",
        source_url="https://ai.meta.com , https://www.llama.com/",
    ),
    ModelFamilySpec(
        family="Gemini",
        representative_models="Gemini 4 Carbon / Neon / Hydrogen, Gemini 3.5 Flash-Lite",
        owner="Google",
        weights="Closed weights (proprietary API)",
        context_window="1,000,000 tokens (1M unified input/thinking/output)",
        strengths="Native multimodality (text/image/audio/video), 1M unified context, context caching, low-cost Flash tiers",
        source_url="https://ai.google.dev",
    ),
]


SAMPLE_SENTENCE = (
    "Enterprise teams evaluate large language models on accuracy, latency, and cost before launch."
)

SAMPLE_PARAGRAPH = (
    "Before deploying generative AI into customer-facing products, engineering leaders must establish "
    "clear baselines for token consumption, latency, and factual reliability. A model that performs "
    "well on creative writing may still hallucinate policy terms or miscalculate tiered billing rules "
    "when given ambiguous instructions. By combining structured prompt templates, deterministic schema "
    "validation, and realistic golden evaluation sets, teams can quantify accuracy improvements and "
    "forecast monthly API spend accurately before scaling traffic to production users."
)

SAMPLE_PAGE = " ".join(
    [
        (
            "Section 1: Executive Summary. Modern enterprise software increasingly relies on foundation "
            "models to automate customer triage, summarize lengthy incident reports, extract structured "
            "entities from unstructured documents, and assist engineers with code review. However, "
            "production readiness requires more than qualitative demos. Organizations must measure "
            "token economics across representative workloads, verify model behavior under long-context "
            "retrieval, and enforce strict output contracts so downstream microservices never crash on "
            "malformed text."
        ),
        (
            "Section 2: Token Economics and Context Sizing. Because language models bill per input and "
            "output token rather than per character or word, small differences in prompt verbosity, "
            "serialization format, or language script directly affect operating budgets. English prose "
            "averages roughly 0.75 words per token under modern byte-pair encodings, whereas verbose "
            "JSON payloads with repeated keys and non-Latin scripts require significantly more tokens "
            "per semantic unit. Furthermore, larger context windows such as 128k or 1M tokens enable "
            "full-document ingestion, yet developers must still account for attention dilution in the "
            "middle of long prompts and rising latency as prompt length grows."
        ),
        (
            "Section 3: Reliability, Verification, and Risk Controls. Foundation models have fixed "
            "training cutoffs and will confidently fabricate plausible-sounding citations unless "
            "constrained by retrieval-augmented generation and explicit abstention instructions. "
            "Arithmetic and multi-constraint logic problems also expose failure modes when models "
            "answer without intermediate reasoning steps or external tool execution. Consequently, "
            "production architectures pair LLMs with deterministic validators such as Pydantic, "
            "automated calculator or database tools, and human escalation paths for high-risk actions."
        ),
        (
            "Section 4: Prompt Engineering and Governance. Moving from ad-hoc zero-shot prompts to "
            "versioned prompt templates with explicit roles, constraints, output schemas, and few-shot "
            "exemplars consistently raises classification accuracy while lowering variance. Teams "
            "should evaluate prompt revisions at temperature zero against curated golden datasets, "
            "monitor drift over time, and enforce data governance policies that prevent sensitive "
            "credentials or personally identifiable information from leaking to unauthorized endpoints."
        ),
        (
            "Section 5: Deployment Strategy. Public customer support workloads benefit from fast, "
            "low-cost managed APIs with prompt caching and high availability, whereas regulated "
            "internal workflows involving proprietary source code or medical records often justify "
            "self-hosted open-weights models on dedicated infrastructure. Balancing cost, privacy, "
            "and accuracy ensures sustainable adoption across the business."
        ),
    ]
)

SAMPLE_JSON = json.dumps(
    {
        "ticket_id": "SUP-2026-0842",
        "customer": {
            "account_id": "ACC-9914",
            "tier": "enterprise",
            "region": "ap-south-1",
        },
        "category": "Billing",
        "priority": "High",
        "summary": "Duplicate invoice charge observed after annual seat upgrade",
        "line_items": [
            {"sku": "PRO-SEAT", "qty": 25, "unit_price_usd": 49.0},
            {"sku": "SSO-ADDON", "qty": 1, "unit_price_usd": 199.0},
        ],
        "tags": ["duplicate-charge", "invoice", "refund-requested"],
    },
    indent=2,
)

# Tamil sentence: "Artificial intelligence is bringing a big transformation in modern technology."
SAMPLE_TAMIL = "செயற்கை நுண்ணறிவு நவீன தொழில்நுட்பத்தில் பெரிய மாற்றத்தை ஏற்படுத்தி வருகிறது."


def count_words(text: str) -> int:
    """Count whitespace-delimited words (useful baseline across scripts and JSON)."""
    return len(text.split())


def analyze_tokens(encoding_name: str = "cl100k_base") -> list[dict]:
    """Count tokens and compute words/token for the 5 required text types."""
    enc = tiktoken.get_encoding(encoding_name)
    samples = [
        ("1. Sentence (English)", SAMPLE_SENTENCE),
        ("2. Paragraph (English)", SAMPLE_PARAGRAPH),
        ("3. Page (~1 page prose)", SAMPLE_PAGE),
        ("4. JSON payload", SAMPLE_JSON),
        ("5. Tamil sentence", SAMPLE_TAMIL),
    ]

    rows: list[dict] = []
    for label, text in samples:
        tokens = len(enc.encode(text))
        words = count_words(text)
        chars = len(text)
        words_per_token = words / tokens if tokens else 0.0
        tokens_per_word = tokens / words if words else 0.0
        rows.append(
            {
                "label": label,
                "chars": chars,
                "words": words,
                "tokens": tokens,
                "words_per_token": words_per_token,
                "tokens_per_word": tokens_per_word,
                "fits_8k": tokens <= 8_192,
                "fits_128k": tokens <= 131_072,
                "copies_in_8k": 8_192 // tokens if tokens else 0,
                "copies_in_128k": 131_072 // tokens if tokens else 0,
            }
        )
    return rows


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    price_in: float,
    price_out: float,
) -> float:
    """Estimate USD cost given token counts and prices per 1,000,000 tokens."""
    return (input_tokens / 1_000_000.0) * price_in + (output_tokens / 1_000_000.0) * price_out


def build_cost_estimates() -> tuple[dict, list[dict]]:
    """Compute monthly cost for 1,000 chats/day (1,500 in + 400 out tokens)."""
    chats_per_day = 1_000
    days_per_month = 30
    input_per_chat = 1_500
    output_per_chat = 400

    monthly_chats = chats_per_day * days_per_month
    monthly_input_tokens = monthly_chats * input_per_chat
    monthly_output_tokens = monthly_chats * output_per_chat

    pricing_catalog = [
        ("GPT-6 Luna (OpenAI)", 0.10, 0.50),
        ("Claude Haiku 5.5 (Anthropic, <=100k)", 0.10, 0.50),
        ("Gemini 3.5 Flash-Lite (Google)", 0.30, 2.50),
        ("Gemini 4 Hydrogen (Google)", 1.50, 7.50),
        ("GPT-6.2 Sol / Claude Sonnet 5.5", 2.00, 10.00),
        ("GPT-6.3 Astra / Claude Fable 5.2", 8.00, 40.00),
    ]

    results = []
    for model_name, price_in, price_out in pricing_catalog:
        monthly_usd = estimate_cost(
            monthly_input_tokens, monthly_output_tokens, price_in, price_out
        )
        per_chat_usd = estimate_cost(input_per_chat, output_per_chat, price_in, price_out)
        results.append(
            {
                "model": model_name,
                "price_in": price_in,
                "price_out": price_out,
                "per_chat_usd": per_chat_usd,
                "monthly_usd": monthly_usd,
                "annual_usd": monthly_usd * 12,
            }
        )

    summary = {
        "chats_per_day": chats_per_day,
        "days_per_month": days_per_month,
        "monthly_chats": monthly_chats,
        "input_per_chat": input_per_chat,
        "output_per_chat": output_per_chat,
        "monthly_input_tokens": monthly_input_tokens,
        "monthly_output_tokens": monthly_output_tokens,
    }
    return summary, results


RECOMMENDATIONS = {
    "public_support_bot": [
        "Recommended Model: Gemini 3.5 Flash-Lite (with GPT-6 Luna / Claude Haiku 5.5 as comparable alternatives).",
        "1. Low Operating Cost: At $0.30/1M input and $2.50/1M output ($43.50/month for 30,000 chats), it stays highly economical at scale.",
        "2. Low Latency: Flash-Lite is optimized for fast response times, keeping live customer chat snappy and conversational.",
        "3. Large Context Window: Its 1M-token capacity easily holds full help-center guides, product policies, and multi-turn chat history.",
        "4. Managed Reliability & Schemas: Native JSON/structured output support integrates cleanly with ticket routing APIs without GPU ops overhead.",
    ],
    "private_on_prem_tool": [
        "Recommended Model: Meta Llama 3.3 70B Instruct (or Llama 4 Scout 17B active MoE for long-context multimodal internal docs).",
        "1. Complete Data Residency: Open weights run entirely inside the company's VPC or on-premise GPUs with zero external data egress.",
        "2. Regulatory & IP Compliance: Sensitive source code, HR records, and financial data never touch third-party API logs.",
        "3. Predictable Fixed Cost: Self-hosting eliminates per-token API fees for high-volume batch processing and internal employee queries.",
        "4. Full Customization: Teams can quantize, fine-tune on proprietary domain terminology, and lock exact model versions indefinitely.",
    ],
}


def export_tables(
    token_rows: list[dict],
    cost_summary: dict,
    cost_rows: list[dict],
    out_dir: Path,
) -> list[Path]:
    """Export all Task 1 tables to structured CSV files and print ASCII tables."""
    saved: list[Path] = []

    comp_headers = [
        "Family",
        "Representative Models",
        "Owner",
        "Weights",
        "Context Window",
        "Key Strengths",
        "Official Sources",
    ]
    comp_rows = [
        [
            s.family,
            s.representative_models,
            s.owner,
            s.weights,
            s.context_window,
            s.strengths,
            s.source_url,
        ]
        for s in MODEL_FAMILIES
    ]
    saved.append(write_csv(out_dir / "task1_model_comparison.csv", comp_headers, comp_rows))

    tok_headers = [
        "Text Sample",
        "Characters",
        "Words",
        "Tokens",
        "Words_Per_Token",
        "Tokens_Per_Word",
        "Fits_8k",
        "Max_Copies_8k",
        "Fits_128k",
        "Max_Copies_128k",
    ]
    tok_rows = [
        [
            r["label"],
            r["chars"],
            r["words"],
            r["tokens"],
            f"{r['words_per_token']:.4f}",
            f"{r['tokens_per_word']:.2f}",
            "Yes" if r["fits_8k"] else "No",
            r["copies_in_8k"],
            "Yes" if r["fits_128k"] else "No",
            r["copies_in_128k"],
        ]
        for r in token_rows
    ]
    saved.append(write_csv(out_dir / "task1_token_analysis.csv", tok_headers, tok_rows))

    cost_headers = [
        "Model",
        "Input_USD_per_1M",
        "Output_USD_per_1M",
        "Monthly_Chats",
        "Monthly_Input_Tokens",
        "Monthly_Output_Tokens",
        "Cost_Per_Chat_USD",
        "Monthly_Cost_30d_USD",
        "Annual_Cost_USD",
    ]
    c_rows = [
        [
            c["model"],
            f"{c['price_in']:.2f}",
            f"{c['price_out']:.2f}",
            cost_summary["monthly_chats"],
            cost_summary["monthly_input_tokens"],
            cost_summary["monthly_output_tokens"],
            f"{c['per_chat_usd']:.6f}",
            f"{c['monthly_usd']:.2f}",
            f"{c['annual_usd']:.2f}",
        ]
        for c in cost_rows
    ]
    saved.append(write_csv(out_dir / "task1_cost_estimate.csv", cost_headers, c_rows))

    rec_headers = ["Use Case", "Line_1", "Line_2", "Line_3", "Line_4", "Line_5"]
    rec_rows = [
        ["Public Customer-Support Bot", *RECOMMENDATIONS["public_support_bot"]],
        ["Private On-Premise Tool", *RECOMMENDATIONS["private_on_prem_tool"]],
    ]
    saved.append(write_csv(out_dir / "task1_recommendations.csv", rec_headers, rec_rows))

    print("\n=== Task 1.1: Foundation Model Families ===")
    print(format_ascii_table(comp_headers, comp_rows, max_col_width=32))
    print("\n=== Task 1.2 & 1.3: Token Analysis & Context Window Fit (cl100k_base) ===")
    print(format_ascii_table(tok_headers, tok_rows, max_col_width=24))
    print("\n=== Task 1.4: Monthly Cost Estimation (30,000 chats: 45M in + 12M out) ===")
    print(format_ascii_table(cost_headers, c_rows, max_col_width=30))
    print("\n=== Task 1.5: Deployment Recommendations ===")
    print(format_ascii_table(["Use Case", "Recommendation & Summary"], [[r[0], r[1]] for r in rec_rows], max_col_width=70))
    return saved


def main() -> None:
    token_rows = analyze_tokens("cl100k_base")
    cost_summary, cost_rows = build_cost_estimates()
    out_dir = Path(__file__).resolve().parent / "outputs"
    saved = export_tables(token_rows, cost_summary, cost_rows, out_dir)
    print("\nSaved Task 1 CSV tables:")
    for p in saved:
        print(f" - {p}")


if __name__ == "__main__":
    main()
