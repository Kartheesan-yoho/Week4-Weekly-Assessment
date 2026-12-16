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


def render_markdown_report(
    token_rows: list[dict],
    cost_summary: dict,
    cost_rows: list[dict],
) -> str:
    """Render all Task 1 tables, calculations, and recommendations to Markdown."""
    lines: list[str] = [
        "# Task 1: Models, Tokens and Cost",
        "",
        "## 1. Foundation Model Family Comparison",
        "",
        "| Family | Representative Models | Owner | Weights | Context Window | Key Strengths | Official Sources |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for spec in MODEL_FAMILIES:
        lines.append(
            f"| {spec.family} | {spec.representative_models} | {spec.owner} | "
            f"{spec.weights} | {spec.context_window} | {spec.strengths} | {spec.source_url} |"
        )

    lines.extend(
        [
            "",
            "## 2. Token Count & Words-Per-Token Analysis (`tiktoken` `cl100k_base`)",
            "",
            "| Text Sample | Characters | Words | Tokens | Words / Token | Tokens / Word |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in token_rows:
        lines.append(
            f"| {r['label']} | {r['chars']} | {r['words']} | {r['tokens']} | "
            f"{r['words_per_token']:.4f} | {r['tokens_per_word']:.2f} |"
        )

    lines.extend(
        [
            "",
            "> **Observation:** English prose averages ~0.77-0.82 words per token, JSON drops to "
            f"{token_rows[3]['words_per_token']:.4f} words/token due to structural punctuation and keys, "
            f"and Tamil script drops sharply to {token_rows[4]['words_per_token']:.4f} words/token "
            f"({token_rows[4]['tokens_per_word']:.2f} tokens/word) because UTF-8 non-Latin characters "
            "split into multiple byte-level BPE tokens.",
            "",
            "## 3. Context Window Fit Analysis (8k vs 128k)",
            "",
            "| Text Sample | Tokens | Fits 8k (8,192)? | Max Copies in 8k | Fits 128k (131,072)? | Max Copies in 128k |",
            "| :--- | ---: | :---: | ---: | :---: | ---: |",
        ]
    )
    for r in token_rows:
        lines.append(
            f"| {r['label']} | {r['tokens']} | {'Yes' if r['fits_8k'] else 'No'} | "
            f"{r['copies_in_8k']} | {'Yes' if r['fits_128k'] else 'No'} | {r['copies_in_128k']} |"
        )

    lines.extend(
        [
            "",
            "All 5 individual samples fit inside both an 8k (8,192 tokens) and a 128k (131,072 tokens) window; "
            "however, in production you must also reserve space for system prompts, conversation history, "
            f"retrieved chunks, and output tokens (for instance, {token_rows[2]['copies_in_8k']} copies of the "
            f"page sample fit in 8k and {token_rows[2]['copies_in_128k']} copies fit in 128k).",
            "",
            "## 4. Monthly Cost Estimation",
            "",
            f"- **Traffic:** {cost_summary['chats_per_day']:,} chats/day x {cost_summary['days_per_month']} days = **{cost_summary['monthly_chats']:,} chats/month**",
            f"- **Monthly Input Tokens:** {cost_summary['monthly_chats']:,} x {cost_summary['input_per_chat']:,} = **{cost_summary['monthly_input_tokens']:,} tokens (45.0M)**",
            f"- **Monthly Output Tokens:** {cost_summary['monthly_chats']:,} x {cost_summary['output_per_chat']:,} = **{cost_summary['monthly_output_tokens']:,} tokens (12.0M)**",
            "",
            "| Model | Input $/1M | Output $/1M | Cost / Chat | Monthly Cost (30d) | Annual Cost |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for c in cost_rows:
        lines.append(
            f"| {c['model']} | ${c['price_in']:.2f} | ${c['price_out']:.2f} | "
            f"${c['per_chat_usd']:.6f} | **${c['monthly_usd']:.2f}** | ${c['annual_usd']:.2f} |"
        )

    lines.extend(["", "## 5. Deployment Recommendations (5-Line Justifications)", ""])
    lines.append("### Public Customer-Support Bot")
    lines.extend(RECOMMENDATIONS["public_support_bot"])
    lines.extend(["", "### Private On-Premise Tool"])
    lines.extend(RECOMMENDATIONS["private_on_prem_tool"])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    token_rows = analyze_tokens("cl100k_base")
    cost_summary, cost_rows = build_cost_estimates()
    report = render_markdown_report(token_rows, cost_summary, cost_rows)

    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "task1_report.md"
    report_path.write_text(report, encoding="utf-8")

    print(report)
    print(f"\nSaved Task 1 report to: {report_path}")


if __name__ == "__main__":
    main()
