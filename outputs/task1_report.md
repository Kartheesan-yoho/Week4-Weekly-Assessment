# Task 1: Models, Tokens and Cost

## 1. Foundation Model Family Comparison

| Family | Representative Models | Owner | Weights | Context Window | Key Strengths | Official Sources |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| GPT | GPT-6.3 Astra, GPT-6.2 Sol, GPT-6.1 Terra, GPT-6 Luna | OpenAI | Closed weights (proprietary API) | 1,050,000 tokens (1.05M) input; up to 128k output | Tool calling, agentic coding, structured outputs, prompt caching | https://platform.openai.com/docs/models , https://openai.com/api/pricing/ |
| Claude | Claude Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5 | Anthropic | Closed weights (proprietary API) | 1,000,000 tokens (1M) input; up to 128k output | Long-context reasoning, software engineering, nuanced instruction adherence, safety | https://platform.claude.com , https://www.anthropic.com/pricing |
| Llama | Llama 4 Scout / Maverick / Behemoth, Llama 3.3 70B | Meta | Open weights (Meta Llama Community License) | 128k-131k (Llama 3.3) up to 10M tokens (Llama 4 Scout) | On-premise privacy, fine-tuning/customizability, zero per-token API fees, multimodal MoE (Llama 4) | https://ai.meta.com , https://www.llama.com/ |
| Gemini | Gemini 4 Carbon / Neon / Hydrogen, Gemini 3.5 Flash-Lite | Google | Closed weights (proprietary API) | 1,000,000 tokens (1M unified input/thinking/output) | Native multimodality (text/image/audio/video), 1M unified context, context caching, low-cost Flash tiers | https://ai.google.dev |

## 2. Token Count & Words-Per-Token Analysis (`tiktoken` `cl100k_base`)

| Text Sample | Characters | Words | Tokens | Words / Token | Tokens / Word |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1. Sentence (English) | 93 | 13 | 16 | 0.8125 | 1.23 |
| 2. Paragraph (English) | 563 | 72 | 88 | 0.8182 | 1.22 |
| 3. Page (~1 page prose) | 2760 | 352 | 455 | 0.7736 | 1.29 |
| 4. JSON payload | 531 | 51 | 178 | 0.2865 | 3.49 |
| 5. Tamil sentence | 77 | 8 | 103 | 0.0777 | 12.88 |

> **Observation:** English prose averages ~0.77-0.82 words per token, JSON drops to 0.2865 words/token due to structural punctuation and keys, and Tamil script drops sharply to 0.0777 words/token (12.88 tokens/word) because UTF-8 non-Latin characters split into multiple byte-level BPE tokens.

## 3. Context Window Fit Analysis (8k vs 128k)

| Text Sample | Tokens | Fits 8k (8,192)? | Max Copies in 8k | Fits 128k (131,072)? | Max Copies in 128k |
| :--- | ---: | :---: | ---: | :---: | ---: |
| 1. Sentence (English) | 16 | Yes | 512 | Yes | 8192 |
| 2. Paragraph (English) | 88 | Yes | 93 | Yes | 1489 |
| 3. Page (~1 page prose) | 455 | Yes | 18 | Yes | 288 |
| 4. JSON payload | 178 | Yes | 46 | Yes | 736 |
| 5. Tamil sentence | 103 | Yes | 79 | Yes | 1272 |

All 5 individual samples fit inside both an 8k (8,192 tokens) and a 128k (131,072 tokens) window; however, in production you must also reserve space for system prompts, conversation history, retrieved chunks, and output tokens (for instance, 18 copies of the page sample fit in 8k and 288 copies fit in 128k).

## 4. Monthly Cost Estimation

- **Traffic:** 1,000 chats/day x 30 days = **30,000 chats/month**
- **Monthly Input Tokens:** 30,000 x 1,500 = **45,000,000 tokens (45.0M)**
- **Monthly Output Tokens:** 30,000 x 400 = **12,000,000 tokens (12.0M)**

| Model | Input $/1M | Output $/1M | Cost / Chat | Monthly Cost (30d) | Annual Cost |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GPT-6 Luna (OpenAI) | $0.10 | $0.50 | $0.000350 | **$10.50** | $126.00 |
| Claude Haiku 5.5 (Anthropic, <=100k) | $0.10 | $0.50 | $0.000350 | **$10.50** | $126.00 |
| Gemini 3.5 Flash-Lite (Google) | $0.30 | $2.50 | $0.001450 | **$43.50** | $522.00 |
| Gemini 4 Hydrogen (Google) | $1.50 | $7.50 | $0.005250 | **$157.50** | $1890.00 |
| GPT-6.2 Sol / Claude Sonnet 5.5 | $2.00 | $10.00 | $0.007000 | **$210.00** | $2520.00 |
| GPT-6.3 Astra / Claude Fable 5.2 | $8.00 | $40.00 | $0.028000 | **$840.00** | $10080.00 |

## 5. Deployment Recommendations (5-Line Justifications)

### Public Customer-Support Bot
Recommended Model: Gemini 3.5 Flash-Lite (with GPT-6 Luna / Claude Haiku 5.5 as comparable alternatives).
1. Low Operating Cost: At $0.30/1M input and $2.50/1M output ($43.50/month for 30,000 chats), it stays highly economical at scale.
2. Low Latency: Flash-Lite is optimized for fast response times, keeping live customer chat snappy and conversational.
3. Large Context Window: Its 1M-token capacity easily holds full help-center guides, product policies, and multi-turn chat history.
4. Managed Reliability & Schemas: Native JSON/structured output support integrates cleanly with ticket routing APIs without GPU ops overhead.

### Private On-Premise Tool
Recommended Model: Meta Llama 3.3 70B Instruct (or Llama 4 Scout 17B active MoE for long-context multimodal internal docs).
1. Complete Data Residency: Open weights run entirely inside the company's VPC or on-premise GPUs with zero external data egress.
2. Regulatory & IP Compliance: Sensitive source code, HR records, and financial data never touch third-party API logs.
3. Predictable Fixed Cost: Self-hosting eliminates per-token API fees for high-volume batch processing and internal employee queries.
4. Full Customization: Teams can quantize, fine-tune on proprietary domain terminology, and lock exact model versions indefinitely.
