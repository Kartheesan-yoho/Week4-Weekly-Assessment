# Week 4 - Weekly Assessment: LLM Fundamentals

Hands-on evaluation of foundation models, token economics, LLM capabilities & limitations, transformer mechanics in NumPy/Hugging Face, and a measured prompt engineering toolkit.

## Project Structure

```text
Week4_Weekly Assessment/
├── .env.example                       # Template for GEMINI_API_KEY and GEMINI_MODEL (never commit .env)
├── .gitignore                         # Ignores .env, __pycache__, .venv, IDE files
├── requirements.txt                   # Python dependencies
├── llm_client.py                      # Shared Gemini API helper with rate-limit pacing & retry backoff
├── table_utils.py                     # Shared CSV export and formatted ASCII table printer
├── task1_models_tokens_cost.py        # Task 1: Model family comparison, tiktoken analysis, cost estimator
├── task2_capabilities_limitations.py  # Task 2: Capabilities & limitations lab + 5 production safeguards
├── task3_transformer_concepts.py      # Task 3: NumPy self-attention, 2-head MHA, sinusoidal PE, BERT/GPT-2
├── task4_prompt_toolkit.py            # Task 4: Ticket triage eval, CoT, sampling, Pydantic JSON extraction, rewrites
├── data/
│   ├── golden_tickets.json            # 15 labeled support tickets (Billing / Technical / Account + Priority)
│   └── golden_resumes.json            # 5 resume paragraphs with expected {name, skills[], years_experience}
├── prompts/
│   ├── v1_basic.txt                   # Basic zero-shot classification prompt
│   ├── v2_structured.txt              # Role / Task / Rules / Constraints / JSON format prompt
│   └── v3_few_shot.txt                # Structured prompt + 3 few-shot examples
└── outputs/
    ├── task1_model_comparison.csv     # Task 1: GPT/Claude/Llama/Gemini comparison table
    ├── task1_token_analysis.csv       # Task 1: tiktoken counts, words/token, 8k/128k context fit
    ├── task1_cost_estimate.csv        # Task 1: Monthly & annual cost estimates
    ├── task1_recommendations.csv      # Task 1: 5-line public & on-prem recommendations
    ├── task2_results_table.csv        # Task 2: Test | Prompt | Result | Rating table
    ├── task2_safeguards.csv           # Task 2: 5 business safeguards table
    ├── task2_hand_verification.csv    # Task 2: Hand-verified arithmetic & logic check
    ├── task2_results.json             # Raw Task 2 responses and hand math verification
    ├── positional_encoding.png        # Task 3: 10x8 sinusoidal positional encoding heatmap & wave plot
    ├── task3_single_head_attention.csv# Task 3: 4x4 single-head attention weights + row sums
    ├── task3_multi_head_attention.csv # Task 3: 2-head attention weights + row sums
    ├── task3_positional_encoding.csv  # Task 3: 10x8 sinusoidal positional encoding values
    ├── task3_hf_examples.csv          # Task 3: BERT fill-mask & GPT-2 generation outputs
    ├── task3_architecture_summary.csv # Task 3: 6-line encoder vs decoder & RNN comparison
    ├── task4_ticket_accuracy.csv      # Task 4: v1/v2/v3 accuracy comparison
    ├── task4_ticket_predictions.csv   # Task 4: Per-ticket predictions across v1/v2/v3
    ├── task4_cot_comparison.csv       # Task 4: Direct vs Chain-of-Thought on 5 word problems
    ├── task4_sampling_comparison.csv  # Task 4: Temp (0, 0.7, 1.2) & top-p (0.3 vs 0.95) runs
    ├── task4_resume_extraction.csv    # Task 4: Plain vs JSON mode Pydantic validation
    ├── task4_prompt_rewrites.csv      # Task 4: 3 bad prompts vs rewritten prompts
    └── task4_results.json             # Raw Task 4 metrics and model outputs
```

## Setup & Execution

1. Create or reuse a Python 3.11+ virtual environment and install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (and optionally `GEMINI_MODEL=gemini-3.5-flash-lite`).
   > `llm_client.py` enforces a default 4.2s inter-request pace (`GEMINI_MIN_INTERVAL_SECONDS`) to stay safely within the Gemini free-tier 15 RPM limit and retries with backoff on `429 RESOURCE_EXHAUSTED`.
3. Run each task independently:
   ```powershell
   python task1_models_tokens_cost.py
   python task2_capabilities_limitations.py
   python task3_transformer_concepts.py
   python task4_prompt_toolkit.py
   ```

## Design Decisions & Key Results

- **Task 1 (`task1_models_tokens_cost.py`):**
  - Cited official documentation for OpenAI GPT, Anthropic Claude, Meta Llama, and Google Gemini families.
  - Measured `tiktoken` (`cl100k_base`) tokenization across English prose (~0.77-0.82 words/token), JSON (0.2865 words/token), and Tamil script (0.0777 words/token / 12.88 tokens/word), illustrating why non-Latin scripts and structured markup inflate token budgets.
  - Modeled 1,000 chats/day (30M+ tokens/month: 45M input + 12M output): monthly costs range from **$10.50/mo** (GPT-6 Luna / Claude Haiku 5.5) and **$43.50/mo** (Gemini 3.5 Flash-Lite) up to **$840.00/mo** (flagship tiers).
  - Recommended `Gemini 3.5 Flash-Lite` for public support (cost, speed, 1M context, schema support) and `Meta Llama 3.3 70B` / `Llama 4 Scout` for private on-premise workloads (zero external data egress, customizability, fixed infra cost).

- **Task 2 (`task2_capabilities_limitations.py`):**
  - Evaluated `gemini-3.5-flash-lite` across summarisation (4/5), classification (5/5), extraction (5/5), English->Tamil translation (5/5), and Python code generation (5/5).
  - Demonstrated post-cutoff refusal (January 2025 cutoff on a 2026 Nobel question), sharper abstention on a fabricated 1978 monograph when `"Say 'I don't know' if unsure"` was added, accurate needle retrieval at 50% depth of ~3,500 words, and hand-verified multi-step arithmetic (`$83,673.80`) and logic puzzle reasoning.
  - Documented 5 production safeguards: RAG + abstention, deterministic math/lookup tools, Pydantic/JSON schema validation, PII redaction & guardrails, and human-in-the-loop escalation.

- **Task 3 (`task3_transformer_concepts.py`):**
  - Implemented single-head scaled dot-product self-attention and 2-head Multi-Head Attention (`concat` + `W_O`) in pure NumPy, asserting all 4x4 attention rows sum to `1.0`.
  - Implemented and plotted `10 x 8` sinusoidal positional encoding (`outputs/positional_encoding.png`).
  - Demonstrated bidirectional fill-mask (`bert-base-uncased`) vs causal text generation (`gpt2`) via Hugging Face `transformers`, plus a 6-line architectural summary.

- **Task 4 (`task4_prompt_toolkit.py`):**
  - **Ticket Classification (`N=15`, `temp=0`):** `v1_basic` scored **10/15 (66.7%)** joint exact match (`0/15` strict JSON); `v2_structured` and `v3_few_shot` both achieved **15/15 (100.0%)** with `15/15` strict JSON compliance.
  - **Chain-of-Thought (`N=5`, `temp=0`):** Both direct and CoT achieved **5/5** on `gemini-3.5-flash-lite`, with CoT providing auditable intermediate equations.
  - **Sampling (`5 runs/setting`):** `top_p=0.95` at `temp=1.0` yielded higher vocabulary diversity (`134` unique words) than `top_p=0.3` (`116` unique words), while `temp=0.0` produced near-identical tagline openings across runs (even though cloud API inference is not bitwise deterministic across calls).
  - **Structured Extraction (`N=5`):** Plain prompting produced **5/5 invalid** raw JSON/Pydantic outputs (markdown fences + string `"1.5 years"` on `R05`), whereas JSON mode + Pydantic `response_schema` produced **0/5 invalid** outputs and **5/5** exact `years_experience` conversions.
  - **Prompt Rewrites:** Rewrote 3 deliberately weak prompts (customer apology email, password validator, invoice extraction) and verified live before/after improvements.
