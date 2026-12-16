"""Task 3: Transformer Concepts in Code.

Implements:
1. Single-head scaled dot-product self-attention in NumPy (4x4 attention weights,
   row-sum verification == 1.0).
2. 2-head Multi-Head Attention in NumPy (split/project into 2 heads, concatenate,
   apply output projection W_O).
3. Sinusoidal positional encoding for 10 positions and 8 dimensions, plotted and
   saved to outputs/positional_encoding.png.
4. Hugging Face BERT fill-mask and GPT-2 text-generation examples.
5. 6-line explanation of encoder-only vs decoder-only models and why
   transformers replaced RNNs.

Outputs report to stdout and outputs/task3_report.md.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoTokenizer,
)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def single_head_self_attention(
    X: np.ndarray,
    W_Q: np.ndarray,
    W_K: np.ndarray,
    W_V: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Q, K, V, scaled dot-product scores, softmax weights, and output."""
    Q = X @ W_Q
    K = X @ W_K
    V = X @ W_V
    d_k = K.shape[-1]
    scores = (Q @ K.T) / np.sqrt(d_k)
    weights = softmax(scores, axis=-1)
    output = weights @ V
    return scores, weights, output


def multi_head_self_attention(
    X: np.ndarray,
    W_Q: np.ndarray,
    W_K: np.ndarray,
    W_V: np.ndarray,
    W_O: np.ndarray,
    num_heads: int = 2,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Compute multi-head attention, concatenate heads, and apply output projection."""
    seq_len, d_model = X.shape
    if d_model % num_heads != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
    d_head = d_model // num_heads

    Q_all = X @ W_Q
    K_all = X @ W_K
    V_all = X @ W_V

    head_outputs: list[np.ndarray] = []
    head_weights: list[np.ndarray] = []

    for h in range(num_heads):
        start, end = h * d_head, (h + 1) * d_head
        Q_h = Q_all[:, start:end]
        K_h = K_all[:, start:end]
        V_h = V_all[:, start:end]

        scores_h = (Q_h @ K_h.T) / np.sqrt(d_head)
        weights_h = softmax(scores_h, axis=-1)
        out_h = weights_h @ V_h

        head_weights.append(weights_h)
        head_outputs.append(out_h)

    concat_out = np.concatenate(head_outputs, axis=-1)  # (seq_len, d_model)
    projected_out = concat_out @ W_O  # (seq_len, d_model)
    return head_weights, concat_out, projected_out


def sinusoidal_positional_encoding(max_pos: int = 10, d_model: int = 8) -> np.ndarray:
    """Compute Vaswani et al. (2017) sinusoidal positional encoding matrix."""
    positions = np.arange(max_pos)[:, np.newaxis]  # (max_pos, 1)
    div_indices = np.arange(0, d_model, 2)[np.newaxis, :]  # (1, d_model/2)
    div_term = np.power(10000.0, div_indices / d_model)

    pe = np.zeros((max_pos, d_model), dtype=np.float64)
    pe[:, 0::2] = np.sin(positions / div_term)
    pe[:, 1::2] = np.cos(positions / div_term)
    return pe


def plot_positional_encoding(pe: np.ndarray, save_path: Path) -> None:
    """Plot sinusoidal positional encoding heatmap and wave curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    im = axes[0].imshow(pe, cmap="RdBu_r", aspect="auto", vmin=-1.0, vmax=1.0)
    axes[0].set_title("Sinusoidal Positional Encoding (10 x 8)")
    axes[0].set_xlabel("Embedding Dimension (i)")
    axes[0].set_ylabel("Token Position (pos)")
    axes[0].set_xticks(range(pe.shape[1]))
    axes[0].set_yticks(range(pe.shape[0]))
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    positions = np.arange(pe.shape[0])
    for dim in [0, 1, 2, 3, 6, 7]:
        fn = "sin" if dim % 2 == 0 else "cos"
        axes[1].plot(positions, pe[:, dim], marker="o", label=f"dim {dim} ({fn})")
    axes[1].set_title("Positional Encoding Curves Across Positions")
    axes[1].set_xlabel("Position (pos)")
    axes[1].set_ylabel("Encoding Value")
    axes[1].set_xticks(positions)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8, ncol=2)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_hf_bert_fill_mask(sentence: str = "Transformers replaced recurrent networks because attention processes tokens in [MASK].") -> list[dict]:
    """Run BERT fill-mask using local HF cache when available."""
    model_id = "bert-base-uncased"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForMaskedLM.from_pretrained(model_id, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForMaskedLM.from_pretrained(model_id)

    model.eval()
    inputs = tokenizer(sentence, return_tensors="pt")
    mask_token_index = torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]

    with torch.no_grad():
        logits = model(**inputs).logits

    mask_logits = logits[0, mask_token_index, :].squeeze(0)
    probs = torch.softmax(mask_logits, dim=-1)
    top5 = torch.topk(probs, k=5)

    predictions: list[dict] = []
    for score, tok_id in zip(top5.values.tolist(), top5.indices.tolist()):
        token_str = tokenizer.decode([tok_id]).strip()
        predictions.append(
            {
                "token": token_str,
                "score": round(score, 4),
                "sequence": sentence.replace("[MASK]", token_str),
            }
        )
    return predictions


def run_hf_gpt2_generation(prompt: str = "Self-attention lets a language model focus on") -> str:
    """Run GPT-2 causal text generation using local HF cache when available."""
    model_id = "gpt2"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id)

    model.eval()
    torch.manual_seed(42)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=30,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


EXPLANATION_6_LINES = [
    "1. Encoder-only models (like BERT) use bidirectional self-attention so every token attends to both left and right context simultaneously.",
    "2. That bidirectional visibility makes encoders ideal for understanding tasks such as classification, named-entity extraction, embeddings, and fill-mask.",
    "3. Decoder-only models (like GPT) apply a causal mask that blocks future tokens, forcing each token to predict the next token left-to-right.",
    "4. This autoregressive causal structure makes decoders naturally suited for open-ended text generation, chat, reasoning, and code completion.",
    "5. Transformers replaced RNNs because RNNs process tokens sequentially one step at a time, preventing GPU parallelization and causing vanishing gradients over long sequences.",
    "6. Self-attention connects any two tokens in O(1) path length in parallel while sinusoidal or learned positional encodings preserve word order.",
]


def main() -> None:
    np.random.seed(42)
    tokens = ["The", "cat", "sat", "down"]
    seq_len, d_model = 4, 8

    # Input embeddings (4 tokens x 8 dims)
    X = np.random.randn(seq_len, d_model)

    # 1. Single-head self-attention (d_k = 8)
    W_Q = np.random.randn(d_model, d_model) * 0.5
    W_K = np.random.randn(d_model, d_model) * 0.5
    W_V = np.random.randn(d_model, d_model) * 0.5

    scores, attn_weights, single_out = single_head_self_attention(X, W_Q, W_K, W_V)
    row_sums = attn_weights.sum(axis=-1)
    assert np.allclose(row_sums, np.ones(seq_len)), f"Row sums must equal 1.0, got {row_sums}"

    # 2. Multi-head self-attention (2 heads, d_head = 4) + output projection
    W_O = np.random.randn(d_model, d_model) * 0.5
    head_weights, concat_out, mha_out = multi_head_self_attention(
        X, W_Q, W_K, W_V, W_O, num_heads=2
    )
    for idx, hw in enumerate(head_weights, start=1):
        assert np.allclose(hw.sum(axis=-1), np.ones(seq_len)), f"Head {idx} row sum != 1.0"

    # 3. Sinusoidal positional encoding (10 positions x 8 dims)
    pe = sinusoidal_positional_encoding(max_pos=10, d_model=8)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "positional_encoding.png"
    plot_positional_encoding(pe, plot_path)

    # 4. Hugging Face BERT fill-mask & GPT-2 text-generation
    bert_sentence = "Transformers replaced recurrent networks because attention processes tokens in [MASK]."
    bert_preds = run_hf_bert_fill_mask(bert_sentence)

    gpt2_prompt = "Self-attention lets a language model focus on"
    gpt2_text = run_hf_gpt2_generation(gpt2_prompt)

    # Build report
    np.set_printoptions(precision=4, suppress=True)
    report_lines = [
        "# Task 3: Transformer Concepts in Code",
        "",
        "## 1. Single-Head Self-Attention (NumPy)",
        "",
        f"- Tokens: `{tokens}` (`seq_len={seq_len}`, `d_model={d_model}`)",
        f"- Output shape: `{single_out.shape}`",
        f"- Attention weights (4x4) row sums: `{row_sums.tolist()}` (all equal to 1.0)",
        "",
        "```text",
        "Attention Weights (4x4):",
        np.array2string(attn_weights, precision=4, suppress_small=True),
        "```",
        "",
        "## 2. Multi-Head Self-Attention (2 Heads + Concatenation + W_O Projection)",
        "",
        f"- Head 1 shape: `{head_weights[0].shape}`, row sums: `{head_weights[0].sum(axis=-1).tolist()}`",
        f"- Head 2 shape: `{head_weights[1].shape}`, row sums: `{head_weights[1].sum(axis=-1).tolist()}`",
        f"- Concatenated shape: `{concat_out.shape}` -> Output after `W_O`: `{mha_out.shape}`",
        "",
        "```text",
        "Head 1 Attention Weights (4x4):",
        np.array2string(head_weights[0], precision=4, suppress_small=True),
        "",
        "Head 2 Attention Weights (4x4):",
        np.array2string(head_weights[1], precision=4, suppress_small=True),
        "```",
        "",
        "## 3. Sinusoidal Positional Encoding (10 Positions x 8 Dimensions)",
        "",
        f"- Saved plot to: `outputs/positional_encoding.png`",
        "",
        "```text",
        np.array2string(pe, precision=4, suppress_small=True),
        "```",
        "",
        "## 4. Hugging Face Examples: BERT (Encoder) & GPT-2 (Decoder)",
        "",
        f"### BERT Fill-Mask (`bert-base-uncased`)",
        f"- Input: `{bert_sentence}`",
        "- Top-5 Predictions:",
    ]
    for p in bert_preds:
        report_lines.append(f"  - `{p['token']}` (score={p['score']:.4f}) -> {p['sequence']}")

    report_lines.extend(
        [
            "",
            "### GPT-2 Text Generation (`gpt2`)",
            f"- Prompt: `{gpt2_prompt}`",
            f"- Generated: `{gpt2_text}`",
            "",
            "## 5. Encoder-Only vs Decoder-Only & Why Transformers Replaced RNNs (6 Lines)",
            "",
            *EXPLANATION_6_LINES,
            "",
        ]
    )

    report = "\n".join(report_lines)
    report_path = out_dir / "task3_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved Task 3 report to: {report_path}")


if __name__ == "__main__":
    main()
