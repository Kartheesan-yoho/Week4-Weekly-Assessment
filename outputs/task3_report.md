# Task 3: Transformer Concepts in Code

## 1. Single-Head Self-Attention (NumPy)

- Tokens: `['The', 'cat', 'sat', 'down']` (`seq_len=4`, `d_model=8`)
- Output shape: `(4, 8)`
- Attention weights (4x4) row sums: `[1.0, 1.0, 1.0, 1.0]` (all equal to 1.0)

```text
Attention Weights (4x4):
[[0.0322 0.6067 0.1046 0.2566]
 [0.273  0.0293 0.0748 0.623 ]
 [0.7273 0.062  0.1833 0.0275]
 [0.0951 0.4947 0.1775 0.2327]]
```

## 2. Multi-Head Self-Attention (2 Heads + Concatenation + W_O Projection)

- Head 1 shape: `(4, 4)`, row sums: `[1.0, 1.0, 1.0, 1.0000000000000002]`
- Head 2 shape: `(4, 4)`, row sums: `[0.9999999999999999, 1.0000000000000002, 1.0000000000000002, 1.0]`
- Concatenated shape: `(4, 8)` -> Output after `W_O`: `(4, 8)`

```text
Head 1 Attention Weights (4x4):
[[0.0298 0.1163 0.014  0.8398]
 [0.221  0.1702 0.0769 0.5318]
 [0.7829 0.0966 0.1045 0.016 ]
 [0.0349 0.5292 0.3819 0.054 ]]

Head 2 Attention Weights (4x4):
[[0.0342 0.5579 0.385  0.0229]
 [0.3508 0.0194 0.1615 0.4684]
 [0.3584 0.0892 0.3824 0.1701]
 [0.2389 0.162  0.0527 0.5463]]
```

## 3. Sinusoidal Positional Encoding (10 Positions x 8 Dimensions)

- Saved plot to: `outputs/positional_encoding.png`

```text
[[ 0.      1.      0.      1.      0.      1.      0.      1.    ]
 [ 0.8415  0.5403  0.0998  0.995   0.01    1.      0.001   1.    ]
 [ 0.9093 -0.4161  0.1987  0.9801  0.02    0.9998  0.002   1.    ]
 [ 0.1411 -0.99    0.2955  0.9553  0.03    0.9996  0.003   1.    ]
 [-0.7568 -0.6536  0.3894  0.9211  0.04    0.9992  0.004   1.    ]
 [-0.9589  0.2837  0.4794  0.8776  0.05    0.9988  0.005   1.    ]
 [-0.2794  0.9602  0.5646  0.8253  0.06    0.9982  0.006   1.    ]
 [ 0.657   0.7539  0.6442  0.7648  0.0699  0.9976  0.007   1.    ]
 [ 0.9894 -0.1455  0.7174  0.6967  0.0799  0.9968  0.008   1.    ]
 [ 0.4121 -0.9111  0.7833  0.6216  0.0899  0.996   0.009   1.    ]]
```

## 4. Hugging Face Examples: BERT (Encoder) & GPT-2 (Decoder)

### BERT Fill-Mask (`bert-base-uncased`)
- Input: `Transformers replaced recurrent networks because attention processes tokens in [MASK].`
- Top-5 Predictions:
  - `time` (score=0.1177) -> Transformers replaced recurrent networks because attention processes tokens in time.
  - `memory` (score=0.0642) -> Transformers replaced recurrent networks because attention processes tokens in memory.
  - `parallel` (score=0.0336) -> Transformers replaced recurrent networks because attention processes tokens in parallel.
  - `space` (score=0.0275) -> Transformers replaced recurrent networks because attention processes tokens in space.
  - `networks` (score=0.0274) -> Transformers replaced recurrent networks because attention processes tokens in networks.

### GPT-2 Text Generation (`gpt2`)
- Prompt: `Self-attention lets a language model focus on`
- Generated: `Self-attention lets a language model focus on what's important to the reader.

When you are trying to make a new language model, it's important to be able to use the language`

## 5. Encoder-Only vs Decoder-Only & Why Transformers Replaced RNNs (6 Lines)

1. Encoder-only models (like BERT) use bidirectional self-attention so every token attends to both left and right context simultaneously.
2. That bidirectional visibility makes encoders ideal for understanding tasks such as classification, named-entity extraction, embeddings, and fill-mask.
3. Decoder-only models (like GPT) apply a causal mask that blocks future tokens, forcing each token to predict the next token left-to-right.
4. This autoregressive causal structure makes decoders naturally suited for open-ended text generation, chat, reasoning, and code completion.
5. Transformers replaced RNNs because RNNs process tokens sequentially one step at a time, preventing GPU parallelization and causing vanishing gradients over long sequences.
6. Self-attention connects any two tokens in O(1) path length in parallel while sinusoidal or learned positional encodings preserve word order.
