# Decoder-Only GPT (PyTorch)

This repository builds a character-level, Pre-Norm decoder-only GPT language model from scratch in PyTorch on the Tiny Shakespeare corpus. It progresses step-by-step from a simple Bigram baseline to multi-head causal self-attention and stacked Transformer blocks.

Based on Andrej Karpathy's [ng-video-lecture](https://github.com/karpathy/ng-video-lecture).

## Project Structure

- `legacy/prepare.py` — Reads `data/shakespeare_char/input.txt`, builds the 65-character vocabulary (`stoi`/`itos`), splits 90% train / 10% validation, and saves `train.bin`, `val.bin` (`uint16`), and `meta.pkl`.
- `legacy/dataset.py` — Loads `.bin` files lazily using `np.memmap` and provides `get_batch()` returning shifted `(B, T)` `int64` input/target tensors.
- `legacy/bigram.py` — Minimal Phase 2 Bigram baseline (`nn.Embedding(65, 65)`) with training loop and autoregressive `generate()`.
- `src/attention_lab.ipynb` — Step-by-step notebook demonstrating causal `tril` averaging, `masked_fill(-inf)` + softmax, and single-head `Q`, `K`, `V` attention.
- `legacy/model.py` — Full Pre-Norm `GPTModel` implementation, training loop with gradient clipping, and text generation.
- `EXPERIMENTS.md` — Detailed log of hyperparameters, train/validation losses, and generated text across all 6 phases.

## Model Architecture

`legacy/model.py` follows a `(B, T, C)` tensor flow (batch size, sequence length, embedding dimension) across four stages:

- **Embeddings:** Maps input token IDs `(B, T)` through `token_embedding_table` + `position_embedding_table` + `Dropout` → `(B, T, C)`.
- **Stacked `DecoderBlock`s (`N` layers):** Each block uses Pre-Norm (`LayerNorm` before each sub-layer) and residual connections (`x = x + ...`):
  1. `CausalSelfAttention`: Projects `Q`, `K`, `V`, splits channels across `n_head` heads to `(B, n_head, T, head_size)`, applies `1/√(dₖ)` scaling + lower-triangular causal mask + softmax + `Dropout`, recombines to `(B, T, C)`, and applies output `proj` + `Dropout`.
  2. `MultiLayerNN`: Per-token MLP with `Linear(C, 4*C)` → `GELU` → `Linear(4*C, C)` → `Dropout`.
- **Output Head (`lm_head`):** Final `LayerNorm` → `Linear(C, vocab_size)` → logits `(B, T, 65)`.
- **Training & Generation:** Trained with `F.cross_entropy`, `AdamW`, and `clip_grad_norm_(..., 1.0)`. `generate()` switches to `self.eval()`, crops context to `block_size`, and samples next tokens via `F.softmax` + `torch.multinomial`.

## Experiments & Progression

See [EXPERIMENTS.md](./EXPERIMENTS.md) for full hyperparameter configurations, training logs, and sample generated outputs.

1. **Untrained Bigram** (4,225 params): `loss: 4.7974` — random baseline near `-ln(1/65)`.
2. **Trained Bigram** (4,225 params, `block_size=8`): `train: 2.4570` | `val: 2.4664` — learns 2-character transition pairs only.
3. **Single-Head Attention** (7,553 params, `block_size=8`, `n_embed=32`): `train: 2.3596` | `val: 2.3771` — tokens attend to past context; short words emerge.
4. **4-Head Multi-Head Attention** (7,553 params, `block_size=8`, `n_embed=32`, `n_head=4`): `train: 2.1767` | `val: 2.2208` — parallel heads drop loss with the same parameter count.
5. **4-Layer Pre-Norm GPT** (816,705 params, `block_size=64`, `n_embed=128`, `n_head=4`): `train: 1.6551` | `val: 1.7917` — adds `MultiLayerNN`, `LayerNorm`, residuals, and dropout; produces Shakespearean dialogue structure.
6. **6-Layer Scaled GPT** (10,788,929 params, `block_size=256`, `n_embed=384`, `n_head=6`, `dropout=0.2`): `train: 1.2611` | `val: 1.5143` — long context + higher capacity produces coherent multi-line speeches.

## Dependencies & Setup

- **Python & Packages:** Python 3.12+, `torch`, `numpy`, `tiktoken`, `tqdm`

1. Create and activate a virtual environment, then install the required packages:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install torch numpy tiktoken tqdm
   ```
2. Place the Tiny Shakespeare corpus at `data/shakespeare_char/input.txt` and prepare the tokenized splits:
   ```bash
   python src/prepare.py
   ```
3. Run the Bigram baseline or the full GPT model:
   ```bash
   python src/bigram.py
   # or
   python src/model.py
   ```