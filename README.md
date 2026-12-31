# Decoder-Only GPT (PyTorch)

This repository implements a Pre-Norm decoder-only GPT language model from scratch in PyTorch with a pluggable tokenizer package (character-level and UTF-8 byte-level), trained on Tiny Shakespeare and TinyStories V2. It is structured as a modular, config-driven pipeline separating tokenization, data preparation, model architecture, training, and checkpoint-based inference.

Based on Andrej Karpathy's [ng-video-lecture](https://github.com/karpathy/ng-video-lecture).

## Project Structure

- `config/`
  - `base.py` — `TrainConfig` dataclass bundling `model_config` (`GPTConfig`), `data_dir`, `out_dir`, optimizer/loop hyperparameters, LR schedule fields (`decay_lr`, `max_lr`, `min_lr`, `warmup_iter`), and `__post_init__` validation.
  - `shakespeare_char.py` & `shakespeare_debug.py` — Tiny Shakespeare experiment presets (full 6-layer run vs. fast smoke-test run).
  - `tinystories_byte.py` — TinyStories V2 UTF-8 byte-level baseline preset (6-layer GPT, `batch_size=64`, `dropout=0.0`, `20,000` iterations).
- `data/`
  - `shakespeare_char/prepare.py` — Tokenizes Tiny Shakespeare (`input.txt`, supporting `--tokenizer char|byte`), splits 90/10 train/val, and writes `train.bin`, `val.bin` (`np.uint16`), and `meta.pkl`.
  - `tinystories/prepare.py` — Chunked streaming preprocessor for the TinyStories V2 corpus (`train.txt` / `val.txt`), encoding in 4M-character line-buffered chunks into `tinystories_byte/train.bin`, `val.bin` (`np.uint16`), and `meta.pkl` (recording exact token and UTF-8 byte counts for Bits Per Byte evaluation).
- `src/tokenizers/`
  - `basetokenizer.py` — Abstract `BaseTokenizer` interface (`name`, `vocab_size`, `encode`, `decode`, `to_meta`, `from_meta`).
  - `chartokenizer.py` — `CharTokenizer` mapping a dataset's character vocabulary via `stoi`/`itos`.
  - `bytetokenizer.py` — Lossless UTF-8 `ByteTokenizer` (`vocab_size=256`, zero `<unk>` tokens, `errors="replace"` safe decoding).
  - `__init__.py` — Package exports and `load_tokenizer(meta)` factory for reconstructing tokenizers dynamically from `meta.pkl`.
- `src/dataset.py` — Tokenizer-agnostic `get_batch_data()` using lazy `np.memmap` reads to return shifted `(B, T)` `torch.int64` `(x, y)` tensors on CPU/CUDA (handles multi-gigabyte binary shards without loading them into RAM).
- `src/model.py` — Pure, side-effect-free `GPTConfig` + `GPTModel` (with `F.scaled_dot_product_attention` inside `CausalSelfAttention`, `MultiLayerNN`, `DecoderBlock`, weight tying, and `temperature` / `top_k` sampling inside `generate()`).
- `src/train.py` — Dynamically loads a `config/` preset, pulls `vocab_size` from `meta.pkl`, trains with `torch.amp` mixed precision (`bfloat16` when supported, else `float16` + `GradScaler`), `AdamW`, gradient clipping, and linear warmup + cosine LR decay, evaluates `eval_loss`, and saves best-validation checkpoints (`ckpt.pt`) with `model_config_dict` and `tokenizer` metadata.
- `src/sample.py` — Safely loads `ckpt.pt` (`weights_only=True`), reconstructs `GPTModel` from `model_config_dict`, loads the matching tokenizer via `src.tokenizers.load_tokenizer(meta)` (with a tokenizer-safe newline fallback for empty prompts), and generates text from CLI prompts with `--temperature` and `--top_k` flags.
- `src/attention_lab.ipynb` & `EXPERIMENTS.md` — Step-by-step causal attention lab and Phase 1–9 experiment logs.
- `legacy/` — Earlier standalone scripts kept for reference.

## Model Architecture

`src/model.py` processes inputs along a `(B, T, C)` tensor flow (batch size, sequence length, embedding dimension):

1. **Token + Positional Embeddings:** Maps `(B, T)` token IDs through `token_embedding_table` `(vocab_size, C)` and `torch.arange(T)` through `position_embedding_table` `(block_size, C)` (with `T <= block_size`), adds them to produce `(B, T, C)`, and passes the sum into the network.
2. **Embedding Dropout & `N` Stacked Pre-Norm `DecoderBlock`s:** Pre-Norm applies `LayerNorm` before each sub-layer and keeps the residual stream unnormalized (`x = x + sublayer(LayerNorm(x))`) for stable gradient flow across 6 layers:
   - `CausalSelfAttention`: Projects `Q`, `K`, `V` (`bias=config.bias`), splits channels into `(B, n_head, T, head_size)`, computes attention via `F.scaled_dot_product_attention(..., is_causal=True)` (fusing `1/√(dₖ)` scaling, causal masking, softmax, and train-time `dropout_p` into one GPU kernel without materializing the `(B, n_head, T, T)` attention matrix in VRAM), merges heads back to `(B, T, C)`, and applies output `proj` + `Dropout`.
   - `MultiLayerNN`: Per-token MLP (`Linear(C, 4*C)` → `GELU` → `Linear(4*C, C)` → `Dropout`).
3. **Final `LayerNorm` & Weight-Tied `lm_head`:** Final `LayerNorm` → `Linear(C, vocab_size, bias=False)` sharing weights directly with `token_embedding_table.weight`, creating a unified `(vocab_size, C)` input/output representation and saving parameters.
4. **Training vs. Inference Projection:** When `target` is provided, projects all `(B, T, C)` tokens and flattens to `(B*T, vocab_size)` for `F.cross_entropy`. When `target` is `None`, projects only the last position `[:, [-1], :]` → `(B, 1, vocab_size)` to skip unused compute.
5. **Autoregressive `generate()`:** Runs under `@torch.no_grad()`, slides a `block_size` context window without truncating the full output sequence, applies `temperature` scaling and `top_k` filtering (`torch.topk` + `-inf` masking), and samples next tokens via `F.softmax` + `torch.multinomial`.

## Experiments & Progression

See [EXPERIMENTS.md](./EXPERIMENTS.md) for full hyperparameter configurations, training logs, and sample generated outputs.

1. **Untrained Bigram** (4,225 params): `loss: 4.7974` — random baseline near `-ln(1/65)`.
2. **Trained Bigram** (4,225 params, `block_size=8`): `train: 2.4570` | `val: 2.4664` — learns 2-character transition pairs only.
3. **Single-Head Attention** (7,553 params, `block_size=8`, `n_embed=32`): `train: 2.3596` | `val: 2.3771` — tokens attend to past context; short words emerge.
4. **4-Head Multi-Head Attention** (7,553 params, `block_size=8`, `n_embed=32`, `n_head=4`): `train: 2.1767` | `val: 2.2208` — parallel heads drop loss with the same parameter count.
5. **4-Layer Pre-Norm GPT** (816,705 params, `block_size=64`, `n_embed=128`, `n_head=4`): `train: 1.6551` | `val: 1.7917` — adds `MultiLayerNN`, `LayerNorm`, residuals, and dropout; produces Shakespearean dialogue structure.
6. **6-Layer Scaled GPT** (10,788,929 params, `block_size=256`, `n_embed=384`, `n_head=6`, `dropout=0.2`): `train: 1.2611` | `val: 1.5143` — long context + higher capacity produces coherent multi-line speeches.
7. **Weight-Tied + `bias=False` GPT** (10,745,088 params, `lr=1e-4`, 15,000 iters, ~58 min): `train: 1.2429` | `val: 1.5083` — weight tying and bias removal trim 43,841 parameters while slightly improving validation loss.
8. **Mixed Precision + SDPA + Cosine LR Schedule** (`torch.amp` `bfloat16`/`float16` + `GradScaler`, `F.scaled_dot_product_attention`, 200-step warmup + cosine decay `6e-4 → 6e-5`, `temperature`/`top_k` sampling, 7,000 iters, ~10 min): `train: 1.1592` | `val: 1.4873` — reaches lower validation loss in less than half the steps and nearly 6× less wall-clock time.
9. **TinyStories V2 Byte-Level Baseline** (10,818,432 params, UTF-8 `vocab_size=256`, `batch_size=64`, `dropout=0.0`, 20,000 iters / ~327.7M tokens, ~48 min): `train: 0.5543` (`0.7997 BPB`*) | `val: 0.5589` (`0.8063 BPB`*) — zero overfitting across ~14.7% of one pass; generates coherent, moral-driven children's stories while exposing the 256-byte context cliff as the benchmark for upcoming BPE tokenization.

*\*BPB computed from byte-level cross-entropy loss via `loss / ln(2)` (not yet logged directly by `src/train.py`).*

- **Overfitting vs. Scale:** Phases 6–8 overfit on Tiny Shakespeare (~1.1M chars) because model capacity far exceeds dataset size. Scaling to TinyStories V2 (~2.23B bytes) in Phase 9 eliminates overfitting completely (`train ≈ val`) even with `dropout=0.0`.

## Dependencies & Quickstart

- **Requirements:** Python 3.12+, `torch`, `numpy`

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy
```

Run the pipeline from the repository root using module (`-m`) commands:

### Tiny Shakespeare (Char-Level)

1. **Prepare dataset** (with Tiny Shakespeare placed at `data/shakespeare_char/input.txt`):
   ```bash
   python -m data.shakespeare_char.prepare --data_dir data/shakespeare_char
   ```
2. **Quick debug sanity check:**
   ```bash
   python -m src.train --config shakespeare_debug
   ```
3. **Full training run:**
   ```bash
   python -m src.train --config shakespeare_char
   ```
4. **Sample from checkpoint:**
   ```bash
   python -m src.sample --ckpt_path out/shakespeare_char --prompt "KING" --temperature 0.7 --top_k 20 --max_tokens 500 --num_samples 1
   ```

### TinyStories V2 (UTF-8 Byte-Level)

1. **Prepare dataset** (with the TinyStories V2 splits placed at `data/tinystories/train.txt` and `data/tinystories/val.txt`; writes outputs to `data/tinystories/tinystories_byte/`):
   ```bash
   python -m data.tinystories.prepare --tokenizer byte
   ```
2. **Full training run:**
   ```bash
   python -m src.train --config tinystories_byte
   ```
3. **Sample from checkpoint:**
   ```bash
   python -m src.sample --ckpt_path out/tinystories/tinystories_byte --prompt "Once" --temperature 0.7 --top_k 20 --max_tokens 500 --num_samples 1
   ```