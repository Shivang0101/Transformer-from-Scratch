# Transformer Architecture — From Scratch

Dual implementation of the **"Attention Is All You Need"** (Vaswani et al., 2017) transformer architecture:

- **Pure NumPy** — entire forward pass, backward pass, and optimizer written by hand. No autograd. Every gradient derived manually.
- **PyTorch** — clean `nn.Module` implementation with autograd, batched training, and GPU support. Trained on Kaggle GPU.

---

## Datasets

The two versions use **different datasets**:

### NumPy — Custom ML Q&A CSV (`data/qa.csv`)

- **300 hand-crafted question-answer pairs** on machine learning concepts
- Vocab size: ~205 tokens
- Topics: supervised/unsupervised learning, neural networks, overfitting, dropout, loss functions, backpropagation, transformers, optimization

Sample pairs:
```
what is supervised learning  →  model learns from labeled input output pairs
what is overfitting          →  model learns training data too well and fails on new data
what is dropout              →  randomly sets node outputs to zero during training to prevent
what is a transformer        →  model using self attention without recurrence for sequences
```

### PyTorch — TriviaQA (HuggingFace `datasets`)

- **Source**: `load_dataset("trivia_qa", "rc.nocontext")` — real-world trivia questions
- **Raw collected**: 138,291 pairs from train split (filtered to answers of 1–8 words)
- **After vocab filtering** (top 5,000 words only): **8,449 pairs**
- **Vocab size**: **5,150 tokens**
- **GPU**: Kaggle Tesla T4

Sample pairs:
```
Q: from which country did angola achieve independence in 1975?  →  A: portugal
Q: which city does david soul come from?                        →  A: chicago
Q: which country does the airline air pacific come from?        →  A: fiji
Q: in which decade of the 20th century was billy crystal born?  →  A: 1940s
Q: what day of the week was the wall street crash?              →  A: thursday
```

**Filtering pipeline** (PyTorch notebook):
1. Load TriviaQA `rc.nocontext` train split (138,384 examples)
2. Lowercase and strip all text
3. Keep only pairs where answer length is 1–8 words 
4. Count word frequencies across all pairs
5. Keep only pairs where **every word** in both question and answer is in the top 5,000 vocabulary → 8,449 pairs

---


## Results

### PyTorch (Kaggle T4 GPU)

| Metric | Score |
|---|---|
| Exact Match Accuracy | **99.4%** |
| Token Accuracy | **99.7%** |
| BLEU-1 Score | **99.7%** |
| Best Training Loss | 0.0116 (50 epochs) |

Training log:
```
Epoch    0 | Loss: 4.8143 | Best: 4.8143
Epoch    4 | Loss: 2.5157 | Best: 2.5157
Epoch    8 | Loss: 0.7554 | Best: 0.7554
Epoch   12 | Loss: 0.1072 | Best: 0.1072
Epoch   16 | Loss: 0.0358 | Best: 0.0358
Epoch   20 | Loss: 0.0258 | Best: 0.0258
Epoch   30 | Loss: 0.0212 | Best: 0.0182
Epoch   40 | Loss: 0.0164 | Best: 0.0116
Epoch   48 | Loss: 0.0170 | Best: 0.0116
Training complete. Best loss: 0.0116
```

### NumPy (CPU)

| Metric | Score |
|---|---|
| Exact Match Accuracy | ~0–4% |
| Token Accuracy | ~4–16% |
| BLEU-1 Score | ~4–23% |

Toy training convergence (400 steps, small vocab):
```
step   0: loss = 2.9942
step  50: loss = 1.3754
step 100: loss = 0.6453
step 200: loss = 0.1334
step 300: loss = 0.0531
step 390: loss = 0.0319
```

The NumPy version is intentionally small (d_model=64, 3 layers, ~476k params) to remain tractable for manual gradient computation on CPU.

---

## Architecture

Standard encoder-decoder transformer:

```
INPUT TOKENS
     │
     ▼
Embedding + Positional Encoding
     │
┌────▼────┐
│ Encoder │  × N layers
│  Block  │
└────┬────┘
     │ enc_out
     │
┌────▼────┐
│ Decoder │  × N layers ◄── enc_out (cross-attention)
│  Block  │
└────┬────┘
     │
Linear (d_model → vocab_size)
     │
     ▼
OUTPUT LOGITS
```

**Encoder Block:**
```
x → MultiHead Self-Attention → + x → LayerNorm → FFN → + x → LayerNorm
```

**Decoder Block:**
```
x → Masked Self-Attention → + x → LayerNorm
  → Cross-Attention(enc_out) → + x → LayerNorm
  → FFN → + x → LayerNorm
```

---

## Components Implemented

| Component | NumPy (manual backprop) | PyTorch (autograd) |
|---|---|---|
| Embedding Layer | `np.add.at` for gradient accumulation | `nn.Embedding(padding_idx=0)` |
| Positional Encoding | Sinusoidal, nested loop | Vectorized, registered buffer |
| Layer Normalization | Full backward pass derived | `nn.LayerNorm` |
| Scaled Dot-Product Attention | Manual softmax backward | `F.softmax` + autograd |
| Multi-Head Attention | Per-head weight matrices | Single projection + split_heads |
| Feed-Forward Network | 2-layer ReLU, manual grads | `nn.Linear` × 2 |
| Encoder Block | Residual + norm, manual backward | Dropout added |
| Decoder Block | 3 sub-layers + enc gradient flow | Same structure |
| Full Transformer | Complete fwd/bwd | `nn.ModuleList` |
| Loss | Cross-entropy with PAD masking | `nn.CrossEntropyLoss(ignore_index=0)` |
| SGD | Parameter update loop | — |
| Adam | m/v moments + bias correction | `optim.Adam` |
| Gradient Clipping | Manual norm computation | `clip_grad_norm_` |
| Model Save/Load | `.npz` with named arrays | `torch.save` state dict |

---

## Key Mathematical Concepts

### Scaled Dot-Product Attention

```
Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V
```

Scaling by `√d_k` prevents dot products from growing large in high dimensions, keeping softmax gradients healthy.

### Multi-Head Attention

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_O
head_i = Attention(Q·W_Qᵢ, K·W_Kᵢ, V·W_Vᵢ)
```

Each head projects to `d_k = d_model / h` dimensions and attends to different representation subspaces.

### Positional Encoding

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Added to embeddings — no learnable parameters. Allows the model to distinguish token positions.

### Layer Normalization

```
x̂ = (x - μ) / √(σ² + ε)
out = γ · x̂ + β
```

Normalizes each token's feature vector independently. `γ` and `β` are learned.

### Adam Optimizer (from scratch in NumPy)

```
m_t = β₁·m_{t-1} + (1-β₁)·g_t
v_t = β₂·v_{t-1} + (1-β₂)·g_t²
θ_t = θ_{t-1} - η · (m̂_t / (√v̂_t + ε))
```

Full implementation with bias-corrected moment estimates and unique keys per parameter.

---

## Project Structure

```
Transformers_Arch/
├                  
├── README.md
├── requirements.txt
│
├── Transformers_Using_Numpy/
│   ├── data/
│   │   └── qa.csv                     # 300 ML Q&A pairs
│   ├── src/
│   │   ├── transformer.py             # Full NumPy impl (606 lines)
│   │   ├── data.py                    # Vocab, tokenization, padding
│   │   ├── train.py                   # Training loop (500 epochs, Adam)
│   │   ├── inference.py               # Greedy decoding
│   │   ├── evaluate.py                # EM, Token Accuracy, BLEU-1
│   │   └── visualise.py               # Loss curve, attention heatmap, metrics
│   ├── notebooks/
│   │   └── experiments.ipynb          # Step-by-step with outputs
│   └── results/
│       ├── final_model.npz
│       ├── best_model.npz
│       ├── loss_history.npy
│       ├── vocab.json
│       ├── loss_curve.png
│       ├── attention_heatmap.png
│       └── metrics.png
│
└── Transformers_Using_PyTorch/
    ├── src/
    │   ├── transformer.py             # PyTorch impl (163 lines)
    │   ├── data.py                    # QADataset + DataLoader
    │   ├── train.py                   # Batched training (50 epochs, GPU)
    │   ├── inference.py               # Greedy decode (torch.no_grad)
    │   ├── evaluate.py                # Same 3 metrics
    │   └── visualise.py               # Same 3 visualizations
    ├── notebooks/
    │   └── experiments_kaggle_GPU.ipynb  # Kaggle GPU — actual outputs
    └── results/
        ├── final_model.pt
        ├── best_model.pt
        ├── loss_history.pt
        ├── word2idx.json
        ├── idx2word.json
        ├── loss_curve.png
        ├── attention_heatmap.png
        └── metrics.png
```

---

## Hyperparameters Comparison

| Parameter | NumPy | PyTorch |
|---|---|---|
| `d_model` | 64 | 256 |
| Attention heads | 4 | 8 |
| `d_k` (per head) | 16 | 32 |
| `d_ff` | 256 | 1,024 |
| Layers (N) | 3 | 6 |
| Max src length | 10 | 12 |
| Max tgt length | 6 | 18 |
| **Dataset** | **Custom ML Q&A CSV** | **TriviaQA (HuggingFace)** |
| **Dataset size** | **300 pairs** | **8,449 pairs** |
| **Vocab size** | **~205** | **5,150** |
| Parameters | ~476k | ~15 Million |
| Dropout | none | 0.1 |
| Batch size | 1 | 16 |
| Learning rate | 0.001 | 0.001 |
| LR schedule | fixed | ReduceLROnPlateau |
| Epochs | 500 | 50 |
| Weight init | N(0, 0.01) | Xavier Uniform |
| Hardware | CPU | Kaggle Tesla T4 GPU |

---

## Setup & Usage

**Install dependencies:**
```bash
pip install numpy pandas matplotlib
pip install torch   # for PyTorch version
```

**Train NumPy version:**
```bash
python Transformers_Using_Numpy/src/train.py
```

**Train PyTorch version:**
```bash
python Transformers_Using_PyTorch/src/train.py
```

**Run inference:**
```bash
python Transformers_Using_Numpy/src/inference.py
python Transformers_Using_PyTorch/src/inference.py
```

**Evaluate:**
```bash
python Transformers_Using_Numpy/src/evaluate.py
python Transformers_Using_PyTorch/src/evaluate.py
```

**Generate visualizations:**
```bash
python Transformers_Using_Numpy/src/visualise.py
python Transformers_Using_PyTorch/src/visualise.py
```

---

## What Makes the NumPy Version Interesting

The NumPy implementation required deriving and coding every gradient by hand:

- **Softmax backward**: `y * (dL/dy - sum(dL/dy * y))`
- **LayerNorm backward**: full chain rule through mean, variance, and normalization
- **Attention backward**: three separate gradients dQ, dK, dV
- **Residual backward**: gradient splits and sums at each residual connection
- **Cross-attention backward**: dK and dV flow back to the encoder, dQ stays in decoder
- **Embedding backward**: `np.add.at` for correct gradient accumulation with repeated tokens
- **Adam from scratch**: first/second moments with bias correction, keyed per parameter

This is a complete educational implementation — if you understand every line of `transformer.py` in the NumPy version, you understand the transformer at the deepest level.

---

## Reference

> Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). **Attention Is All You Need**. *Advances in Neural Information Processing Systems*, 30.
