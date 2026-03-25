import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data import load_csv, encode, pad
from transformer import Transformer, load_model


# Config
MODEL_PATH = 'Transformers_Using_Numpy/results/final_model.npz'
VOCAB_PATH = 'Transformers_Using_Numpy/results/vocab.json'
DATA_PATH  = 'Transformers_Using_Numpy/data/qa.csv'
SAVE_DIR   = 'Transformers_Using_Numpy/results/'
D_MODEL    = 64
H          = 4
D_FF       = 256
N          = 3
MAX_SRC    = 10
MAX_TGT    = 6
SOS        = 1
EOS        = 2


# Load vocab + model
with open(VOCAB_PATH, 'r') as f:
    word2idx = json.load(f)

idx2word   = {int(v): k for k, v in word2idx.items()}
VOCAB_SIZE = len(word2idx)

transformer = Transformer(
    vocab_size  = VOCAB_SIZE,
    d_model     = D_MODEL,
    h           = H,
    d_ff        = D_FF,
    N           = N,
    max_seq_len = MAX_SRC
)
load_model(transformer, MODEL_PATH)


# Plot 1: Loss Curve
def plot_loss_curve():
    loss = np.load(SAVE_DIR + 'loss_history.npy')
    
    plt.figure(figsize=(10, 5))
    plt.plot(loss, color='steelblue', linewidth=1.5)
    plt.title('Training Loss Curve', fontsize=14)
    plt.xlabel('Epoch')
    plt.ylabel('Cross Entropy Loss')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(SAVE_DIR + 'loss_curve.png', dpi=150)
    plt.close()
    print("Saved: loss_curve.png")

# Plot 2: Attention Heatmap
def plot_attention_heatmap(question, expected_answer):
    """Visualize cross-attention weights from first decoder block."""
    src = np.array(pad(encode(question.lower(), word2idx), MAX_SRC))
    tgt = np.array([SOS] + encode(expected_answer.lower(), word2idx))

    # run forward pass
    transformer.forward(src, tgt)

    # extract cross-attention weights from first decoder block, first head
    attn_weights = transformer.decoder_blocks[0].mha2.attention_heads[0].weights
    # shape: (tgt_seq_len, src_seq_len)

    src_tokens = question.lower().split()
    tgt_tokens = expected_answer.lower().split()

    # trim to actual token lengths
    attn_trimmed = attn_weights[:len(tgt_tokens), :len(src_tokens)]

    plt.figure(figsize=(10, 4))
    plt.imshow(attn_trimmed, cmap='Blues', aspect='auto')
    plt.colorbar()
    plt.xticks(range(len(src_tokens)), src_tokens, rotation=45, ha='right')
    plt.yticks(range(len(tgt_tokens)), tgt_tokens)
    plt.title(f'Cross-Attention: "{question}"', fontsize=12)
    plt.xlabel('Source tokens (question)')
    plt.ylabel('Target tokens (answer)')
    plt.tight_layout()
    plt.savefig(SAVE_DIR + 'attention_heatmap.png', dpi=150)
    plt.close()
    print("Saved: attention_heatmap.png")


# Plot 3: Metrics Bar Chart
def plot_metrics():
    em   = np.load(SAVE_DIR + 'em_scores.npy')
    tok  = np.load(SAVE_DIR + 'tok_scores.npy')
    bleu = np.load(SAVE_DIR + 'bleu_scores.npy')

    metrics = ['Exact Match', 'Token Accuracy', 'BLEU-1']
    values  = [np.mean(em)*100, np.mean(tok)*100, np.mean(bleu)*100]
    colors  = ['#e74c3c', '#3498db', '#2ecc71']

    plt.figure(figsize=(8, 5))
    bars = plt.bar(metrics, values, color=colors, width=0.5)
    plt.ylim(0, 100)
    plt.ylabel('Score (%)')
    plt.title('Evaluation Metrics', fontsize=14)

    # add value labels on bars
    for bar, val in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 1,
            f'{val:.1f}%',
            ha='center', fontsize=12
        )

    plt.tight_layout()
    plt.savefig(SAVE_DIR + 'metrics.png', dpi=150)
    plt.close()
    print("Saved: metrics.png")


# Run all plots
if __name__ == '__main__':
    plot_loss_curve()

    # attention heatmap on one example
    plot_attention_heatmap(
        question        = "what is capital of france",
        expected_answer = "paris"
    )

    # metrics — only works after evaluate.py has been run
    if os.path.exists(SAVE_DIR + 'em_scores.npy'):
        plot_metrics()
    else:
        print("Run evaluate.py first to generate metric scores.")

    print("\nAll plots saved to results/")