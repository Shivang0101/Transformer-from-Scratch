import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data import load_vocab, encode, pad_seq
from transformer import Transformer
from inference import greedy_decode, model, word2idx, idx2word, device


#config
SAVE_DIR = 'Transformers_Using_PyTorch/results/'
MAX_SRC  = 12
MAX_TGT  = 18
PAD, SOS, EOS = 0, 1, 2



def plot_loss_curve():
    loss_hist = torch.load(SAVE_DIR + 'loss_history.pt')

    plt.figure(figsize=(10, 5))
    plt.plot(loss_hist, color='steelblue', linewidth=1.5)
    plt.title('Training Loss — PyTorch Transformer', fontsize=14)
    plt.xlabel('Epoch')
    plt.ylabel('Cross Entropy Loss')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(SAVE_DIR + 'loss_curve.png', dpi=150)
    plt.close()
    print("Saved: loss_curve.png")



def plot_attention(question, expected_answer):
    src = pad_seq(encode(question.lower(), word2idx), MAX_SRC)
    src = torch.tensor(src, dtype=torch.long).unsqueeze(0).to(device)
    tgt = [SOS] + encode(expected_answer.lower(), word2idx)
    tgt = torch.tensor(tgt, dtype=torch.long).unsqueeze(0).to(device)

    with torch.no_grad():
        model(src, tgt)

    # cross attention from first decoder block, first head
    weights = model.decoder_blocks[0].mha2.attn_weights
    weights = weights[0, 0].cpu().numpy()   # (tgt_seq, src_seq)

    src_tokens = question.lower().split()
    tgt_tokens = expected_answer.lower().split()
    weights    = weights[:len(tgt_tokens), :len(src_tokens)]

    plt.figure(figsize=(12, 5))
    plt.imshow(weights, cmap='Blues', aspect='auto')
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
    plt.title('Evaluation Metrics — PyTorch Transformer', fontsize=14)
    for bar, val in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 1,
            f'{val:.1f}%', ha='center', fontsize=12
        )
    plt.tight_layout()
    plt.savefig(SAVE_DIR + 'metrics.png', dpi=150)
    plt.close()
    print("Saved: metrics.png")



if __name__ == '__main__':
    plot_loss_curve()

    plot_attention(
        question        = "from which european country did angola achieve independence in 1975?",
        expected_answer = "portugal"
    )

    if os.path.exists(SAVE_DIR + 'em_scores.npy'):
        plot_metrics()
    else:
        print("Run evaluate.py first.")

    print("\nAll plots saved to results/")