import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data import load_csv, load_vocab
from inference import greedy_decode


#config
DATA_PATH = 'Transformers_Using_PyTorch/data/qa.csv'
SAVE_DIR  = 'Transformers_Using_PyTorch/results/'



#metrics
def exact_match(predicted, expected):
    return 1.0 if predicted.strip() == expected.strip() else 0.0


def token_accuracy(predicted, expected):
    pred_tokens = predicted.strip().split()
    exp_tokens  = expected.strip().split()
    if len(exp_tokens) == 0:
        return 0.0
    matches = sum(p == e for p, e in zip(pred_tokens, exp_tokens))
    return matches / len(exp_tokens)


def bleu1(predicted, expected):
    pred_tokens = predicted.strip().split()
    exp_tokens  = set(expected.strip().split())
    if len(pred_tokens) == 0:
        return 0.0
    matches = sum(1 for t in pred_tokens if t in exp_tokens)
    return matches / len(pred_tokens)



if __name__ == '__main__':
    pairs = load_csv(DATA_PATH)

    em_scores   = []
    tok_scores  = []
    bleu_scores = []
    results     = []

    for question, expected in pairs:
        predicted = greedy_decode(question)
        em        = exact_match(predicted, expected)
        tok       = token_accuracy(predicted, expected)
        bleu      = bleu1(predicted, expected)

        em_scores.append(em)
        tok_scores.append(tok)
        bleu_scores.append(bleu)
        results.append((question, expected, predicted, em))

    print("\n" + "=" * 85)
    print(f"{'Question':<35} {'Expected':<22} {'Predicted':<22} EM")
    print("=" * 85)
    for q, exp, pred, em in results:
        mark = "✅" if em == 1.0 else "❌"
        print(f"{q:<35} {exp:<22} {pred:<22} {mark}")

    print("=" * 85)
    print(f"\nExact Match Accuracy : {np.mean(em_scores)*100:.1f}%")
    print(f"Token Accuracy       : {np.mean(tok_scores)*100:.1f}%")
    print(f"BLEU-1 Score         : {np.mean(bleu_scores)*100:.1f}%")
    print("=" * 85)

    np.save(SAVE_DIR + 'em_scores.npy',   np.array(em_scores))
    np.save(SAVE_DIR + 'tok_scores.npy',  np.array(tok_scores))
    np.save(SAVE_DIR + 'bleu_scores.npy', np.array(bleu_scores))
    print(f"Scores saved to {SAVE_DIR}")