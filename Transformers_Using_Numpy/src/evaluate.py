import numpy as np
import json
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data import load_csv, build_vocab, encode, pad
from transformer import Transformer, load_model



# Config
DATA_PATH  = 'Transformers_Using_Numpy/data/qa.csv'
MODEL_PATH = 'Transformers_Using_Numpy/results/final_model.npz'
VOCAB_PATH = 'Transformers_Using_Numpy/results/vocab.json'
D_MODEL    = 64
H          = 4
D_FF       = 256
N          = 3
MAX_SRC    = 12
MAX_TGT    = 18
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


# Greedy decode (same as inference.py)
def greedy_decode(question):
    src           = np.array(pad(encode(question.lower(), word2idx), MAX_SRC))
    decoder_input = [SOS]
    predicted     = []

    for _ in range(MAX_TGT):
        tgt        = np.array(decoder_input)
        logits     = transformer.forward(src, tgt)
        next_token = int(np.argmax(logits[-1]))

        if next_token == EOS:
            break

        predicted.append(next_token)
        decoder_input.append(next_token)

    answer = ' '.join(idx2word[t] for t in predicted if t != 0 and t in idx2word)
    return answer if answer else '<empty>'


#metrics

#for short QA dataset we used
def exact_match(predicted , expected):
    return 1.0 if predicted.strip() == expected.strip() else 0.0

#how many tokens correctly predicted
def token_accuracy(predicted,expected):
    pred_tokens=predicted.strip().split()
    exp_tokens = expected.strip().split()
    if len(exp_tokens)==0:
        return 0.0
    matches = sum(
        p==e for p,e in zip(pred_tokens,exp_tokens)
    )
    return matches/len(exp_tokens)

# BLUE is standard metric for translation and generation task
# what fraction of pred_tokens appear anywhere in the exp_tokens

def bleu1(predicted,expected):
    pred_tokens=predicted.strip().split()
    exp_tokens = set(expected.strip().split())
    if len(pred_tokens)==0:
        return 0.0
    matches = sum(1 for t in pred_tokens if t in exp_tokens)
    return matches/len(pred_tokens)


#Evaluate on full dataset
pairs = load_csv(DATA_PATH)

em_scores    = []
tok_scores   = []
bleu_scores  = []
results      = []

for question, expected in pairs:
    predicted = greedy_decode(question)

    em   = exact_match(predicted, expected)
    tok  = token_accuracy(predicted, expected)
    bleu = bleu1(predicted, expected)

    em_scores.append(em)
    tok_scores.append(tok)
    bleu_scores.append(bleu)
    results.append((question, expected, predicted, em))

print("\n" + "=" * 75)
print(f"{'Question':<35} {'Expected':<15} {'Predicted':<15} {'EM'}")
print("=" * 75)
for q, exp, pred, em in results:
    mark = "✅" if em == 1.0 else "❌"
    print(f"{q:<35} {exp:<15} {pred:<15} {mark}")

print("=" * 75)
print(f"\nExact Match Accuracy : {np.mean(em_scores)*100:.1f}%")
print(f"Token Accuracy       : {np.mean(tok_scores)*100:.1f}%")
print(f"BLEU-1 Score         : {np.mean(bleu_scores)*100:.1f}%")
print("=" * 75)

# save results
np.save('Transformers_Using_Numpy/results/em_scores.npy',   np.array(em_scores))
np.save('Transformers_Using_Numpy/results/tok_scores.npy',  np.array(tok_scores))
np.save('Transformers_Using_Numpy/results/bleu_scores.npy', np.array(bleu_scores))
print("Scores saved to results/")