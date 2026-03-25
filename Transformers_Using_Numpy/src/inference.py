import numpy as np
import sys
import os
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data import load_csv, build_vocab, make_pairs, encode, pad
from transformer import Transformer, load_model


# Config — must match train.py exactly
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

#load vocab
with open(VOCAB_PATH,'r') as f:
    word2idx = json.load(f)

idx2word = {int(v): k for k,v in word2idx.items()}
VOCAB_SIZE=len(word2idx)


# load model
transformer = Transformer(
    vocab_size  = VOCAB_SIZE,
    d_model     = D_MODEL,
    h           = H,
    d_ff        = D_FF,
    N           = N,
    max_seq_len = MAX_SRC
)
load_model(transformer,MODEL_PATH)

#greedy decode

def greedy_decode(question):
    src = np.array(pad(encode(question.lower(),word2idx),MAX_SRC))
    decoder_input=[SOS]
    predicted=[]

    for _ in range(MAX_TGT):
        tgt = np.array(decoder_input)
        logits = transformer.forward(src,tgt)
        next_token=int(np.argmax(logits[-1]))

        if next_token == EOS:
            break
        predicted.append(next_token)
        decoder_input.append(next_token)
    
    answer = ' '.join(idx2word[t] for t in predicted if t!=0 and t in idx2word)
    return answer if answer else '<EMPTY>'

if __name__ == '__main__':
    test_questions = [
        "what is supervised learning",
        "what is overfitting",
        "what is gradient descent",
        "what is backpropagation",
        "what is dropout",
        "what is a transformer",
        "what is batch normalization",
        "what is a loss function",
        "what is regularization",
        "what is an lstm",
        "what is attention mechanism",
        "what is a neural network",
    ]

    print("\n" + "=" * 50)
    print(f"{'Question':<35} {'Predicted'}")
    print("=" * 50)
    for q in test_questions:
        answer = greedy_decode(q)
        print(f"{q:<35} {answer}")
    print("=" * 50)
