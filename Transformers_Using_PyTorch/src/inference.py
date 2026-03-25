import torch
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data import load_vocab, encode, pad_seq
from transformer import Transformer


#config
MODEL_PATH = 'Transformers_Using_PyTorch/results/final_model1 (3).pt'
VOCAB_PATH = 'Transformers_Using_PyTorch/results/word2idx.json'
D_MODEL    = 256
H          = 8
D_FF       = 1024
N          = 6
MAX_SRC    = 12
MAX_TGT    = 18
DROPOUT    = 0.0   # no dropout during inference
PAD, SOS, EOS = 0, 1, 2

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


#load vocab
word2idx, idx2word = load_vocab(VOCAB_PATH)
VOCAB_SIZE         = len(word2idx)


#load model
model = Transformer(
    vocab_size  = VOCAB_SIZE,
    d_model     = D_MODEL,
    h           = H,
    d_ff        = D_FF,
    N           = N,
    max_seq_len = max(MAX_SRC, MAX_TGT),
    dropout     = DROPOUT
).to(device)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print(f"Model loaded from {MODEL_PATH}")



def greedy_decode(question):
    src = pad_seq(encode(question.lower(), word2idx), MAX_SRC)
    src = torch.tensor(src, dtype=torch.long).unsqueeze(0).to(device)

    decoder_input = [SOS]
    predicted     = []

    with torch.no_grad():
        for _ in range(MAX_TGT):
            tgt        = torch.tensor(decoder_input, dtype=torch.long)
            tgt        = tgt.unsqueeze(0).to(device)
            logits     = model(src, tgt)
            next_token = logits[0, -1, :].argmax(-1).item()

            if next_token == EOS:
                break

            predicted.append(next_token)
            decoder_input.append(next_token)

    answer = ' '.join(
        idx2word[t] for t in predicted
        if t not in (PAD, SOS, EOS) and t in idx2word
    )
    return answer if answer else '<empty>'




if __name__ == '__main__':
    test_questions = [
        "color of sky",
        "what sport uses racket",
        "what is software",
        "what is capital of egypt",
        "what planet is big"
    ]

    print("\n" + "=" * 75)
    print(f"{'Question':<35} {'Predicted Answer'}")
    print("=" * 75)
    for q in test_questions:
        answer = greedy_decode(q)
        print(f"{q:<35} {answer}")
    print("=" * 75)