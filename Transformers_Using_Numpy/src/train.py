import numpy as np
import sys
import os
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data import load_csv, build_vocab, make_pairs
from transformer import Transformer, SGD, zero_grad, cross_entropy_loss, save_model
from transformer import Adam

# Config
DATA_PATH = 'Transformers_Using_Numpy/data/qa.csv'
D_MODEL   = 64
H         = 4
D_FF      = 256
N         = 3
MAX_SRC   = 10
MAX_TGT   = 6
LR        = 0.001
EPOCHS    = 500


# Load data
pairs              = load_csv(DATA_PATH)
word2idx, idx2word = build_vocab(pairs)
dataset            = make_pairs(pairs, word2idx, MAX_SRC, MAX_TGT)
VOCAB_SIZE         = len(word2idx)

print(f"Vocab size : {VOCAB_SIZE}")
print(f"Dataset    : {len(dataset)} pairs")
print(f"d_model    : {D_MODEL}, heads: {H}, layers: {N}")
print(f"Parameters : ~476k")
print("-" * 40)

# Model + optimizer
np.random.seed(42)
transformer = Transformer(
    vocab_size  = VOCAB_SIZE,
    d_model     = D_MODEL,
    h           = H,
    d_ff        = D_FF,
    N           = N,
    max_seq_len = MAX_SRC
)
optimizer = Adam(lr=LR)


# Training loop
loss_history = []
best_loss    = float('inf')

for epoch in range(EPOCHS):
    indices    = np.random.permutation(len(dataset))
    epoch_loss = 0.0

    for idx in indices:
        src, tgt_in, tgt_out = dataset[idx]

        zero_grad(transformer)
        logits        = transformer.forward(src, tgt_in)
        loss, dlogits = cross_entropy_loss(logits, tgt_out)
        transformer.backward(dlogits)
        optimizer.step(transformer)

        epoch_loss += loss

    avg_loss = epoch_loss / len(dataset)
    loss_history.append(avg_loss)

    # save best model
    if avg_loss < best_loss:
        best_loss = avg_loss

    if epoch % 10 == 0:
        save_model(transformer, 'Transformers_Using_Numpy/results/best_model.npz')
        print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f}")

print(f"Training complete. Best loss: {best_loss:.4f}")



# save final model + loss history
save_model(transformer, 'Transformers_Using_Numpy/results/final_model.npz')
np.save('Transformers_Using_Numpy/results/loss_history.npy', np.array(loss_history))
print("Saved: final_model.npz, best_model.npz, loss_history.npy")

# save vocab
with open('Transformers_Using_Numpy/results/vocab.json', 'w') as f:
    json.dump(word2idx, f)
print("Vocab saved to results/vocab.json")







'''
vocab_size = 669
d_model    = 64
h          = 4    → d_k = 16
d_ff       = 256
N          = 3

src_embedding : 669 × 64        =    42,816
tgt_embedding : 669 × 64        =    42,816
W_out         : 64 × 669        =    42,816
                                  ──────────
                                    128,448

Encoder (×3)   :    149,184
Decoder (×3)   :    198,720
                                    
Embeddings     :    128,448
Encoder (×3)   :    149,184
Decoder (×3)   :    198,720
               :  ──────────
Total          :    476,352
'''