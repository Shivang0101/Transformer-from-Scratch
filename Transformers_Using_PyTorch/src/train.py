import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data import load_csv, build_vocab, get_dataloader, save_vocab
from transformer import Transformer


#config
DATA_PATH  = 'Transformers_Using_PyTorch/data/qa.csv'
SAVE_DIR   = 'Transformers_Using_PyTorch/results/'
D_MODEL    = 256
H          = 8
D_FF       = 1024
N          = 6
MAX_SRC    = 12
MAX_TGT    = 18
BATCH_SIZE = 16
LR         = 0.001
EPOCHS     = 50
DROPOUT    = 0.1

os.makedirs(SAVE_DIR, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


#data loading
pairs              = load_csv(DATA_PATH)
word2idx, idx2word = build_vocab(pairs)
loader, dataset    = get_dataloader(pairs, word2idx, MAX_SRC, MAX_TGT, BATCH_SIZE)
VOCAB_SIZE         = len(word2idx)

print(f"Device      : {device}")
print(f"Vocab size  : {VOCAB_SIZE}")
print(f"Dataset     : {len(dataset)} pairs")
print(f"Batch size  : {BATCH_SIZE}")
print(f"Batches/epoch: {len(loader)}")


#model
model = Transformer(
    vocab_size  = VOCAB_SIZE,
    d_model     = D_MODEL,
    h           = H,
    d_ff        = D_FF,
    N           = N,
    max_seq_len = max(MAX_SRC, MAX_TGT),
    dropout     = DROPOUT
).to(device)


#optimizer 
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, patience=30, factor=0.5
)

#loss
criterion = nn.CrossEntropyLoss(ignore_index=0)   # ignore PAD

total_params = sum(p.numel() for p in model.parameters())
print(f"Parameters  : {total_params:,}")
print("-" * 40)


#training
loss_history = []
best_loss    = float('inf')

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0.0

    for src, tgt_in, tgt_out in loader:
        src     = src.to(device)
        tgt_in  = tgt_in.to(device)
        tgt_out = tgt_out.to(device)

        logits = model(src, tgt_in)   # (batch, seq, vocab_size)

        loss = criterion(
            logits.view(-1, VOCAB_SIZE),
            tgt_out.view(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(loader)
    loss_history.append(avg_loss)
    scheduler.step(avg_loss)

    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), SAVE_DIR + 'best_model.pt')

    if epoch % 50 == 0:
        print(f"Epoch {epoch:4d} | Loss: {avg_loss:.4f} | Best: {best_loss:.4f}")

print("-" * 40)
print(f"Training complete. Best loss: {best_loss:.4f}")



torch.save(model.state_dict(), SAVE_DIR + 'final_model.pt')
torch.save(loss_history,       SAVE_DIR + 'loss_history.pt')
save_vocab(word2idx,           SAVE_DIR + 'vocab.json')
print(f"Saved to {SAVE_DIR}")