import csv
import json
import torch
from torch.utils.data import Dataset, DataLoader

PAD = 0
SOS = 1
EOS = 2


#load dataset
def load_csv(path):
    pairs = []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = row['question'].strip().lower()
            a = row['answer'].strip().lower()
            if q and a:
                pairs.append((q, a))
    return pairs


def build_vocab(pairs):
    words = set()
    for q, a in pairs:
        for word in q.split():
            words.add(word)
        for word in a.split():
            words.add(word)

    words    = sorted(words)
    word2idx = {'<PAD>': 0, '<SOS>': 1, '<EOS>': 2}
    idx2word = {0: '<PAD>', 1: '<SOS>', 2: '<EOS>'}

    for idx, word in enumerate(words, start=3):
        word2idx[word] = idx
        idx2word[idx]  = word

    return word2idx, idx2word


def encode(sentence, word2idx):
    return [word2idx.get(w, PAD) for w in sentence.lower().split()]


def pad_seq(seq, max_len):
    seq = seq[:max_len]
    return seq + [PAD] * (max_len - len(seq))


def save_vocab(word2idx, path):
    with open(path, 'w') as f:
        json.dump(word2idx, f)


def load_vocab(path):
    with open(path, 'r') as f:
        word2idx = json.load(f)
    idx2word = {int(v): k for k, v in word2idx.items()}
    return word2idx, idx2word


#Datset class
class QADataset(Dataset):
    def __init__(self, pairs, word2idx, max_src, max_tgt):
        self.samples = []
        for q, a in pairs:
            src     = pad_seq(encode(q, word2idx), max_src)
            tgt_in  = pad_seq([SOS] + encode(a, word2idx), max_tgt)
            tgt_out = pad_seq(encode(a, word2idx) + [EOS], max_tgt)
            self.samples.append((
                torch.tensor(src,     dtype=torch.long),
                torch.tensor(tgt_in,  dtype=torch.long),
                torch.tensor(tgt_out, dtype=torch.long)
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def get_dataloader(pairs, word2idx, max_src, max_tgt, batch_size, shuffle=True):
    dataset = QADataset(pairs, word2idx, max_src, max_tgt)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle), dataset