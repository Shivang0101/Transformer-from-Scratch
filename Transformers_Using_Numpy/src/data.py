import csv
import numpy as np 
import pandas as pd

PAD=0
SOS=1
EOS=2

def load_csv(path):
    pairs=[]
    with open(path,'r') as f:
        reader=csv.DictReader(f)
        for row in reader:
            q=row['question'].strip().lower()
            a=row['answer'].strip().lower()
            if q and a:
                pairs.append((q,a))
    return pairs

def build_vocab(pairs):
    words=set()
    for q, a in pairs:
        for word in q.split():
            words.add(word)
        for word in a.split():
            words.add(word)

    words=sorted(words)
    word2idx = {'<PAD>':0, '<SOS>':1,'<EOS>':2}
    idx2word={0:'<PAD>',1:'<SOS>',2:'<EOS>'}

    for idx,word in enumerate(words,start=3):
        word2idx[word]=idx
        idx2word[idx]=word
    return word2idx,idx2word

def encode(sentence,word2idx):
    tokens=[]
    for word in sentence.split():
        if word in word2idx:
            tokens.append(word2idx[word])
        else:
            tokens.append(PAD)
    return tokens

def pad(sequence,max_len):
    sequence=sequence[:max_len]
    while len(sequence)<max_len:
        sequence.append(PAD)
    return sequence

def make_pairs(pairs,word2idx,max_src_len=10,max_tgt_len=6):
    """
    For each (question, answer) pair produce:
      src     : encoded + padded question
      tgt_in  : [SOS] + encoded answer, padded
      tgt_out : encoded answer + [EOS], padded
    """
    
    dataset=[]
    for q,a in pairs:
        src=pad(encode(q,word2idx),max_src_len)
        tgt_in=pad([SOS] + encode(a,word2idx),max_tgt_len)
        tgt_out=pad(encode(a,word2idx)+[EOS],max_tgt_len)
        dataset.append((np.array(src),np.array(tgt_in),np.array(tgt_out)))
    return dataset
    
if __name__ == '__main__':
    pairs = load_csv('Transformers_Using_Numpy/data/qa.csv')
    print(f"Loaded {len(pairs)} pairs")

    word2idx, idx2word = build_vocab(pairs)
    print(f"Vocabulary size: {len(word2idx)}")

    dataset = make_pairs(pairs, word2idx)
    print(f"Dataset size: {len(dataset)}")

    # show one example
    src, tgt_in, tgt_out = dataset[0]
    print(f"\nExample:")
    print(f"Question : {pairs[0][0]}")
    print(f"Answer   : {pairs[0][1]}")
    print(f"src      : {src}")
    print(f"tgt_in   : {tgt_in}")
    print(f"tgt_out  : {tgt_out}")


