import torch
import torch.nn as nn
import torch.nn.functional as F
import math



class ScaledDotProductAttention(nn.Module):
    def forward(self, Q, K, V, mask=None):
        d_k    = Q.shape[-1]
        scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        weights = F.softmax(scores, dim=-1)
        output  = weights @ V
        return output, weights



class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h):
        super().__init__()
        assert d_model % h == 0
        self.h       = h
        self.d_k     = d_model // h
        self.d_model = d_model

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        self.attention   = ScaledDotProductAttention()
        self.attn_weights = None   # saved for visualization

    def split_heads(self, x):
        # (batch, seq, d_model) → (batch, h, seq, d_k)
        batch, seq, _ = x.shape
        x = x.view(batch, seq, self.h, self.d_k)
        return x.transpose(1, 2)

    def forward(self, q_input, k_input, v_input, mask=None):
        Q = self.split_heads(self.W_Q(q_input))
        K = self.split_heads(self.W_K(k_input))
        V = self.split_heads(self.W_V(v_input))

        out, weights = self.attention(Q, K, V, mask)
        self.attn_weights = weights   # save for visualization

        # merge heads: (batch, h, seq, d_k) → (batch, seq, d_model)
        batch, _, seq, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(batch, seq, self.d_model)

        return self.W_O(out)



class FFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(F.relu(self.linear1(x)))



class EncoderBlock(nn.Module):
    def __init__(self, d_model, h, d_ff, dropout=0.1):
        super().__init__()
        self.mha   = MultiHeadAttention(d_model, h)
        self.ffn   = FFN(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = self.norm1(x + self.drop(self.mha(x, x, x, mask)))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x



class DecoderBlock(nn.Module):
    def __init__(self, d_model, h, d_ff, dropout=0.1):
        super().__init__()
        self.mha1  = MultiHeadAttention(d_model, h)
        self.mha2  = MultiHeadAttention(d_model, h)
        self.ffn   = FFN(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x, enc_out, src_mask=None, tgt_mask=None):
        x = self.norm1(x + self.drop(self.mha1(x, x, x, tgt_mask)))
        x = self.norm2(x + self.drop(self.mha2(x, enc_out, enc_out, src_mask)))
        x = self.norm3(x + self.drop(self.ffn(x)))
        return x



class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, h, d_ff, N,
                 max_seq_len, dropout=0.1):
        super().__init__()
        self.src_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.tgt_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.dropout       = nn.Dropout(dropout)

        self.encoder_blocks = nn.ModuleList(
            [EncoderBlock(d_model, h, d_ff, dropout) for _ in range(N)]
        )
        self.decoder_blocks = nn.ModuleList(
            [DecoderBlock(d_model, h, d_ff, dropout) for _ in range(N)]
        )

        self.W_out = nn.Linear(d_model, vocab_size)
        self.register_buffer('pe', self._positional_encoding(max_seq_len, d_model))

        # initialize weights
        self._init_weights()

    def _positional_encoding(self, max_len, d_model):
        PE  = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        PE[:, 0::2] = torch.sin(pos * div)
        PE[:, 1::2] = torch.cos(pos * div)
        return PE.unsqueeze(0)   # (1, max_len, d_model)

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_tgt_mask(self, tgt):
        seq_len = tgt.shape[1]
        mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)
        return mask.to(tgt.device)

    def forward(self, src, tgt):
        src_seq = src.shape[1]
        tgt_seq = tgt.shape[1]

        # encoder
        x = self.dropout(self.src_embedding(src) + self.pe[:, :src_seq, :])
        for block in self.encoder_blocks:
            x = block(x)
        enc_out = x

        # decoder
        tgt_mask = self.make_tgt_mask(tgt)
        x = self.dropout(self.tgt_embedding(tgt) + self.pe[:, :tgt_seq, :])
        for block in self.decoder_blocks:
            x = block(x, enc_out, tgt_mask=tgt_mask)

        return self.W_out(x)