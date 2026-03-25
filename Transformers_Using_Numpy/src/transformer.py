import numpy as np

def softmax(x,axis=-1):
    e =  np.exp(x-np.max(x,axis=axis,keepdims=True))
    return e/np.sum(e,axis=axis,keepdims=True)

def softmax_backward(d_weights,weights):
    batch=d_weights*weights
    sum_term = np.sum(batch,axis=-1,keepdims=True)
    return weights*(d_weights-sum_term)

def PositionalEncoding(seq_len,d_model):
    PE=np.zeros((seq_len,d_model))
    for pos in range(seq_len):
        for i in range(0,d_model,2):
            PE[pos,i]= np.sin(pos / 10000**((2*i)/d_model))
            PE[pos,i+1]= np.cos(pos / 10000**((2*i)/d_model))
    return PE

def relu(x):
    return np.maximum(0,x)

def relu_backward(dh,h):
    return dh*(h>0)

def cross_entropy_loss(logits, targets, pad_idx=0):
    seq_len = logits.shape[0]
    probs   = softmax(logits)

    correct_probs = probs[np.arange(seq_len), targets]

    # mask out PAD positions
    mask = (targets != pad_idx).astype(float)

    loss = -np.sum(mask * np.log(correct_probs + 1e-9)) / (np.sum(mask) + 1e-9)

    dlogits = probs.copy()
    dlogits[np.arange(seq_len), targets] -= 1
    dlogits *= mask[:, None]          # zero out PAD gradients
    dlogits /= (np.sum(mask) + 1e-9)
    return loss, dlogits


class EmbeddingLayer:
    def __init__(self,d_model:int,vocab_size):
        self.d_model=d_model
        self.vocab_size=vocab_size
        self.E=np.random.randn(self.vocab_size,self.d_model)*0.01
        self.grad_E=np.zeros((self.vocab_size,self.d_model))

    def forward(self,ids):
        self.ids=ids
        return self.E[ids]
    
    def backward(self,dout):
        np.add.at(self.grad_E, self.ids,dout) #inplace updates self.grad_E


class LayerNorm:
    def __init__(self,d_model):
        self.d_model=d_model
        self.gamma=np.ones(self.d_model)
        self.beta=np.zeros(self.d_model)
        self.grad_gamma=np.zeros(self.d_model)
        self.grad_beta=np.zeros(self.d_model)

    def forward(self, x):
        x_mean=np.mean(x,axis=-1,keepdims=True) #per token
        x_var=np.var(x,axis=-1,keepdims=True)
        self.eps=0.00000001
        x_hat=(x-x_mean)/np.sqrt(x_var + self.eps)
        out=x_hat*self.gamma + self.beta
        self.x=x
        self.x_hat=x_hat
        self.x_mean=x_mean
        self.x_var=x_var
        return out
    
    def backward(self,dout):
        self.grad_beta=np.sum(dout,axis=0)
        self.grad_gamma=np.sum(dout*self.x_hat , axis=0)
        self.dx_hat=dout*self.gamma
        N=self.d_model
        std=np.sqrt(self.x_var + self.eps )
        self.dx= (1/(self.d_model*std))*(N*self.dx_hat - np.sum(self.dx_hat,axis=-1,keepdims=True) - self.x_hat * np.sum(self.dx_hat*self.x_hat,axis=-1,keepdims=True)) 
        return self.dx
    

class ScaledDotProductAttention:

    def __init__(self):
        pass

    def forward(self,Q,K,V,mask=None):
        self.d_k=K.shape[-1]
        scores = Q@K.T / np.sqrt(self.d_k)
        if mask is not None:
            scores[mask]=-9999999999999
        weights=softmax(scores)
        output = np.dot(weights,V)
        self.scores=scores
        self.weights=weights
        self.Q=Q
        self.K=K
        self.V=V
        return output
    
    def backward(self,dout):
        dV = np.dot(self.weights.T , dout)
        d_weights=np.dot(dout,self.V.T)
        d_scores = softmax_backward(d_weights,self.weights)
        dQ = np.dot(d_scores , self.K)/np.sqrt(self.d_k)
        dK = np.dot(d_scores.T,self.Q)/np.sqrt(self.d_k)
        return dQ,dK,dV


class MultiHeadAttention:
    def __init__(self,d_model,h):
        assert d_model%h ==0
        self.d_model=d_model
        self.h=h
        self.d_k=d_model//h
        
        self.W_Q = [np.random.randn(d_model,self.d_k)*0.01 for _ in range(h)]
        self.W_K = [np.random.randn(d_model,self.d_k)*0.01 for _ in range(h)]
        self.W_V = [np.random.randn(d_model,self.d_k)*0.01 for _ in range(h)]
        self.W_O = np.random.randn(d_model, d_model)*0.01
        self.attention_heads=[ScaledDotProductAttention() for _ in range(h)]

        self.grad_W_O = np.zeros((d_model, d_model))
        self.grad_W_Q = [np.zeros((d_model, self.d_k)) for _ in range(h)]
        self.grad_W_K = [np.zeros((d_model, self.d_k)) for _ in range(h)]
        self.grad_W_V = [np.zeros((d_model, self.d_k)) for _ in range(h)]

    def forward(self, q_input, k_input, v_input, mask=None):
        # save all three inputs for backward
        self.q_input = q_input
        self.k_input = k_input
        self.v_input = v_input
        self.head_outputs = []

        for i in range(self.h):
            Q = q_input @ self.W_Q[i]
            K = k_input @ self.W_K[i]
            V = v_input @ self.W_V[i]
            out = self.attention_heads[i].forward(Q, K, V, mask)
            self.head_outputs.append(out)

        self.concat = np.concatenate(self.head_outputs, axis=-1)
        output = self.concat @ self.W_O
        return output

    def backward(self, dout):
        d_concat = dout @ self.W_O.T
        self.grad_W_O += self.concat.T @ dout
        d_heads = np.split(d_concat, self.h, axis=-1)

        dq_total = np.zeros_like(self.q_input)
        dk_total = np.zeros_like(self.k_input)
        dv_total = np.zeros_like(self.v_input)

        for i in range(self.h):
            dQ, dK, dV = self.attention_heads[i].backward(d_heads[i])

            self.grad_W_Q[i] += self.q_input.T @ dQ
            self.grad_W_K[i] += self.k_input.T @ dK
            self.grad_W_V[i] += self.v_input.T @ dV

            dq_total += dQ @ self.W_Q[i].T
            dk_total += dK @ self.W_K[i].T
            dv_total += dV @ self.W_V[i].T

        return dq_total, dk_total, dv_total
    

class FFN:
    def __init__(self,d_model,d_ff):
        self.d_model=d_model
        self.d_ff=d_ff
        self.W1=np.random.randn(self.d_model,self.d_ff)*0.01
        self.b1=np.random.randn(self.d_ff,)*0.01
        self.W2=np.random.randn(self.d_ff,d_model)*0.01
        self.b2=np.random.randn(self.d_model,)*0.01
        
        self.grad_W1=np.zeros((self.d_model,self.d_ff))
        self.grad_b1=np.zeros((self.d_ff,))
        self.grad_W2=np.zeros((self.d_ff,d_model))
        self.grad_b2=np.zeros((self.d_model,))

    def forward(self,x):
        self.h=relu(x@self.W1 + self.b1)
        self.out=self.h@self.W2 + self.b2
        self.x=x
        return self.out
    
    def backward(self,dout):
        self.grad_W2=self.h.T @ dout
        self.grad_b2=np.sum(dout,axis=0)
        dh=dout @ self.W2.T
        dh_relu=relu_backward(dh,self.h)
        self.grad_W1=self.x.T @ dh_relu
        self.grad_b1=np.sum(dh_relu,axis=0)
        dx=dh_relu @ self.W1.T
        return dx

        
class EncoderBlock:
    def __init__(self,d_model,h,d_ff):
        self.d_model = d_model
        self.h=h
        self.d_ff=d_ff
        self.mha=MultiHeadAttention(d_model,h)
        self.ffn=FFN(d_model,d_ff)
        self.norm1=LayerNorm(d_model)
        self.norm2=LayerNorm(d_model)

    def forward(self,x,mask=None):
        x = self.norm1.forward(x + self.mha.forward(x, x, x, mask))  # ← fixed
        x = self.norm2.forward(x + self.ffn.forward(x))
        return x
    
    def backward(self,dout):
        d_norm2_in = self.norm2.backward(dout)
        d_ffn_in = self.ffn.backward(d_norm2_in)
        dx1 = d_norm2_in + d_ffn_in

        d_norm1_in = self.norm1.backward(dx1)
        dq, dk, dv = self.mha.backward(d_norm1_in)  
        dx = d_norm1_in + dq + dk + dv              

        return dx
    

class DecoderBlock:
    def __init__(self,d_model,h,d_ff):
        self.d_model=d_model
        self.h=h
        self.d_ff=d_ff
        self.mha1=MultiHeadAttention(d_model,h)
        self.mha2=MultiHeadAttention(d_model,h)
        self.ffn=FFN(d_model,d_ff)
        self.norm1=LayerNorm(d_model)
        self.norm2=LayerNorm(d_model)
        self.norm3=LayerNorm(d_model)

    #inc_out = encoder part output 
    #tgt_mask = target mask (causal mask) np.tril(np.ones((seq_len,seq_len)))==0
    #used in decoder self attention
    #src_mask = prevents attention to padding tokens and used in cross attention
    def forward(self,x,enc_out,src_mask=None,tgt_mask=None):
        x=self.norm1.forward((x + self.mha1.forward(x,x,x,tgt_mask)))
        x=self.norm2.forward(x + self.mha2.forward(x,enc_out,enc_out,src_mask))
        x=self.norm3.forward(x+self.ffn.forward(x))
        return x
    
    def backward(self,dout):
        d_norm3_in = self.norm3.backward(dout)
        d_ffn = self.ffn.backward(d_norm3_in)
        
        dx2= d_norm3_in + d_ffn

        d_norm2_in=self.norm2.backward(dx2)
        dQ,dK,dV=self.mha2.backward(d_norm2_in)
        
        dx1 = d_norm2_in + dQ
        d_enc_out=dK+dV

        d_norm1_in=self.norm1.backward(dx1)
        dQ1,dK1,dV1= self.mha1.backward(d_norm1_in)
        
        dx= d_norm1_in + dQ1 + dK1 +dV1

        return dx , d_enc_out


class Transformer:
    def __init__(self,vocab_size,d_model,h,d_ff,N,max_seq_len):
        self.vocab_size=vocab_size
        self.d_model=d_model
        self.d_ff=d_ff
        self.N=N
        self.max_seq_len=max_seq_len
        self.h=h
        self.src_embedding=EmbeddingLayer(d_model,vocab_size)
        self.encoder_blocks=[EncoderBlock(d_model,h,d_ff) for _ in range(N)]
        self.tgt_embedding=EmbeddingLayer(d_model,vocab_size)
        self.decoder_blocks=[DecoderBlock(d_model,h,d_ff) for _ in range(N)]
        self.W_out=np.random.randn(d_model,vocab_size)*0.01
        self.grad_W_out=np.zeros((d_model,vocab_size))

    def forward(self,src,tgt):
        src_seq_len = len(src)
        tgt_seq_len = len(tgt)
        x=self.src_embedding.forward(src) + PositionalEncoding(src_seq_len,self.d_model)
        for block in self.encoder_blocks : 
            x=block.forward(x)
        enc_out= x

        x = self.tgt_embedding.forward(tgt) + PositionalEncoding(tgt_seq_len,self.d_model)
        tgt_mask=np.tril(np.ones((tgt_seq_len,tgt_seq_len)))==0
        for block in self.decoder_blocks:
            x=block.forward(x,enc_out,tgt_mask=tgt_mask)
        self.decoder_out=x
        self.enc_out=enc_out
        logits=x@self.W_out
        return logits


    def backward(self,dlogits):
        self.grad_W_out += self.decoder_out.T @ dlogits
        dx= dlogits @ self.W_out.T
        d_enc_out_total = np.zeros_like(self.enc_out)
        for block in reversed(self.decoder_blocks):
            dx,d_enc_out=block.backward(dx)
            d_enc_out_total += d_enc_out

        dx_enc = d_enc_out_total
        for block in reversed(self.encoder_blocks):
            dx_enc=block.backward(dx_enc)

        self.src_embedding.backward(dx_enc)
        self.tgt_embedding.backward(dx)


def clip_gradients(gradients, max_norm=1.0):
    """Scale down all gradients if their total norm exceeds max_norm."""
    total_norm = np.sqrt(sum(np.sum(g**2) for g in gradients))
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-9)
        return [g * scale for g in gradients]
    return gradients

class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr
    
    def step(self, transformer):
        """Update all weights using stored gradients."""

        transformer.src_embedding.E -= self.lr * transformer.src_embedding.grad_E
        transformer.tgt_embedding.E -= self.lr * transformer.tgt_embedding.grad_E
        
        transformer.W_out -= self.lr * transformer.grad_W_out
        
        # encoder blocks
        for block in transformer.encoder_blocks:
            
            for i in range(block.mha.h):
                block.mha.W_Q[i] -= self.lr * block.mha.grad_W_Q[i]
                block.mha.W_K[i] -= self.lr * block.mha.grad_W_K[i]
                block.mha.W_V[i] -= self.lr * block.mha.grad_W_V[i]
            block.mha.W_O -= self.lr * block.mha.grad_W_O
            
            block.ffn.W1 -= self.lr * block.ffn.grad_W1
            block.ffn.b1 -= self.lr * block.ffn.grad_b1
            block.ffn.W2 -= self.lr * block.ffn.grad_W2
            block.ffn.b2 -= self.lr * block.ffn.grad_b2
            
            block.norm1.gamma -= self.lr * block.norm1.grad_gamma
            block.norm1.beta  -= self.lr * block.norm1.grad_beta
            block.norm2.gamma -= self.lr * block.norm2.grad_gamma
            block.norm2.beta  -= self.lr * block.norm2.grad_beta

        # decoder blocks
        for block in transformer.decoder_blocks:
            for i in range(block.mha1.h):
                block.mha1.W_Q[i] -= self.lr * block.mha1.grad_W_Q[i]
                block.mha1.W_K[i] -= self.lr * block.mha1.grad_W_K[i]
                block.mha1.W_V[i] -= self.lr * block.mha1.grad_W_V[i]
            block.mha1.W_O -= self.lr * block.mha1.grad_W_O
            for i in range(block.mha2.h):
                block.mha2.W_Q[i] -= self.lr * block.mha2.grad_W_Q[i]
                block.mha2.W_K[i] -= self.lr * block.mha2.grad_W_K[i]
                block.mha2.W_V[i] -= self.lr * block.mha2.grad_W_V[i]
            block.mha2.W_O -= self.lr * block.mha2.grad_W_O
            block.ffn.W1 -= self.lr * block.ffn.grad_W1
            block.ffn.b1 -= self.lr * block.ffn.grad_b1
            block.ffn.W2 -= self.lr * block.ffn.grad_W2
            block.ffn.b2 -= self.lr * block.ffn.grad_b2
            block.norm1.gamma -= self.lr * block.norm1.grad_gamma
            block.norm1.beta  -= self.lr * block.norm1.grad_beta
            block.norm2.gamma -= self.lr * block.norm2.grad_gamma
            block.norm2.beta  -= self.lr * block.norm2.grad_beta
            block.norm3.gamma -= self.lr * block.norm3.grad_gamma
            block.norm3.beta  -= self.lr * block.norm3.grad_beta


class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr    = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps   = eps
        self.t     = 0        # timestep
        self.m     = {}       # first moment
        self.v     = {}       # second moment

    def update(self, param, grad, key):
        if key not in self.m:
            self.m[key] = np.zeros_like(param)
            self.v[key] = np.zeros_like(param)

        self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grad
        self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grad**2

        m_hat = self.m[key] / (1 - self.beta1**self.t)
        v_hat = self.v[key] / (1 - self.beta2**self.t)

        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return param

    def step(self, transformer):
        self.t += 1

        # embeddings
        transformer.src_embedding.E = self.update(
            transformer.src_embedding.E, transformer.src_embedding.grad_E, 'src_emb')
        transformer.tgt_embedding.E = self.update(
            transformer.tgt_embedding.E, transformer.tgt_embedding.grad_E, 'tgt_emb')
        transformer.W_out = self.update(
            transformer.W_out, transformer.grad_W_out, 'W_out')

        # encoder blocks
        for i, block in enumerate(transformer.encoder_blocks):
            for j in range(block.mha.h):
                block.mha.W_Q[j] = self.update(block.mha.W_Q[j], block.mha.grad_W_Q[j], f'enc_{i}_WQ_{j}')
                block.mha.W_K[j] = self.update(block.mha.W_K[j], block.mha.grad_W_K[j], f'enc_{i}_WK_{j}')
                block.mha.W_V[j] = self.update(block.mha.W_V[j], block.mha.grad_W_V[j], f'enc_{i}_WV_{j}')
            block.mha.W_O = self.update(block.mha.W_O, block.mha.grad_W_O, f'enc_{i}_WO')
            block.ffn.W1  = self.update(block.ffn.W1, block.ffn.grad_W1, f'enc_{i}_W1')
            block.ffn.b1  = self.update(block.ffn.b1, block.ffn.grad_b1, f'enc_{i}_b1')
            block.ffn.W2  = self.update(block.ffn.W2, block.ffn.grad_W2, f'enc_{i}_W2')
            block.ffn.b2  = self.update(block.ffn.b2, block.ffn.grad_b2, f'enc_{i}_b2')
            block.norm1.gamma = self.update(block.norm1.gamma, block.norm1.grad_gamma, f'enc_{i}_n1g')
            block.norm1.beta  = self.update(block.norm1.beta,  block.norm1.grad_beta,  f'enc_{i}_n1b')
            block.norm2.gamma = self.update(block.norm2.gamma, block.norm2.grad_gamma, f'enc_{i}_n2g')
            block.norm2.beta  = self.update(block.norm2.beta,  block.norm2.grad_beta,  f'enc_{i}_n2b')

        # decoder blocks
        for i, block in enumerate(transformer.decoder_blocks):
            for j in range(block.mha1.h):
                block.mha1.W_Q[j] = self.update(block.mha1.W_Q[j], block.mha1.grad_W_Q[j], f'dec_{i}_mha1_WQ_{j}')
                block.mha1.W_K[j] = self.update(block.mha1.W_K[j], block.mha1.grad_W_K[j], f'dec_{i}_mha1_WK_{j}')
                block.mha1.W_V[j] = self.update(block.mha1.W_V[j], block.mha1.grad_W_V[j], f'dec_{i}_mha1_WV_{j}')
            block.mha1.W_O = self.update(block.mha1.W_O, block.mha1.grad_W_O, f'dec_{i}_mha1_WO')
            for j in range(block.mha2.h):
                block.mha2.W_Q[j] = self.update(block.mha2.W_Q[j], block.mha2.grad_W_Q[j], f'dec_{i}_mha2_WQ_{j}')
                block.mha2.W_K[j] = self.update(block.mha2.W_K[j], block.mha2.grad_W_K[j], f'dec_{i}_mha2_WK_{j}')
                block.mha2.W_V[j] = self.update(block.mha2.W_V[j], block.mha2.grad_W_V[j], f'dec_{i}_mha2_WV_{j}')
            block.mha2.W_O = self.update(block.mha2.W_O, block.mha2.grad_W_O, f'dec_{i}_mha2_WO')
            block.ffn.W1  = self.update(block.ffn.W1, block.ffn.grad_W1, f'dec_{i}_W1')
            block.ffn.b1  = self.update(block.ffn.b1, block.ffn.grad_b1, f'dec_{i}_b1')
            block.ffn.W2  = self.update(block.ffn.W2, block.ffn.grad_W2, f'dec_{i}_W2')
            block.ffn.b2  = self.update(block.ffn.b2, block.ffn.grad_b2, f'dec_{i}_b2')
            block.norm1.gamma = self.update(block.norm1.gamma, block.norm1.grad_gamma, f'dec_{i}_n1g')
            block.norm1.beta  = self.update(block.norm1.beta,  block.norm1.grad_beta,  f'dec_{i}_n1b')
            block.norm2.gamma = self.update(block.norm2.gamma, block.norm2.grad_gamma, f'dec_{i}_n2g')
            block.norm2.beta  = self.update(block.norm2.beta,  block.norm2.grad_beta,  f'dec_{i}_n2b')
            block.norm3.gamma = self.update(block.norm3.gamma, block.norm3.grad_gamma, f'dec_{i}_n3g')
            block.norm3.beta  = self.update(block.norm3.beta,  block.norm3.grad_beta,  f'dec_{i}_n3b')


def zero_grad(transformer):
    transformer.src_embedding.grad_E[:] = 0
    transformer.tgt_embedding.grad_E[:] = 0
    transformer.grad_W_out[:] = 0

    for block in transformer.encoder_blocks:
        for i in range(block.mha.h):
            block.mha.grad_W_Q[i][:] = 0
            block.mha.grad_W_K[i][:] = 0
            block.mha.grad_W_V[i][:] = 0
        block.mha.grad_W_O[:] = 0
        block.ffn.grad_W1[:] = 0
        block.ffn.grad_b1[:] = 0
        block.ffn.grad_W2[:] = 0
        block.ffn.grad_b2[:] = 0
        block.norm1.grad_gamma[:] = 0
        block.norm1.grad_beta[:] = 0
        block.norm2.grad_gamma[:] = 0
        block.norm2.grad_beta[:] = 0

    for block in transformer.decoder_blocks:
        for i in range(block.mha1.h):
            block.mha1.grad_W_Q[i][:] = 0
            block.mha1.grad_W_K[i][:] = 0
            block.mha1.grad_W_V[i][:] = 0
        block.mha1.grad_W_O[:] = 0
        for i in range(block.mha2.h):
            block.mha2.grad_W_Q[i][:] = 0
            block.mha2.grad_W_K[i][:] = 0
            block.mha2.grad_W_V[i][:] = 0
        block.mha2.grad_W_O[:] = 0
        block.ffn.grad_W1[:] = 0
        block.ffn.grad_b1[:] = 0
        block.ffn.grad_W2[:] = 0
        block.ffn.grad_b2[:] = 0
        block.norm1.grad_gamma[:] = 0
        block.norm1.grad_beta[:] = 0
        block.norm2.grad_gamma[:] = 0
        block.norm2.grad_beta[:] = 0
        block.norm3.grad_gamma[:] = 0
        block.norm3.grad_beta[:] = 0


def save_model(transformer, path):
    """Save all weights to a .npz file."""
    weights = {}
    
    # embeddings
    weights['src_emb'] = transformer.src_embedding.E
    weights['tgt_emb'] = transformer.tgt_embedding.E
    weights['W_out']   = transformer.W_out

    # encoder blocks
    for i, block in enumerate(transformer.encoder_blocks):
        for j in range(block.mha.h):
            weights[f'enc_{i}_mha_WQ_{j}'] = block.mha.W_Q[j]
            weights[f'enc_{i}_mha_WK_{j}'] = block.mha.W_K[j]
            weights[f'enc_{i}_mha_WV_{j}'] = block.mha.W_V[j]
        weights[f'enc_{i}_mha_WO']     = block.mha.W_O
        weights[f'enc_{i}_ffn_W1']     = block.ffn.W1
        weights[f'enc_{i}_ffn_b1']     = block.ffn.b1
        weights[f'enc_{i}_ffn_W2']     = block.ffn.W2
        weights[f'enc_{i}_ffn_b2']     = block.ffn.b2
        weights[f'enc_{i}_norm1_g']    = block.norm1.gamma
        weights[f'enc_{i}_norm1_b']    = block.norm1.beta
        weights[f'enc_{i}_norm2_g']    = block.norm2.gamma
        weights[f'enc_{i}_norm2_b']    = block.norm2.beta

    # decoder blocks
    for i, block in enumerate(transformer.decoder_blocks):
        for j in range(block.mha1.h):
            weights[f'dec_{i}_mha1_WQ_{j}'] = block.mha1.W_Q[j]
            weights[f'dec_{i}_mha1_WK_{j}'] = block.mha1.W_K[j]
            weights[f'dec_{i}_mha1_WV_{j}'] = block.mha1.W_V[j]
        weights[f'dec_{i}_mha1_WO']     = block.mha1.W_O
        for j in range(block.mha2.h):
            weights[f'dec_{i}_mha2_WQ_{j}'] = block.mha2.W_Q[j]
            weights[f'dec_{i}_mha2_WK_{j}'] = block.mha2.W_K[j]
            weights[f'dec_{i}_mha2_WV_{j}'] = block.mha2.W_V[j]
        weights[f'dec_{i}_mha2_WO']     = block.mha2.W_O
        weights[f'dec_{i}_ffn_W1']      = block.ffn.W1
        weights[f'dec_{i}_ffn_b1']      = block.ffn.b1
        weights[f'dec_{i}_ffn_W2']      = block.ffn.W2
        weights[f'dec_{i}_ffn_b2']      = block.ffn.b2
        weights[f'dec_{i}_norm1_g']     = block.norm1.gamma
        weights[f'dec_{i}_norm1_b']     = block.norm1.beta
        weights[f'dec_{i}_norm2_g']     = block.norm2.gamma
        weights[f'dec_{i}_norm2_b']     = block.norm2.beta
        weights[f'dec_{i}_norm3_g']     = block.norm3.gamma
        weights[f'dec_{i}_norm3_b']     = block.norm3.beta

    np.savez(path, **weights)
    print(f"Model saved to {path}")


def load_model(transformer, path):
    """Load weights from a .npz file into an existing transformer."""
    weights = np.load(path)

    # embeddings
    transformer.src_embedding.E = weights['src_emb']
    transformer.tgt_embedding.E = weights['tgt_emb']
    transformer.W_out            = weights['W_out']

    # encoder blocks
    for i, block in enumerate(transformer.encoder_blocks):
        for j in range(block.mha.h):
            block.mha.W_Q[j] = weights[f'enc_{i}_mha_WQ_{j}']
            block.mha.W_K[j] = weights[f'enc_{i}_mha_WK_{j}']
            block.mha.W_V[j] = weights[f'enc_{i}_mha_WV_{j}']
        block.mha.W_O    = weights[f'enc_{i}_mha_WO']
        block.ffn.W1     = weights[f'enc_{i}_ffn_W1']
        block.ffn.b1     = weights[f'enc_{i}_ffn_b1']
        block.ffn.W2     = weights[f'enc_{i}_ffn_W2']
        block.ffn.b2     = weights[f'enc_{i}_ffn_b2']
        block.norm1.gamma = weights[f'enc_{i}_norm1_g']
        block.norm1.beta  = weights[f'enc_{i}_norm1_b']
        block.norm2.gamma = weights[f'enc_{i}_norm2_g']
        block.norm2.beta  = weights[f'enc_{i}_norm2_b']

    # decoder blocks
    for i, block in enumerate(transformer.decoder_blocks):
        for j in range(block.mha1.h):
            block.mha1.W_Q[j] = weights[f'dec_{i}_mha1_WQ_{j}']
            block.mha1.W_K[j] = weights[f'dec_{i}_mha1_WK_{j}']
            block.mha1.W_V[j] = weights[f'dec_{i}_mha1_WV_{j}']
        block.mha1.W_O    = weights[f'dec_{i}_mha1_WO']
        for j in range(block.mha2.h):
            block.mha2.W_Q[j] = weights[f'dec_{i}_mha2_WQ_{j}']
            block.mha2.W_K[j] = weights[f'dec_{i}_mha2_WK_{j}']
            block.mha2.W_V[j] = weights[f'dec_{i}_mha2_WV_{j}']
        block.mha2.W_O    = weights[f'dec_{i}_mha2_WO']
        block.ffn.W1      = weights[f'dec_{i}_ffn_W1']
        block.ffn.b1      = weights[f'dec_{i}_ffn_b1']
        block.ffn.W2      = weights[f'dec_{i}_ffn_W2']
        block.ffn.b2      = weights[f'dec_{i}_ffn_b2']
        block.norm1.gamma = weights[f'dec_{i}_norm1_g']
        block.norm1.beta  = weights[f'dec_{i}_norm1_b']
        block.norm2.gamma = weights[f'dec_{i}_norm2_g']
        block.norm2.beta  = weights[f'dec_{i}_norm2_b']
        block.norm3.gamma = weights[f'dec_{i}_norm3_g']
        block.norm3.beta  = weights[f'dec_{i}_norm3_b']

    print(f"Model loaded from {path}")