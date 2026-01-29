import torch
import torch.nn as nn
import torch.nn.functional as F
from selfAttention import SelfAttention
from decoderBlock import DecoderBlock
from MLP import MLP
import math

class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, max_seq_len):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([DecoderBlock(d_model, n_heads) for _ in range(n_layers)])
        #self.ln_f = nn.LayerNorm(d_model)
        self.ln_f = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.drop = nn.Dropout(0.1)
        self.max_seq_len = max_seq_len
    
    
    def forward(self, x):
        tok = self.token_embedding(x)
        positions = torch.arange(0, x.size(1), device=x.device).unsqueeze(0)
        pos = self.pos_embedding(positions)
        x = self.drop(tok + pos)

        for block in self.blocks:
            x= block(x)
        x = self.ln_f(x)
        logits =self.head(x)

        return logits
    
    def generate(self, idx, max_new_tokens, temperature=1.0):
        # idx shape: (batch, seq_len)
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len:]

            logits = self.forward(idx_cond)
            logits = logits[:, -1, :] / self.temperature
            

            probs = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_token], dim=1)

        return idx

