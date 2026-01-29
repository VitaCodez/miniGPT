import torch
import torch.nn as nn
import torch.nn.functional as F
from selfAttention import SelfAttention
from MLP import MLP
import math

class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, batch_size=8):
        super().__init__()
        self.MLP = MLP(d_model, 4*d_model)
        self.selfAttention = SelfAttention(d_model, n_heads)

        #self.ln1 = nn.LayerNorm(d_model)
        #self.ln2 = nn.LayerNorm(d_model)
        self.ln1 = nn.RMSNorm(d_model)
        self.ln2 = nn.RMSNorm(d_model)
    
    def forward(self, x):
        x = x + self.selfAttention(self.ln1(x))
        x = x + self.MLP(self.ln2(x))
        return x