import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.register_buffer("mask", torch.tril(torch.ones(1, 1, 1024, 1024)))
        self.getQKV = nn.Linear(d_model, 3*d_model)
        self.headsComb = nn.Linear(d_model, d_model)


    def forward(self, x):
        qkv = self.getQKV(x)
        q, k, v = qkv.split(self.d_model, dim=2)
        B, T, _ = x.size()
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        #att = q @ k.transpose(-2, -1) # shape (B, n_heads, T, T)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        #att = att / math.sqrt(self.head_dim)
        #att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))

        #weights = F.softmax(att, dim=-1)
        #out = weights @ v

        out = att.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        out = self.headsComb(out)
        return out
    
'''
x = torch.tensor(
    [[1, 2, 3, 4],
     [5, 6, 7, 8],
     [9, 10, 11, 12]])
# x shape: (3, 4)
y = x + torch.ones_like(x) 

print(1*6+2*7+3*8+4*9)  
print(x @ y.transpose(-2, -1))  # Matrix multiplication example
print(y @ x.transpose(-1, -2))  # Matrix multiplication example


               1 5 9        
2 3 4 5        2 6 10       2      3      4      5    40
6 7 8 9        3 7 11 === 1(6) + 2(7) + 3(8) + 4(9) = 80
10 11 12 13    4 8 12       10    11      12     13   120

'''