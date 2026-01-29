import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.nn import SiLU

class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            SiLU(),
            nn.Linear(hidden_dim, in_dim)
        )

    def forward(self, x):
        return self.net(x)