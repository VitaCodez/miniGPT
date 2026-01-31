import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MHC_Layer(nn.Module):
    """
    Manifold-Constrained Hyper-Connections (mHC) Layer.
    Wraps a sub-layer (e.g., Attention or MLP) with n-stream residual connections.
    """
    def __init__(self, d_model, n_streams=4, sub_layer=None):
        super().__init__()
        self.d_model = d_model
        self.n_streams = n_streams
        self.sub_layer = sub_layer # The function F in the paper

        # Dimensions: input is (B, T, n*d_model) if we treat x as flattened
        # But for convenience, we might keep it as (B, T, n, d_model)
        
        # Learnable gating factors (alpha)
        self.alpha_pre = nn.Parameter(torch.tensor(0.1))
        self.alpha_post = nn.Parameter(torch.tensor(0.1))
        self.alpha_res = nn.Parameter(torch.tensor(0.1))

        # Linear projections for dynamic mappings (phi)
        # Input to these is flattened x_l: (B, T, n*d_model)
        # Output sizes:
        # phi_pre:  (n*d_model) -> n
        # phi_post: (n*d_model) -> n
        # phi_res:  (n*d_model) -> n*n
        self.phi_pre = nn.Linear(n_streams * d_model, n_streams, bias=False)
        self.phi_post = nn.Linear(n_streams * d_model, n_streams, bias=False)
        self.phi_res = nn.Linear(n_streams * d_model, n_streams * n_streams, bias=False)

        # Static mappings (biases b)
        self.b_pre = nn.Parameter(torch.zeros(1, n_streams))
        self.b_post = nn.Parameter(torch.zeros(1, n_streams))
        self.b_res = nn.Parameter(torch.eye(n_streams).view(1, n_streams * n_streams)) # Initialize close to identity

        # RMSNorm for the dynamic coefficient calculation
        self.rms_norm = nn.RMSNorm(n_streams * d_model)


    def sinkhorn_knopp(self, log_alpha, n_iters=20):
        """
        Applies Sinkhorn-Knopp algorithm to project matrix onto Birkhoff polytope.
        Eq. (9) in paper.
        log_alpha: (B, T, n, n) - Unconstrained logits (before exp)
        """
        # Ensure positivity (Eq 9 uses exp)
        matrix = torch.exp(log_alpha) 
        
        for _ in range(n_iters):
            # Row normalization
            matrix = matrix / (matrix.sum(dim=-1, keepdim=True) + 1e-6)
            # Column normalization
            matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + 1e-6)
            
        return matrix

    def get_mappings(self, x_flat):
        """
        Calculates H_pre, H_post, H_res based on input x.
        Eq. (7) and (8).
        x_flat: (B, T, n*d_model)
        """
        # Norm x for coefficient calc
        x_norm = self.rms_norm(x_flat) 

        # Dynamic Mappings (Eq 7)
        # H_tilde_pre: (B, T, n)
        h_tilde_pre = self.alpha_pre * self.phi_pre(x_norm) + self.b_pre
        
        # H_tilde_post: (B, T, n)
        h_tilde_post = self.alpha_post * self.phi_post(x_norm) + self.b_post
        
        # H_tilde_res: (B, T, n*n)
        h_tilde_res = self.alpha_res * self.phi_res(x_norm) + self.b_res
        
        # Manifold Constraints (Eq 8)
        # H_pre: (B, T, 1, n) -> Sigmoid
        H_pre = torch.sigmoid(h_tilde_pre).unsqueeze(-2) 

        # H_post: (B, T, n, 1) -> 2 * Sigmoid
        H_post = (2 * torch.sigmoid(h_tilde_post)).unsqueeze(-1)

        # H_res: (B, T, n, n) -> Sinkhorn
        B, T, _ = x_flat.size()
        h_tilde_res_reshaped = h_tilde_res.view(B, T, self.n_streams, self.n_streams)
        H_res = self.sinkhorn_knopp(h_tilde_res_reshaped)

        return H_pre, H_post, H_res

    def forward(self, x):
        """
        x: (B, T, n, d_model) - n-stream residual state
        """
        B, T, n, d = x.size()
        x_flat = x.view(B, T, n * d) # Flatten for coefficient calculation

        # 1. Calculate Mappings
        H_pre, H_post, H_res = self.get_mappings(x_flat)

        # 2. Pre-Mapping: Aggregate streams to layer input
        # H_pre: (B, T, 1, n), x: (B, T, n, d) -> (B, T, 1, d)
        # We broadcast the math: Input to F is typically (B, T, d)
        # x_layer_in = sum(H_pre * x)
        # efficiently: (B,T,1,n) @ (B,T,n,d) -> (B,T,1,d)
        x_layer_in = torch.matmul(H_pre, x).squeeze(-2) # (B, T, d)

        # 3. Apply Sub-Layer (F)
        if self.sub_layer is not None:
            # F(x, W)
            x_layer_out = self.sub_layer(x_layer_in) # (B, T, d)
        else:
            x_layer_out = x_layer_in # Identity path if no sublayer

        # 4. Post-Mapping: Distribute layer output back to streams
        # H_post: (B, T, n, 1), x_layer_out: (B, T, 1, d) -> (B, T, n, d)
        # (B,T,n,1) * (B,T,1,d) -> (B,T,n,d) via broadcasting
        x_layer_out_expanded = H_post * x_layer_out.unsqueeze(-2)

        # 5. Residual Mapping (Mixing streams)
        # H_res: (B, T, n, n), x: (B, T, n, d) -> (B, T, n, d)
        x_res_mixed = torch.matmul(H_res, x)

        # 6. Final Combination (Eq 3)
        # x_{l+1} = H_res * x_l + H_post * F(...)
        x_next = x_res_mixed + x_layer_out_expanded

        return x_next
