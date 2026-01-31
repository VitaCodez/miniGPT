import torch
import sys
sys.path.append('src')

from transformer import Transformer

def verify_mhc():
    print("Initializing Transformer with mHC...")
    vocab_size = 100
    d_model = 32
    n_heads = 4
    n_layers = 2
    max_seq_len = 10
    
    model = Transformer(vocab_size, d_model, n_heads, n_layers, max_seq_len)
    
    print("Creating dummy input...")
    input_ids = torch.randint(0, vocab_size, (2, 5)) # (Batch=2, Seq=5)
    
    print("Running forward pass...")
    try:
        logits = model(input_ids)
        print(f"Forward pass successful. Output shape: {logits.shape}")
        
        # Check if logits shape is (B, T, V)
        expected_shape = (2, 5, vocab_size)
        assert logits.shape == expected_shape, f"Expected {expected_shape}, got {logits.shape}"
        print("Shape verification passed.")
        
    except Exception as e:
        print(f"Forward pass failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    verify_mhc()
