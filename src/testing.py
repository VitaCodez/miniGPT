from transformer import Transformer
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

tokenizer = Tokenizer.from_file("../data/tokenizer.json")
model = Transformer(vocab_size=50000, d_model=384, n_heads=6, n_layers=8, max_seq_len=384)
model.load_state_dict(torch.load(r"..\models\model7_geminiVersion.pth", weights_only=True))
model.to(device)  # Move the model to GPU for testing
model.eval()  # Set the model to evaluation mode



#prompt = "Hello how are "
#prompt = input("Enter your prompt: ") or prompt
#start_token = torch.tensor([tokenizer.encode(prompt).ids]).to(device)
#generated_sequence = model.generate(start_token, max_new_tokens=100)
#print("Generated sequence:", tokenizer.decode(generated_sequence[0].tolist()))



prompt = input("Enter your prompt: ") or "Working hours had been "
x = "drastically increased in anticipation of Hate Week."
encoded = tokenizer.encode(prompt).ids
start_tokens = torch.tensor([encoded]).to(device)
print("Encoded tokens:", encoded)
# Generate continuation
with torch.no_grad():
    output = model.generate(
        start_tokens,
        max_new_tokens=100,
        temperature=0.8)

decoded = tokenizer.decode(output[0].tolist())
print("\nDecoded output:")
print(decoded)