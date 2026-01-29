import torch
import torch.nn as nn
import torch.nn.functional as F
from selfAttention import SelfAttention
from decoderBlock import DecoderBlock
from MLP import MLP
import math
from tokenizers import Tokenizer
from transformer import Transformer
from datetime import datetime
from torch.cuda.amp import autocast, GradScaler
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

MODEL_NAME = "model7_geminiVersion"


def get_lr(step, warmup_steps, max_lr, min_lr, total_steps):
    # 1. Warmup phase
    if step < warmup_steps:
        return max_lr * (step / warmup_steps)
    
    # 2. Cosine decay phase
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine_decay




def train(model, data, epochs=1000, lr=1e-3, batch_size=64):
    START_TIME = time.time()
    model.to(device)
    data = data.to(device)

    scaler = GradScaler()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    loss_fn = nn.CrossEntropyLoss()

    # ---- LR Scheduler Settings ----
    warmup_steps = 2000
    max_lr = lr
    min_lr = 1e-5
    total_steps = epochs

    if data.size(1) > model.max_seq_len:
        raise ValueError("Data sequence length exceeds model's maximum sequence length.")

    for step in range(epochs):

        # ---- sample batch ----
        idx = torch.randint(0, data.size(0), (batch_size,))
        seq = data[idx]

        inp = seq[:, :-1]
        target = seq[:, 1:]

        optimizer.zero_grad()

        # ---- forward pass ----
        with autocast():
            out = model(inp)
            loss = loss_fn(out.reshape(-1, out.size(-1)), target.reshape(-1))

        # ---- backward pass (mixed precision) ----
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # ---- Update LR AFTER optimizer step ----
        lr_now = get_lr(step, warmup_steps, max_lr, min_lr, total_steps)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr_now

        # ---- logging ----
        if step % 5000 == 0:
            current_time = datetime.now().strftime("%H:%M")
            torch.save(model.state_dict(),
                       fr'..\models\{MODEL_NAME}_checkpoint.pth')

            print(f"Step {step}, Loss: {loss.item():.4f}, Time: {time.time() - START_TIME}, estimated total time: {(time.time() - START_TIME) / (step + 1) * epochs:.2f} seconds")
    
    torch.save(model.state_dict(), f'../models/{MODEL_NAME}.pth')
    print(f"Model saved to ../models/{MODEL_NAME}.pth")


tokenizer = Tokenizer.from_file("../data/tokenizer.json")
with open("../data/finalDataset2.txt", "r", encoding="utf-8") as f:
    text = f.read()
SEQ_LEN = 256  # sequence length for training
# break text into chunks of 256 characters each
chunks = [text[i:i+SEQ_LEN] for i in range(0, len(text), SEQ_LEN)]
encoded_chunks = []
for chunk in chunks:
    ids = tokenizer.encode(chunk).ids
    encoded_chunks.append(ids)
import torch

PAD_ID = tokenizer.token_to_id("[PAD]")
padded = []
for ids in encoded_chunks:
    if len(ids) >= SEQ_LEN:
        ids = ids[:SEQ_LEN]  # trim
    else:
        ids = ids + [PAD_ID] * (SEQ_LEN - len(ids))  # pad
    padded.append(ids)
data = torch.tensor(padded, dtype=torch.long)
print(data.shape)


trimmed_size = (data.size(0) // 400) * 400
data = data[:trimmed_size]
data = data.view(-1, 256)  # reshape to (num_sequences, seq_len)

model = Transformer(vocab_size=50000, d_model=384, n_heads=6, n_layers=8, max_seq_len=384)
train(model, data, epochs=100000, lr=3e-4, batch_size=24)

model.load_state_dict(torch.load(f"../models/{MODEL_NAME}.pth", weights_only=True))
model.to(device)  # Move the model to GPU for testing
model.eval()  # Set the model to evaluation mode
