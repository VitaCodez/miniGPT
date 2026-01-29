import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

# Path to your dataset
DATASET_PATH = "finalDataset2.txt"

# Create an empty tokenizer with BPE model
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))

# Pre-tokenization by whitespace (standard for GPT-like)
tokenizer.pre_tokenizer = Whitespace()

# Trainer settings (you can adjust vocab_size)
trainer = BpeTrainer(
    vocab_size=50000,        # good default for LLM
    min_frequency=2,
    special_tokens=[
        "[PAD]", "[UNK]", "[BOS]", "[EOS]"
    ]
)

# Train tokenizer
tokenizer.train([DATASET_PATH], trainer)

# Save tokenizer
tokenizer.save("tokenizer.json")

print("Training done — tokenizer.json saved!")
