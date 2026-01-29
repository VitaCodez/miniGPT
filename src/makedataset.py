import os
import re

input_folder = os.path.join("..", "data", "booksOfDataset")
master_text = ""

for filename in os.listdir(input_folder):
    if filename.endswith(".txt"):
        with open(os.path.join(input_folder, filename), 'r', encoding='utf-8') as f:
            # Add a separator to indicate the end of one book and start of the next
            master_text += f.read() + "\n\n###END_OF_DOCUMENT###\n\n"


# Regex to remove common book file metadata noise
# Example: Remove patterns like 'Page 15' or multiple blank lines
master_text = re.sub(r'Page\s+\d+', '', master_text, flags=re.IGNORECASE)
master_text = re.sub(r'\[\s*\d+\s*\]', '', master_text) # Remove common [1], [2] annotations
master_text = re.sub(r'\n\s*\n\s*\n+', '\n\n', master_text) # Collapse 3+ newlines into 2

# Convert to simple ASCII-compatible characters
master_text = master_text.replace("—", "--") # Em-dash to double hyphen
master_text = master_text.replace("“", "\"").replace("”", "\"")
master_text = master_text.encode("ascii", "ignore").decode("ascii") # Drop non-ASCII characters

# Simple example: split by paragraphs and use a set to remove exact duplicates
#paragraphs = master_text.split('\n\n')
#unique_paragraphs = set(paragraphs)
#master_text = '\n\n'.join(unique_paragraphs)


# Normalize whitespace
master_text = re.sub(r'[ \t]+', ' ', master_text)
master_text = master_text.strip()


with open(os.path.join("..", "data", "finalDataset2.txt"), 'w', encoding='utf-8') as f:
    f.write(master_text)

print(f"Cleaning complete. Final file size is: {os.path.getsize(os.path.join('..', 'data', 'finalDataset2.txt')) / (1024*1024):.2f} MB")