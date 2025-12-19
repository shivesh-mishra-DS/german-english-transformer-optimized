import torch
import os
from train_transformer_iwslt import TransformerModel

def get_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def print_size(name, d_model, n_heads):
    model = TransformerModel(len(de_vocab), len(en_vocab), d_model=d_model, n_heads=n_heads)
    params = get_params(model)
    print(f"{name}: {params:,} parameters")
    return params

# Dummy Vocab needed to init model
class Vocabulary:
    def __init__(self): self.word2idx = {}
    def __len__(self): return 8000 # Dummy size

de_vocab = Vocabulary()
en_vocab = Vocabulary()

print("="*40)
print("📏 MODEL SIZE COMPARISON")
print("="*40)

# Original
p_orig = print_size("Original (256/8)", 256, 8)

# Optimized
p_opt = print_size("Optimized (192/6)", 192, 6)

# Calc Reduction
reduction = ((p_orig - p_opt) / p_orig) * 100
print("-" * 40)
print(f"📉 SIZE REDUCTION: {reduction:.2f}% SMALLER")
print("="*40)