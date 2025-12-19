# evaluate_transformer.py
import torch
import pickle
from train_transformer_iwslt import TransformerDataset, Vocabulary, collate_batch, TransformerModel
from torch.utils.data import DataLoader
from torch import nn
from pathlib import Path

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data_dir = Path("data/IWSLT14_real")
vocab_dir = data_dir / "preprocessed"

de_vocab = Vocabulary(vocab_dir / "de_vocab.pkl")
en_vocab = Vocabulary(vocab_dir / "en_vocab.pkl")

valid_dataset = TransformerDataset(
    data_dir / "valid.de",
    data_dir / "valid.en",
    de_vocab,
    en_vocab,
    max_len=100
)
valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False, collate_fn=collate_batch)

model = TransformerModel(
    src_vocab_size=len(de_vocab),
    tgt_vocab_size=len(en_vocab),
    d_model=256,
    n_heads=8,
    n_layers=6,
    d_ff=1024,
    dropout=0.1
).to(device)

model.load_state_dict(torch.load("best_transformer.pt", map_location=device))
model.eval()

criterion = nn.CrossEntropyLoss(ignore_index=0)

total_loss = 0
with torch.no_grad():
    for batch in valid_loader:
        src = batch["src"].to(device)
        tgt = batch["tgt"].to(device)
        src_pad_mask = src == 0
        tgt_pad_mask = tgt == 0
        output = model(src, tgt, src_mask=src_pad_mask, tgt_mask=tgt_pad_mask)
        loss = criterion(output.view(-1, output.size(-1)), tgt.view(-1))
        total_loss += loss.item()

avg_loss = total_loss / len(valid_loader)
ppl = torch.exp(torch.tensor(avg_loss))

print(f"\nValidation Loss: {avg_loss:.4f}")
print(f"Validation Perplexity: {ppl:.2f}")

