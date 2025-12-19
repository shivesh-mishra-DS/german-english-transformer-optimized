import argparse
import pickle
import random
import math
import time
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ==================================================================================
# 1. SETUP & REPRODUCIBILITY
# ==================================================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs

# ==================================================================================
# 2. DATA CLASSES
# ==================================================================================

class Vocabulary:
    def __init__(self, vocab_path):
        with open(vocab_path, "rb") as f:
            vocab = pickle.load(f)
        self.word2idx = vocab.word2idx
        self.idx2word = vocab.idx2word

    def __len__(self):
        return len(self.word2idx)


class TransformerDataset(Dataset):
    def __init__(self, src_path, tgt_path, src_vocab, tgt_vocab, max_len=100):
        with open(src_path, "r", encoding="utf-8") as f:
            self.src_sentences = [line.strip() for line in f]
        with open(tgt_path, "r", encoding="utf-8") as f:
            self.tgt_sentences = [line.strip() for line in f]

        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.src_sentences)

    def __getitem__(self, idx):
        src = self.src_sentences[idx].lower().split()[: self.max_len]
        tgt = self.tgt_sentences[idx].lower().split()[: self.max_len]

        src_ids = [2] + [self.src_vocab.word2idx.get(w, 1) for w in src] + [3]
        tgt_ids = [2] + [self.tgt_vocab.word2idx.get(w, 1) for w in tgt] + [3]

        pad_len = self.max_len + 2
        src_ids += [0] * (pad_len - len(src_ids))
        tgt_ids += [0] * (pad_len - len(tgt_ids))

        return {
            "src": torch.tensor(src_ids[:pad_len], dtype=torch.long),
            "tgt": torch.tensor(tgt_ids[:pad_len], dtype=torch.long),
        }

def collate_batch(batch):
    src = torch.stack([item["src"] for item in batch])
    tgt = torch.stack([item["tgt"] for item in batch])
    return {"src": src, "tgt": tgt}

# ==================================================================================
# 3. MODEL ARCHITECTURE
# ==================================================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class TransformerModel(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=256, n_heads=8, n_layers=6, d_ff=1024, dropout=0.1):
        super().__init__()
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model)

        enc_layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        dec_layer = nn.TransformerDecoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_layers)

        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        self.d_model = d_model

    def forward(self, src, tgt, src_pad_mask=None, tgt_pad_mask=None, tgt_causal_mask=None):
        src_emb = self.positional_encoding(self.src_embedding(src) * math.sqrt(self.d_model))
        tgt_emb = self.positional_encoding(self.tgt_embedding(tgt) * math.sqrt(self.d_model))
        
        memory = self.encoder(src_emb, src_key_padding_mask=src_pad_mask)
        
        out = self.decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,
        )
        return self.fc_out(out)

# ==================================================================================
# 4. TRAINING UTILITIES
# ==================================================================================

def create_mask(src, tgt, device):
    src_pad_mask = (src == 0)
    tgt_pad_mask = (tgt == 0)
    seq_len = tgt.shape[1]
    tgt_causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(device)
    return src_pad_mask, tgt_pad_mask, tgt_causal_mask


def train_epoch(model, dataloader, optimizer, criterion, device, epoch, num_epochs):
    model.train()
    total_loss = 0.0
    
    print(f"\n[Epoch {epoch}/{num_epochs}] Training...")
    
    for batch_idx, batch in enumerate(dataloader, start=1):
        src = batch["src"].to(device)
        tgt = batch["tgt"].to(device)

        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        src_pad_mask, tgt_pad_mask, tgt_causal_mask = create_mask(src, tgt_input, device)

        logits = model(
            src, 
            tgt_input, 
            src_pad_mask=src_pad_mask, 
            tgt_pad_mask=tgt_pad_mask, 
            tgt_causal_mask=tgt_causal_mask
        )

        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_output.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % 100 == 0:
            print(f"  Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f}")

    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in dataloader:
            src = batch["src"].to(device)
            tgt = batch["tgt"].to(device)
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            src_pad_mask, tgt_pad_mask, tgt_causal_mask = create_mask(src, tgt_input, device)

            logits = model(src, tgt_input, src_pad_mask, tgt_pad_mask, tgt_causal_mask)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_output.reshape(-1))
            total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity

# ==================================================================================
# 5. MAIN EXECUTION
# ==================================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data/IWSLT14_real")
    parser.add_argument("--num_epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    
    # NEW ARGUMENTS FOR EFFICIENCY ENGINEERING
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    # Print the config so you can verify it in your logs
    print(f"CONFIG: {args.num_epochs} Epochs | d_model: {args.d_model} | n_heads: {args.n_heads}")
    print("=" * 60)

    data_dir = Path(args.data_dir)
    de_vocab = Vocabulary(data_dir / "preprocessed" / "de_vocab.pkl")
    en_vocab = Vocabulary(data_dir / "preprocessed" / "en_vocab.pkl")
    
    train_dataset = TransformerDataset(data_dir / "train.de", data_dir / "train.en", de_vocab, en_vocab)
    valid_dataset = TransformerDataset(data_dir / "valid.de", data_dir / "valid.en", de_vocab, en_vocab)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    # PASS THE ARGUMENTS HERE
    model = TransformerModel(
        len(de_vocab), 
        len(en_vocab),
        d_model=args.d_model,
        n_heads=args.n_heads
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    best_val_ppl = float("inf")
    print("\nStarting Training Loop...")
    
    for epoch in range(1, args.num_epochs + 1):
        start_time = time.time()
        
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, epoch, args.num_epochs)
        train_ppl = math.exp(train_loss)
        
        val_loss, val_ppl = validate(model, valid_loader, criterion, device)
        
        end_time = time.time()
        epoch_mins, epoch_secs = epoch_time(start_time, end_time)

        print(f"\nEpoch: {epoch:02d} | Time: {epoch_mins}m {epoch_secs}s")
        print(f"\tTrain Loss: {train_loss:.3f} | Train PPL: {train_ppl:.2f}")
        print(f"\t Val. Loss: {val_loss:.3f} |  Val. PPL: {val_ppl:.2f}")

        if val_ppl < best_val_ppl:
            best_val_ppl = val_ppl
            # Save with a specific name so you don't overwrite your big model
            save_name = f"best_transformer_d{args.d_model}_h{args.n_heads}.pt"
            torch.save(model.state_dict(), save_name)
            print(f"\t>>> Model Saved as {save_name}! (Improved PPL: {best_val_ppl:.2f})")
        else:
            print(f"\t>>> No improvement.")

    print(f"\nDONE. Best Validation Perplexity: {best_val_ppl:.2f}")

if __name__ == "__main__":
    main()