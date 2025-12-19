import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
import math
import re
import html
from pathlib import Path

# ==================================================================================
# 1. MODEL CLASSES (Must match your training exactly)
# ==================================================================================

class Vocabulary:
    def __init__(self, vocab_path):
        with open(vocab_path, "rb") as f:
            vocab = pickle.load(f)
        self.word2idx = vocab.word2idx
        self.idx2word = vocab.idx2word
    def __len__(self):
        return len(self.word2idx)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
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

    def encode(self, src):
        src_emb = self.positional_encoding(self.src_embedding(src) * math.sqrt(self.d_model))
        return self.encoder(src_emb)

    def decode(self, tgt, memory):
        tgt_emb = self.positional_encoding(self.tgt_embedding(tgt) * math.sqrt(self.d_model))
        return self.decoder(tgt_emb, memory)

# ==================================================================================
# 2. BEAM SEARCH LOGIC (The New Part)
# ==================================================================================

def beam_search_decode(model, src_tensor, beam_width=5, max_len=60, sos_idx=2, eos_idx=3, device='cuda'):
    """
    Decodes a sentence using Beam Search.
    Maintains 'beam_width' number of candidate sequences at each step.
    """
    model.eval()
    with torch.no_grad():
        # 1. Encode Source (once)
        memory = model.encode(src_tensor)
        
        # 2. Initialize the Beam
        # Each candidate is a tuple: (list_of_token_ids, log_probability_score)
        candidates = [([sos_idx], 0.0)]
        
        # 3. Loop through sequence length
        for _ in range(max_len):
            new_candidates = []
            
            for seq, score in candidates:
                # If sequence already ended with EOS, keep it as is
                if seq[-1] == eos_idx:
                    new_candidates.append((seq, score))
                    continue
                
                # Prepare input for decoder
                tgt_tensor = torch.LongTensor([seq]).to(device)
                
                # Decode one step
                output = model.decode(tgt_tensor, memory)
                
                # Get log probabilities for the last token
                # We use log_softmax because adding logs is more stable than multiplying probabilities
                logits = model.fc_out(output[:, -1, :])
                log_probs = F.log_softmax(logits, dim=-1) # Shape: (1, vocab_size)
                
                # Get top k (beam_width) likely next words
                topk_probs, topk_ids = torch.topk(log_probs, beam_width)
                
                # Create new candidates
                for i in range(beam_width):
                    token = topk_ids[0][i].item()
                    prob = topk_probs[0][i].item()
                    
                    new_seq = seq + [token]
                    new_score = score + prob # Add log probability
                    new_candidates.append((new_seq, new_score))
            
            # 4. Sort all new candidates by score (highest first) and keep top k
            # We normalize score by length to prevent penalizing long sentences
            ordered = sorted(new_candidates, key=lambda x: x[1] / len(x[0]), reverse=True)
            candidates = ordered[:beam_width]
            
            # Stop if all top candidates end with EOS
            if all(c[0][-1] == eos_idx for c in candidates):
                break
        
        # Return the best candidate's sequence
        best_seq = candidates[0][0]
        return best_seq

# ==================================================================================
# 3. TRANSLATION WRAPPER
# ==================================================================================

def translate_sentence(model, sentence, de_vocab, en_vocab, device):
    # Preprocessing (Regex to handle punctuation)
    sentence = sentence.lower()
    sentence = re.sub(r'([.,!?;])', r' \1 ', sentence)
    sentence = re.sub(r'\s+', ' ', sentence)

    # Tokenize
    tokens = [2] + [de_vocab.word2idx.get(w, 1) for w in sentence.split()] + [3]
    src_tensor = torch.LongTensor(tokens).unsqueeze(0).to(device)

    # --- USE BEAM SEARCH HERE ---
    tgt_indexes = beam_search_decode(
        model, 
        src_tensor, 
        beam_width=5,   # Higher = Better quality but slower (Try 3, 5, or 10)
        device=device
    )
    # ----------------------------

    # Convert IDs to Words
    translated_words = []
    for idx in tgt_indexes:
        word = en_vocab.idx2word.get(idx, "")
        if idx not in [2, 3, 0] and word not in ['<sos>', '<eos>', '<pad>']:
            translated_words.append(word)
    
    # Post-processing
    final_sentence = " ".join(translated_words)
    final_sentence = html.unescape(final_sentence) # Fix &apos; -> '
    
    # Fix spacing around punctuation (optional polish)
    final_sentence = re.sub(r'\s+([.,!?;])', r'\1', final_sentence)
    
    return final_sentence

# ==================================================================================
# 4. MAIN EXECUTION
# ==================================================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("./data/IWSLT14_real/preprocessed")
    model_path = "best_transformer.pt"

    print(f"Loading vocabularies...")
    try:
        de_vocab = Vocabulary(data_dir / "de_vocab.pkl")
        en_vocab = Vocabulary(data_dir / "en_vocab.pkl")
    except FileNotFoundError:
        print("ERROR: Vocab files not found.")
        exit()

    print(f"Loading model...")
    model = TransformerModel(len(de_vocab), len(en_vocab)).to(device)
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except FileNotFoundError:
        print("ERROR: Model file not found.")
        exit()

    print("\n" + "="*50)
    print(" GERMAN TO ENGLISH (BEAM SEARCH ENABLED)")
    print(" Beam Width = 5")
    print(" Type 'q' to quit.")
    print("="*50)

    while True:
        s = input("\nEnter German sentence: ")
        if s.lower() in ['q', 'quit']: break
        print(f"Translation: {translate_sentence(model, s, de_vocab, en_vocab, device)}")