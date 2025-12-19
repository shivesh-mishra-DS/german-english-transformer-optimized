"""
DATA PREPROCESSING FOR IWSLT14 GERMAN-ENGLISH

Tokenizes raw sentences, builds vocabularies, and creates PyTorch DataLoaders.

Usage:
    py data_preprocessing.py --data_dir .\data\IWSLT14_real
"""

import os
import argparse
import pickle
from pathlib import Path
from typing import List, Dict, Tuple
import json
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader


class Vocabulary:
    """Build and manage vocabulary."""
    
    def __init__(self):
        self.word2idx = {'<PAD>': 0, '<UNK>': 1, '<BOS>': 2, '<EOS>': 3}
        self.idx2word = {0: '<PAD>', 1: '<UNK>', 2: '<BOS>', 3: '<EOS>'}
        self.word_count = Counter()
    
    def add_word(self, word: str):
        """Add word to vocabulary."""
        self.word_count[word] += 1
    
    def build(self, min_freq: int = 2):
        """Build vocabulary from word counts."""
        idx = 4
        for word, count in self.word_count.most_common():
            if count >= min_freq:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1
    
    def encode(self, words: List[str]) -> List[int]:
        """Convert words to indices."""
        return [self.word2idx.get(w, 1) for w in words]  # 1 = UNK
    
    def decode(self, indices: List[int]) -> List[str]:
        """Convert indices to words."""
        return [self.idx2word.get(i, '<UNK>') for i in indices]
    
    def __len__(self):
        return len(self.word2idx)


class TranslationDataset(Dataset):
    """PyTorch dataset for parallel sentences."""
    
    def __init__(self, src_sentences: List[str], tgt_sentences: List[str],
                 src_vocab: Vocabulary, tgt_vocab: Vocabulary, max_len: int = 100):
        self.src_sentences = src_sentences
        self.tgt_sentences = tgt_sentences
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len
    
    def __len__(self):
        return len(self.src_sentences)
    
    def __getitem__(self, idx):
        src = self.src_sentences[idx].lower().split()[:self.max_len]
        tgt = self.tgt_sentences[idx].lower().split()[:self.max_len]
        
        # Encode
        src_ids = [2] + self.src_vocab.encode(src) + [3]  # BOS + sentence + EOS
        tgt_ids = [2] + self.tgt_vocab.encode(tgt) + [3]
        
        # Pad
        src_ids += [0] * (self.max_len + 2 - len(src_ids))
        tgt_ids += [0] * (self.max_len + 2 - len(tgt_ids))
        
        return {
            'src': torch.tensor(src_ids[:self.max_len + 2], dtype=torch.long),
            'tgt': torch.tensor(tgt_ids[:self.max_len + 2], dtype=torch.long)
        }


def collate_batch(batch):
    """Collate batch for DataLoader."""
    src_batch = torch.stack([item['src'] for item in batch])
    tgt_batch = torch.stack([item['tgt'] for item in batch])
    return {'src': src_batch, 'tgt': tgt_batch}


class DataPreprocessor:
    """Complete preprocessing pipeline."""
    
    def __init__(self, data_dir: str, verbose: bool = True):
        self.data_dir = Path(data_dir)
        self.verbose = verbose
        self.de_vocab = Vocabulary()
        self.en_vocab = Vocabulary()
    
    def load_files(self):
        """Load parallel sentence files."""
        de_file = self.data_dir / 'train.de'
        en_file = self.data_dir / 'train.en'
        
        if not de_file.exists() or not en_file.exists():
            raise FileNotFoundError(f"Missing files in {self.data_dir}")
        
        with open(de_file, 'r', encoding='utf-8') as f:
            de_sentences = f.readlines()
        
        with open(en_file, 'r', encoding='utf-8') as f:
            en_sentences = f.readlines()
        
        return de_sentences, en_sentences
    
    def build_vocabularies(self, de_sentences: List[str], en_sentences: List[str]):
        """Build vocabularies from training data."""
        if self.verbose:
            print("[PREPROCESSING] Building vocabularies...")
        
        # Count words
        for sent in de_sentences:
            for word in sent.lower().split():
                self.de_vocab.add_word(word)
        
        for sent in en_sentences:
            for word in sent.lower().split():
                self.en_vocab.add_word(word)
        
        # Build
        self.de_vocab.build(min_freq=2)
        self.en_vocab.build(min_freq=2)
        
        if self.verbose:
            print(f"  German vocabulary size: {len(self.de_vocab):,}")
            print(f"  English vocabulary size: {len(self.en_vocab):,}\n")
    
    def preprocess(self, batch_size: int = 32):
        """Complete preprocessing pipeline."""
        
        if self.verbose:
            print("="*80)
            print("PREPROCESSING IWSLT14 DATASET")
            print("="*80 + "\n")
        
        # Load
        if self.verbose:
            print("[PREPROCESSING] Loading files...")
        de_train, en_train = self.load_files()
        
        # Load validation
        de_valid_file = self.data_dir / 'valid.de'
        en_valid_file = self.data_dir / 'valid.en'
        de_test_file = self.data_dir / 'test.de'
        en_test_file = self.data_dir / 'test.en'
        
        if de_valid_file.exists() and en_valid_file.exists():
            with open(de_valid_file, 'r', encoding='utf-8') as f:
                de_valid = f.readlines()
            with open(en_valid_file, 'r', encoding='utf-8') as f:
                en_valid = f.readlines()
        else:
            de_valid, en_valid = [], []
        
        if de_test_file.exists() and en_test_file.exists():
            with open(de_test_file, 'r', encoding='utf-8') as f:
                de_test = f.readlines()
            with open(en_test_file, 'r', encoding='utf-8') as f:
                en_test = f.readlines()
        else:
            de_test, en_test = [], []
        
        if self.verbose:
            print(f"  Training: {len(de_train):,} pairs")
            print(f"  Validation: {len(de_valid):,} pairs")
            print(f"  Test: {len(de_test):,} pairs\n")
        
        # Build vocabularies
        self.build_vocabularies(de_train, en_train)
        
        # Create datasets
        if self.verbose:
            print("[PREPROCESSING] Creating datasets...")
        
        train_dataset = TranslationDataset(de_train, en_train, self.de_vocab, self.en_vocab)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_batch)
        
        if de_valid:
            val_dataset = TranslationDataset(de_valid, en_valid, self.de_vocab, self.en_vocab)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
        else:
            val_loader = None
        
        if de_test:
            test_dataset = TranslationDataset(de_test, en_test, self.de_vocab, self.en_vocab)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
        else:
            test_loader = None
        
        if self.verbose:
            print(f"  Training batches: {len(train_loader)}")
            if val_loader:
                print(f"  Validation batches: {len(val_loader)}")
            if test_loader:
                print(f"  Test batches: {len(test_loader)}\n")
        
        # Save vocabularies
        if self.verbose:
            print("[PREPROCESSING] Saving artifacts...")
        
        preprocessed_dir = self.data_dir / 'preprocessed'
        preprocessed_dir.mkdir(exist_ok=True)
        
        with open(preprocessed_dir / 'de_vocab.pkl', 'wb') as f:
            pickle.dump(self.de_vocab, f)
        
        with open(preprocessed_dir / 'en_vocab.pkl', 'wb') as f:
            pickle.dump(self.en_vocab, f)
        
        # Save metadata
        metadata = {
            'train_size': len(de_train),
            'valid_size': len(de_valid),
            'test_size': len(de_test),
            'de_vocab_size': len(self.de_vocab),
            'en_vocab_size': len(self.en_vocab),
            'batch_size': batch_size
        }
        
        with open(preprocessed_dir / 'preprocessing_info.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        if self.verbose:
            print(f"  ✓ de_vocab.pkl")
            print(f"  ✓ en_vocab.pkl")
            print(f"  ✓ preprocessing_info.json\n")
            
            print("="*80)
            print("PREPROCESSING COMPLETE")
            print("="*80)
            print()
        
        return train_loader, val_loader, test_loader


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess IWSLT14 data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=r"""
Examples:
  py data_preprocessing.py --data_dir .\data\IWSLT14_real
  py data_preprocessing.py --data_dir .\data\IWSLT14_real --batch_size 64
        """
    )
    
    parser.add_argument('--data_dir', type=str, default=r'.\data\IWSLT14_real',
                       help='Data directory with train.de, train.en, etc.')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for DataLoaders')
    
    args = parser.parse_args()
    
    # Preprocess
    preprocessor = DataPreprocessor(args.data_dir)
    train_loader, val_loader, test_loader = preprocessor.preprocess(batch_size=args.batch_size)
    
    print("✅ Preprocessing complete!")
    print(f"   Data location: {args.data_dir}")
    print(f"   Ready for training with: py train_transformer_iwslt.py --data_dir {args.data_dir}\n")


if __name__ == '__main__':
    main()
