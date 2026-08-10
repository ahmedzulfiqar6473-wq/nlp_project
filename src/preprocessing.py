"""
Phase 1 - Data Preparation
Loads and cleans text classification datasets (SST-2 / IMDB / AG News)
and builds PyTorch DataLoaders ready for fine-tuning.
"""

import re
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer


def clean_text(text: str) -> str:
    """Basic text cleaning: strip HTML, extra whitespace, lowercase."""
    text = re.sub(r"<.*?>", " ", text)          # remove HTML tags (IMDB has these)
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # remove URLs
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_classification_dataset(name: str = "sst2"):
    """
    Loads one of: 'sst2' (binary sentiment), 'imdb' (binary sentiment),
    'ag_news' (4-class topic classification).
    Returns train/validation/test splits as HuggingFace Dataset objects.
    """
    if name == "sst2":
        ds = load_dataset("glue", "sst2")
        text_col, label_col = "sentence", "label"
        train, val, test = ds["train"], ds["validation"], ds["validation"]
    elif name == "imdb":
        ds = load_dataset("imdb")
        text_col, label_col = "text", "label"
        split = ds["train"].train_test_split(test_size=0.1, seed=42)
        train, val, test = split["train"], split["test"], ds["test"]
    elif name == "ag_news":
        ds = load_dataset("ag_news")
        text_col, label_col = "text", "label"
        split = ds["train"].train_test_split(test_size=0.1, seed=42)
        train, val, test = split["train"], split["test"], ds["test"]
    else:
        raise ValueError(f"Unknown dataset: {name}")

    def _clean(batch):
        batch[text_col] = [clean_text(t) for t in batch[text_col]]
        return batch

    train = train.map(_clean, batched=True)
    val = val.map(_clean, batched=True)
    test = test.map(_clean, batched=True)

    return train, val, test, text_col, label_col


class TextClassificationDataset(Dataset):
    """Wraps a HF dataset split + tokenizer into a PyTorch Dataset."""

    def __init__(self, hf_split, tokenizer, text_col, label_col, max_length=128):
        self.data = hf_split
        self.tokenizer = tokenizer
        self.text_col = text_col
        self.label_col = label_col
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        enc = self.tokenizer(
            row[self.text_col],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(row[self.label_col], dtype=torch.long)
        return item


def build_dataloaders(dataset_name="sst2", model_name="distilbert-base-uncased",
                       batch_size=16, max_length=128):
    """Convenience function used by finetune_bert.py"""
    train, val, test, text_col, label_col = load_classification_dataset(dataset_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_ds = TextClassificationDataset(train, tokenizer, text_col, label_col, max_length)
    val_ds = TextClassificationDataset(val, tokenizer, text_col, label_col, max_length)
    test_ds = TextClassificationDataset(test, tokenizer, text_col, label_col, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    num_labels = len(set(train[label_col]))
    return train_loader, val_loader, test_loader, tokenizer, num_labels


if __name__ == "__main__":
    train_loader, val_loader, test_loader, tok, n_labels = build_dataloaders("sst2", batch_size=8)
    batch = next(iter(train_loader))
    print("Batch keys:", list(batch.keys()))
    print("input_ids shape:", batch["input_ids"].shape)
    print("Number of labels:", n_labels)
