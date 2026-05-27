from pathlib import Path
import re
from typing import Optional
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer

EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "ps", "sad"]
EMOTION_TO_INDEX = {label: idx for idx, label in enumerate(EMOTION_LABELS)}


def load_metadata(metadata_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(metadata_csv)
    df = df[df["emotion"].isin(EMOTION_LABELS)].copy()
    df["label"] = df["emotion"].map(EMOTION_TO_INDEX)
    return df


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text


def build_tokenizer(model_name: str = "bert-base-uncased", max_length: int = 20):
    return BertTokenizer.from_pretrained(model_name, do_lower_case=True), max_length


def tokenize_text(tokenizer: BertTokenizer, text: str, max_length: int):
    cleaned = clean_text(text)
    encoded = tokenizer(
        cleaned,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {
        "input_ids": encoded["input_ids"].squeeze(0),
        "attention_mask": encoded["attention_mask"].squeeze(0),
    }


class SpeechDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, audio_dir: Path):
        self.data = dataframe.reset_index(drop=True)
        self.audio_dir = Path(audio_dir)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        filepath = Path(row["filepath"])
        filename = filepath.name.replace(".wav", ".npy")
        feature_path = self.audio_dir / filename
        mel = np.load(feature_path)
        mel = torch.tensor(mel, dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(row["label"], dtype=torch.long)
        return {"mel": mel, "label": label, "key": filepath.stem}


class TextDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, tokenizer: BertTokenizer, max_length: int = 20):
        self.data = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        tokens = tokenize_text(self.tokenizer, row["text"], self.max_length)
        label = torch.tensor(row["label"], dtype=torch.long)
        return {
            "input_ids": tokens["input_ids"],
            "attention_mask": tokens["attention_mask"],
            "label": label,
            "key": Path(row["filepath"]).stem,
        }


class FusionDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, audio_dir: Path, tokenizer: BertTokenizer, max_length: int = 20):
        self.data = dataframe.reset_index(drop=True)
        self.audio_dir = Path(audio_dir)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        filepath = Path(row["filepath"])
        filename = filepath.name.replace(".wav", ".npy")
        feature_path = self.audio_dir / filename
        mel = np.load(feature_path)
        mel = torch.tensor(mel, dtype=torch.float32).unsqueeze(0)
        tokens = tokenize_text(self.tokenizer, row["text"], self.max_length)
        label = torch.tensor(row["label"], dtype=torch.long)
        return {
            "mel": mel,
            "input_ids": tokens["input_ids"],
            "attention_mask": tokens["attention_mask"],
            "label": label,
            "key": filepath.stem,
        }
