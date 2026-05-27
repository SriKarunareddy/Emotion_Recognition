from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, criterion: nn.Module, device: torch.device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        optimizer.zero_grad()
        outputs = model(**{k: v for k, v in batch.items() if k in ["mel", "input_ids", "attention_mask"]})
        if isinstance(outputs, tuple):
            logits = outputs[0]
        else:
            logits = outputs
        loss = criterion(logits, batch["label"])
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch["label"].size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == batch["label"]).sum().item()
        total += batch["label"].size(0)
    return total_loss / total, correct / total


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_keys = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            outputs = model(**{k: v for k, v in batch.items() if k in ["mel", "input_ids", "attention_mask"]})
            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs
            loss = criterion(logits, batch["label"])
            total_loss += loss.item() * batch["label"].size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == batch["label"]).sum().item()
            total += batch["label"].size(0)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(batch["label"].cpu().numpy().tolist())
            if "key" in batch:
                all_keys.extend(batch["key"])
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "predictions": all_preds,
        "labels": all_labels,
        "keys": all_keys,
    }


def save_model(model: nn.Module, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
