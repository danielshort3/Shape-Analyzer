"""A separately trained CPU baseline, independent of the deployed classifier."""
import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import cfg
from .split import examples


def tensors(images):
    x = torch.from_numpy(images).view(-1, 1, 28, 28).float().div(255)
    y = torch.arange(len(cfg.CLASSES)).repeat_interleave(len(x) // len(cfg.CLASSES))
    return TensorDataset(x, y)


def summarize(matrix):
    total = int(matrix.sum())
    correct = int(matrix.trace())
    return {
        "correct": correct, "total": total, "accuracy": correct / total,
        "recall": dict(zip(cfg.CLASSES, (matrix.diagonal() / matrix.sum(1)).tolist())),
        "class_order": cfg.CLASSES,
        "confusion_actual_rows_predicted_columns": matrix.tolist(),
    }


def run(cache):
    seed = 42
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    train, test, hashes = examples(cache, 5000, 1000)
    classifier = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 5),
    )
    optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)
    batches = DataLoader(tensors(train), batch_size=128, shuffle=True)
    for _ in range(5):
        for images, labels in batches:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(classifier(images), labels)
            loss.backward()
            optimizer.step()
    classifier.eval()
    matrix = np.zeros((5, 5), dtype=int)
    with torch.inference_mode():
        for images, truth in DataLoader(tensors(test), batch_size=128):
            guesses = classifier(images).argmax(1)
            np.add.at(matrix, (truth.numpy(), guesses.numpy()), 1)
    return {
        "model": "two-convolution CPU baseline", "seed": seed,
        "epochs": 5, "training_rows": len(train), "input_sha256": hashes,
        "torch": str(torch.__version__), "numpy": np.__version__, **summarize(matrix),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=cfg.CACHE_DIR, help="Folder of five QuickDraw .npy files")
    print(json.dumps(run(parser.parse_args().cache), indent=2))
