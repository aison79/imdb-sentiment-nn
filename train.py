import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn

from network import build_model


DATA = Path("data/imdb_top_500.csv")
DATA_URL = (
    "https://raw.githubusercontent.com/reveurmichael/"
    "machine_learning_2026_spring/1e3de9191dd8cc523727486a9c357bd405ffd4a5/session-400/datasets/imdb_top_500.csv"
)
DATA_SHA256 = "23b5d6f040bcf36b648ed8fedb4cad57a6713f2b53abf07a29e947c34486178e"
SEED = 42
HIDDEN_SIZE = 64
EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 0.001


def load_reviews(path: Path) -> tuple[list[str], list[int]]:
    if not path.exists():
        with urlopen(DATA_URL, timeout=45) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != DATA_SHA256:
            raise ValueError("Downloaded CSV differs from the verified course dataset.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("Use the verified course copy of imdb_top_500.csv.")

    reviews = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            cleaned = " ".join(row["text"].replace("<br />", " ").split())
            label = int(row["label"])
            if label not in (0, 1) or not cleaned:
                raise ValueError("Expected nonempty text and labels of 0 or 1.")
            key = cleaned.casefold()
            if key in reviews and reviews[key][1] != label:
                raise ValueError("Duplicate text has conflicting labels.")
            reviews[key] = cleaned, label
    texts, labels = zip(*reviews.values())
    return list(texts), list(labels)


def save_json(path: Path, values: dict) -> None:
    path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")


def train(data_path: Path, model_dir: Path) -> None:
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    texts, labels = load_reviews(data_path)
    train_text, test_text, train_y, test_y = train_test_split(
        texts, labels, test_size=0.2, random_state=SEED, stratify=labels
    )

    vectorizer = TfidfVectorizer(
        max_features=5000, min_df=2, ngram_range=(1, 2), dtype=np.float32
    )
    train_x = torch.from_numpy(vectorizer.fit_transform(train_text).toarray())
    test_x = torch.from_numpy(vectorizer.transform(test_text).toarray())
    targets = torch.tensor(train_y, dtype=torch.float32)

    model = build_model(train_x.shape[1], HIDDEN_SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for epoch in range(EPOCHS):
        permutation = torch.randperm(len(train_y))
        total_loss = 0.0
        for indices in permutation.split(BATCH_SIZE):
            logits = model(train_x[indices]).squeeze(1)
            loss = loss_fn(logits, targets[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
        print(f"Epoch {epoch + 1:2d}/{EPOCHS}: loss={total_loss / len(train_y):.4f}")

    model.eval()
    with torch.inference_mode():
        predicted = (model(test_x).squeeze(1) >= 0).to(torch.int64).numpy()
    metrics = {
        "train_size": len(train_y),
        "test_size": len(test_y),
        "accuracy": float(accuracy_score(test_y, predicted)),
        "macro_f1": float(f1_score(test_y, predicted, average="macro")),
        "majority_class_accuracy": max(test_y.count(0), test_y.count(1)) / len(test_y),
        "confusion_matrix_label_order": [0, 1],
        "confusion_matrix": confusion_matrix(test_y, predicted, labels=[0, 1]).tolist(),
    }
    config = {
        "architecture": "TF-IDF -> Linear -> ReLU -> Dropout(0.2) -> Linear",
        "input_size": train_x.shape[1],
        "hidden_size": HIDDEN_SIZE,
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "threshold": 0.5,
        "labels": {"0": "negative", "1": "positive"},
        "dataset_sha256": DATA_SHA256,
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "model.pt")
    joblib.dump(vectorizer, model_dir / "vectorizer.pkl")
    save_json(model_dir / "config.json", config)
    save_json(model_dir / "metrics.json", metrics)
    (model_dir / "README.md").write_text(
        "---\n"
        "pipeline_tag: text-classification\n"
        "language: en\n"
        "tags:\n"
        "- pytorch\n"
        "- sentiment-analysis\n"
        "---\n\n"
        "# IMDb Sentiment Classifier\n\n"
        "Course exercise by Li Mingze. A TF-IDF vectorizer and a shallow PyTorch "
        "MLP trained on the instructor's IMDb sample. Use the source project's "
        "predict.py for inference.\n\n"
        f"Held-out accuracy: {metrics['accuracy']:.2%}. "
        f"Macro F1: {metrics['macro_f1']:.4f}.\n\n"
        "These numbers describe the course subset only. The classifier has "
        "not been validated on other domains or languages.\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a CPU-based IMDb sentiment model.")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--model-dir", type=Path, default=Path("model"))
    args = parser.parse_args()
    train(args.data, args.model_dir)
