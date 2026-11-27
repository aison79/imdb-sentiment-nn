import argparse
import json
from pathlib import Path

import joblib
import torch

from network import build_model


def predict(text: str, model_dir: Path) -> dict:
    cleaned = " ".join(text.replace("<br />", " ").split())
    if not cleaned:
        raise ValueError("Provide a nonempty review.")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    # joblib uses pickle internally. Load the vectorizer only from a trusted build.
    vectorizer = joblib.load(model_dir / "vectorizer.pkl")
    model = build_model(config["input_size"], config["hidden_size"])
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    with torch.inference_mode():
        features = torch.from_numpy(vectorizer.transform([cleaned]).toarray())
        probability = model(features).sigmoid().item()
    label = str(int(probability >= config["threshold"]))
    return {"label": config["labels"][label], "positive_score": round(probability, 4)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify an English movie review.")
    parser.add_argument("review")
    parser.add_argument("--model-dir", type=Path, default=Path("model"))
    args = parser.parse_args()
    print(json.dumps(predict(args.review, args.model_dir)))
