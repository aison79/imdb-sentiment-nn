import os
from pathlib import Path

from huggingface_hub import HfApi


ARTIFACTS = ["model.pt", "vectorizer.pkl", "config.json", "metrics.json", "README.md"]


def upload() -> None:
    repo_id = os.environ.get("HF_REPO_ID", "").strip()
    token = os.environ.get("HF_TOKEN", "").strip()
    if repo_id.count("/") != 1 or not all(repo_id.split("/")) or not token:
        raise SystemExit("Set repository variable HF_REPO_ID (owner/model-name) and secret HF_TOKEN.")

    root = Path("model")
    missing = [name for name in ARTIFACTS if not (root / name).is_file()]
    if missing:
        raise SystemExit(f"Missing model artifacts: {', '.join(missing)}")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=root,
        allow_patterns=ARTIFACTS,
        commit_message="Publish model from GitHub Actions",
    )
    print(f"Model repository: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    upload()
