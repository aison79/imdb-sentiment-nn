# IMDb sentiment classifier

Course project by Li Mingze. The training pipeline transforms IMDb reviews into TF-IDF features and trains a small PyTorch feedforward neural network for positive and negative sentiment. It uses the instructor's course sample, imdb_top_500.csv, and does not use the rating field. The vectorizer is fitted on the training split only. Results are reported on the stratified held-out split.

## Local verification

Use Python 3.13. The first run fetches the course CSV and verifies its checksum. If you already have that exact file, place it at data/imdb_top_500.csv.

```sh
python -m pip install -r requirements.txt
python train.py
python predict.py "A wonderful film with a moving story and great performances."
```

The model directory contains model.pt, vectorizer.pkl, config.json, metrics.json and the model card. The prediction command loads the saved artifacts. Its score is a model output and has not been calibrated.

## GitHub Actions deployment

In the GitHub repository under Settings → Secrets and variables → Actions:

1. Add the repository variable HF_REPO_ID with the value YOUR_HF_USERNAME/imdb-sentiment-nn.
2. Add the repository secret HF_TOKEN using a Hugging Face token with write access to the target model repository.

The workflow runs on pushes to main or master and can be run manually from Actions. It trains on the GitHub runner, tests one prediction from the saved model, and uploads the artifacts to the Hugging Face model repository. If the token can create the target repository, the workflow creates it on the first successful run. Otherwise, create an empty public model repository first and grant the token write access to it. Submit the GitHub repository and Hugging Face model repository URLs after the workflow succeeds.

Course references: [task instructions](https://github.com/reveurmichael/machine_learning_2026_spring/blob/master/session-3/practice-huggingface-with-github-ci-cd.md) and [dataset](https://github.com/reveurmichael/machine_learning_2026_spring/blob/master/session-400/datasets/imdb_top_500.csv).
