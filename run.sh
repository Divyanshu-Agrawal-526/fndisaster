#!/usr/bin/env bash
set -e
echo "fndisaster-app runner"
if [ -d ".venv" ]; then
  echo "Activating .venv"
  source .venv/bin/activate
fi
echo "Installing dependencies (this may take a while)..."
pip install --upgrade pip
pip install torch torchvision torchaudio || true
pip install -r requirements.txt
# Preprocess if datasets present
if [ -d "datasets" ]; then
  mkdir -p data
  if [ -f "datasets/gossipcop_fake.csv" ]; then
    python ml/fake_news/preprocess_fakenews_csv.py --root datasets --out data/fake_news.csv
  fi
  if [ -d "datasets/CrisisMMD" ]; then
    python ml/disaster/preprocess_crisismmd_multitask.py --annotations datasets/CrisisMMD/annotations --images datasets/CrisisMMD/data_image --out data/crisismmd_multitask.csv
  fi
else
  echo "No datasets/ directory found; skipping preprocessing."
fi
# Train if CSVs exist
if [ -f "data/fake_news.csv" ]; then
  echo "Training fake news model..."
  python ml/fake_news/train_fn_bert.py --dataset data/fake_news.csv --out backend/app/models/fn_bert_tfidf.joblib
fi
if [ -f "data/crisismmd_multitask.csv" ]; then
  echo "Training disaster multitask model..."
  python ml/disaster/train_multitask_multimodal.py --dataset data/crisismmd_multitask.csv --out backend/app/models/crisismmd_multitask_mm.joblib
fi
echo "Starting FastAPI server on port 8000..."
uvicorn backend.app.main:app --reload --port 8000
