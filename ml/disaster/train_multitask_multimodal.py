import os
import argparse
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from transformers import AutoTokenizer, AutoModel
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import joblib

# ---------------------------
# Device
# ---------------------------
def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

DEVICE = get_device()

# ---------------------------
# Args
# ---------------------------
def build_argparser():
    p = argparse.ArgumentParser(description="Train multimodal (text+image) multitask classifiers on CrisisMMD.")

    # Accept either separate train/test or a single dataset with split column
    p.add_argument("--train", type=str, help="Path to training CSV")
    p.add_argument("--test", type=str, help="Path to test CSV")
    p.add_argument("--dataset", type=str, help="Single CSV with a 'split' column (train/test)")

    # Column names (defaults match YOUR files)
    p.add_argument("--text-col", default="text")
    p.add_argument("--image-col", default="image_path")
    p.add_argument("--info-col", default="informative_label")
    p.add_argument("--hum-col",  default="humanitarian_label")
    p.add_argument("--dmg-col",  default="damage_label")

    # Model + batching
    p.add_argument("--out", type=str, required=True, help="Path to save joblib bundle")
    p.add_argument("--text-model", type=str, default="bert-base-uncased")
    p.add_argument("--text-maxlen", type=int, default=128)
    p.add_argument("--text-batch", type=int, default=32)
    p.add_argument("--image-batch", type=int, default=16)

    # Misc
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-test", type=int, default=0)
    return p

# ---------------------------
# Data loading
# ---------------------------
def load_data(args) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str,str]]:
    TEXT, IMG, INFO, HUM, DMG = args.text_col, args.image_col, args.info_col, args.hum_col, args.dmg_col
    required = [TEXT, IMG, INFO, HUM, DMG]

    if args.dataset:
        df = pd.read_csv(args.dataset)
        if "split" not in df.columns:
            raise ValueError("--dataset must contain a 'split' column with values 'train'/'test'")
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"--dataset missing columns: {missing}")
        train_df = df[df["split"].str.lower() == "train"].copy()
        test_df  = df[df["split"].str.lower() == "test"].copy()
    elif args.train and args.test:
        train_df = pd.read_csv(args.train)
        test_df  = pd.read_csv(args.test)
        mtr = [c for c in required if c not in train_df.columns]
        mte = [c for c in required if c not in test_df.columns]
        if mtr: raise ValueError(f"--train is missing columns: {mtr}")
        if mte: raise ValueError(f"--test  is missing columns: {mte}")
    else:
        raise ValueError("Provide either --dataset (with split) OR both --train and --test")

    # Clean
    for df_ in (train_df, test_df):
        df_[TEXT] = df_[TEXT].fillna("").astype(str)
        df_[IMG]  = df_[IMG].fillna("").astype(str)
        for col in [INFO, HUM, DMG]:
            df_[col] = df_[col].astype(str)

    if args.shuffle:
        train_df = train_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    if args.limit_train > 0:
        train_df = train_df.head(args.limit_train).copy()
    if args.limit_test > 0:
        test_df = test_df.head(args.limit_test).copy()

    colmap = {"TEXT": TEXT, "IMG": IMG, "INFO": INFO, "HUM": HUM, "DMG": DMG}
    return train_df, test_df, colmap

# ---------------------------
# Encoders
# ---------------------------
class TextEncoder:
    def __init__(self, model_name: str, max_length: int = 128):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval().to(DEVICE)
        self.max_length = max_length

    @torch.no_grad()
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        enc = self.tok(texts, return_tensors="pt", truncation=True, padding=True, max_length=self.max_length)
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        out = self.model(**enc)
        return out.last_hidden_state[:, 0, :].detach().cpu().numpy()  # (B, 768)

class ImageEncoder:
    def __init__(self):
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = torch.nn.Sequential(*list(resnet.children())[:-1]).to(DEVICE)  # -> [B, 2048, 1, 1]
        self.backbone.eval()
        self.tf = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _load(self, p: str) -> torch.Tensor:
        try:
            if not p or not os.path.exists(p):
                raise FileNotFoundError
            img = Image.open(p).convert("RGB")
            return self.tf(img)
        except Exception:
            return torch.zeros(3, 224, 224)

    @torch.no_grad()
    def encode_batch(self, paths: List[str]) -> np.ndarray:
        batch = torch.stack([self._load(p) for p in paths], dim=0).to(DEVICE)
        feats = self.backbone(batch).squeeze(-1).squeeze(-1)  # (B, 2048)
        return feats.detach().cpu().numpy()

# ---------------------------
# Feature extraction
# ---------------------------
def batched(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i+n]

def extract_features(texts, image_paths, text_enc, img_enc, tb, ib) -> np.ndarray:
    tfeats, ifeats = [], []
    for chunk in tqdm(list(batched(texts, tb)), desc="Encode text", ncols=100):
        tfeats.append(text_enc.encode_batch(chunk))
    for chunk in tqdm(list(batched(image_paths, ib)), desc="Encode images", ncols=100):
        ifeats.append(img_enc.encode_batch(chunk))
    Tfeat = np.vstack(tfeats) if tfeats else np.zeros((0, 768), dtype=np.float32)
    Ifeat = np.vstack(ifeats) if ifeats else np.zeros((0, 2048), dtype=np.float32)
    assert Tfeat.shape[0] == Ifeat.shape[0], "Mismatch in text/image rows"
    return np.hstack([Tfeat, Ifeat])  # (N, 2816)

# ---------------------------
# Train/Eval one head
# ---------------------------
def train_head(Xtr, ytr):
    le = LabelEncoder()
    y = le.fit_transform(ytr)
    clf = LogisticRegression(max_iter=1000, multi_class="auto")
    clf.fit(Xtr, y)
    return clf, le

def eval_head(name, clf, le, Xte, yte):
    y_true = le.transform(yte)
    y_pred = clf.predict(Xte)
    print(f"\n==== {name} — Classification Report ====")
    print(classification_report(y_true, y_pred, target_names=le.classes_))

# ---------------------------
# Main
# ---------------------------
def main():
    args = build_argparser().parse_args()
    print("Device:", DEVICE)

    train_df, test_df, C = load_data(args)
    TEXT, IMG, INFO, HUM, DMG = C["TEXT"], C["IMG"], C["INFO"], C["HUM"], C["DMG"]

    text_enc = TextEncoder(args.text_model, args.text_maxlen)
    img_enc  = ImageEncoder()

    Xtr = extract_features(train_df[TEXT].tolist(), train_df[IMG].tolist(),
                           text_enc, img_enc, args.text_batch, args.image_batch)
    Xte = extract_features(test_df[TEXT].tolist(),  test_df[IMG].tolist(),
                           text_enc, img_enc, args.text_batch, args.image_batch)

    heads: Dict[str, Dict[str, object]] = {}
    for col, nice in [(INFO, "Informative"), (HUM, "Humanitarian"), (DMG, "Damage")]:
        clf, le = train_head(Xtr, train_df[col].tolist())
        eval_head(nice, clf, le, Xte, test_df[col].tolist())
        # Save under canonical keys expected by the API: informative/humanitarian/damage
        key = {"informative_label":"informative",
               "humanitarian_label":"humanitarian",
               "damage_label":"damage"}.get(col, col)
        heads[key] = {"clf": clf, "label_encoder": le}

    bundle = {
        "text_model_name": args.text_model,
        "image_model_name": "resnet50",
        "feature_dim": Xtr.shape[1],
        "heads": heads,                       # must include 'informative','humanitarian','damage'
        "meta": {"text_maxlen": args.text_maxlen},
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    print(f"\n✅ Saved model bundle to: {out_path}")

if __name__ == "__main__":
    main()
