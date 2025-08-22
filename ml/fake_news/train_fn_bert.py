import argparse, joblib
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sentence_transformers import SentenceTransformer

class BERTVec:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)

    def transform(self, X):
        return self.model.encode(X, show_progress_bar=False)

class Fusion:
    def __init__(self):
        self.b = BERTVec()
        self.t = TfidfVectorizer(max_features=5000)

    def fit(self, X):
        self.t.fit(X)

    def transform(self, X):
        bert_embeds = self.b.transform(X)
        tfidf_feats = self.t.transform(X).toarray()
        return np.hstack([bert_embeds, tfidf_feats])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.dataset)

    # ✅ use "text" column
    if "text" not in df.columns:
        raise ValueError("Dataset must contain a 'text' column")
    X = df["text"].astype(str).tolist()

    # ✅ handle labels (string to int if needed)
    if "label" not in df.columns:
        raise ValueError("Dataset must contain a 'label' column")

    if df["label"].dtype == "object":
        label_map = {lbl: idx for idx, lbl in enumerate(sorted(df["label"].unique()))}
        y = df["label"].map(label_map).tolist()
        print(f"🔄 Label mapping: {label_map}")
    else:
        y = df["label"].astype(int).tolist()

    # split
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

    fusion = Fusion()
    fusion.fit(Xtr)

    Xtrf = fusion.transform(Xtr)
    Xtef = fusion.transform(Xte)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(Xtrf, ytr)

    acc = clf.score(Xtef, yte)
    print(f"✅ Test Accuracy: {acc:.4f}")

    joblib.dump((fusion, clf), args.out)

if __name__ == "__main__":
    main()
