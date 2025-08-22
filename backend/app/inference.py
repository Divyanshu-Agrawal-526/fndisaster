# backend/app/inference.py
import os
import joblib
import numpy as np
from typing import Optional, Dict, Any
import os, joblib, numpy as np
from typing import Any, Dict
from sentence_transformers import SentenceTransformer
import torch
from transformers import BertTokenizer, BertModel
from torchvision import models, transforms
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
# Pick device: CUDA > MPS (Apple) > CPU
DEVICE = "cuda" if torch.cuda.is_available() else (
    "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
)

# ---------- Text Encoder (BERT CLS) ----------
class TextEncoder:
    def __init__(self, model_name: str = "bert-base-uncased", max_length: int = 128):
        self.tok = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name).to(DEVICE)
        self.model.eval()
        self.max_length = max_length

    @torch.no_grad()
    def encode(self, text: str) -> np.ndarray:
        enc = self.tok([text], return_tensors="pt", truncation=True, padding=True, max_length=self.max_length)
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        out = self.model(**enc)
        # CLS token
        return out.last_hidden_state[:, 0, :].cpu().numpy()[0]


# ---------- Image Encoder (ResNet50 GAP) ----------
class ImageEncoder:
    def __init__(self):
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.model = torch.nn.Sequential(*list(resnet.children())[:-1]).to(DEVICE)  # -> [B, 2048, 1, 1]
        self.model.eval()
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _load(self, path: str) -> torch.Tensor:
        try:
            img = Image.open(path).convert("RGB")
            return self.tf(img)
        except Exception:
            # If image missing/bad, return zero image
            return torch.zeros(3, 224, 224)

    @torch.no_grad()
    def encode(self, image_path: Optional[str]) -> np.ndarray:
        if not image_path or not os.path.exists(image_path):
            return np.zeros(2048, dtype=np.float32)
        x = self._load(image_path).unsqueeze(0).to(DEVICE)
        f = self.model(x).squeeze().cpu().numpy()  # 2048
        return f


# ---------- Disaster Multitask (sklearn heads over fused features) ----------
# ---------- Disaster Multitask (robust loader + safe predict) ----------
class DisasterMultitaskModel:
    """
    Expected (new) format:
      {'text_model_name': 'bert-base-uncased',
       'meta': {'text_maxlen': 128},
       'heads': {
         'informative':  {'clf': ..., 'label_encoder': ...},
         'humanitarian': {'clf': ..., 'label_encoder': ...},
         'damage':       {'clf': ..., 'label_encoder': ...}
       }}
    This loader tolerates legacy/unknown formats and returns a warning instead of crashing.
    """
    def __init__(self, artifact_path: str):
        self.bundle = None
        self.text_enc = None
        self.img_enc = None
        self.ready = False
        self.artifact_path = artifact_path

        if not os.path.exists(artifact_path):
            print("[DisasterMultitaskModel] artifact not found:", artifact_path)
            return

        try:
            obj = joblib.load(artifact_path)
        except Exception as e:
            print("[DisasterMultitaskModel] load error:", e)
            return

        # Accept only dicts with 'heads'
        if isinstance(obj, dict) and isinstance(obj.get("heads"), dict):
            self.bundle = obj
            self.text_enc = TextEncoder(
                obj.get("text_model_name", "bert-base-uncased"),
                max_length=obj.get("meta", {}).get("text_maxlen", 128),
            )
            self.img_enc = ImageEncoder()
            needed = {"informative", "humanitarian", "damage"}
            have = set(obj["heads"].keys())
            if needed.issubset(have):
                self.ready = True
            else:
                print("[DisasterMultitaskModel] missing task heads:", have)
        else:
            # Legacy/unknown format: keep disabled but don’t crash
            print("[DisasterMultitaskModel] unsupported artifact format:", type(obj), "keys:", list(obj.keys()) if isinstance(obj, dict) else None)
            self.bundle = None
            self.ready = False

    def available(self) -> bool:
        return self.ready

    def predict(self, text: str, image_path: Optional[str]):
        if not self.available():
            return {"warning": f"disaster model not loaded or unsupported format at {self.artifact_path}",
                    "predictions": {}}

        # Encode
        t = self.text_enc.encode(text)
        i = self.img_enc.encode(image_path)
        x = np.concatenate([t, i])[None, :]

        out = {"predictions": {}}
        for task, pack in self.bundle["heads"].items():
            try:
                clf = pack["clf"]; le = pack["label_encoder"]
                probs = clf.predict_proba(x)[0]
                idx = int(np.argmax(probs))
                out["predictions"][task] = {
                    "label": le.inverse_transform([idx])[0],
                    "probs": {str(c): float(p) for c, p in zip(le.classes_, probs)},
                }
            except Exception as e:
                out["predictions"][task] = {"error": f"head failed: {e}"}
        return out

# --- Shims so joblib can unpickle the saved fake-news bundle ---


class BERTVec:
    """Shim for the class used during training. Provides .transform(X) via SentenceTransformer."""
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        # If training pickled an internal model already, keep it; otherwise lazy-load now.
        self.model_name = getattr(self, "model_name", model_name)
        if not hasattr(self, "model") or self.model is None:
            try:
                self.model = SentenceTransformer(self.model_name)
            except Exception:
                # As a fallback, try the default model if the stored one fails
                self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def transform(self, X):
        return self.model.encode(list(X), show_progress_bar=False)

class Fusion:
    """
    Shim for the Fusion class used during training.
    Expects attributes:
      - b : BERTVec
      - t : TfidfVectorizer (fitted)
    """
    def __init__(self):
        # On unpickle, joblib sets attributes directly; keep sensible defaults for fresh init.
        if not hasattr(self, "b") or self.b is None:
            self.b = BERTVec()
        if not hasattr(self, "t") or self.t is None:
            self.t = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

    def fit(self, X):
        # not used at inference, but keep for completeness
        self.t.fit(X)
        return self

    def transform(self, X):
        X = list(X)
        bert = self.b.transform(X)
        tfidf = self.t.transform(X).toarray()
        return np.hstack([bert, tfidf])


# ---------- Fake News (portable dict + backward compatibility) ----------
class FakeNewsModel:
    """
    Supports artifacts:
      A) {'tfidf': <TfidfVectorizer>, 'clf': <sklearn clf>,
          'st_model_name': 'all-MiniLM-L6-v2', 'label_map': {...}}
      B) {'fusion': <Fusion>, 'clf': <sklearn clf>, 'label_map': {...}}
      C) (<Fusion>, <sklearn clf>)
      D) <Fusion>  (legacy; unusable alone)
    """
    def __init__(self, path: str):
        # define attributes up front
        self.ok: bool = False
        self.tfidf = None
        self.clf = None
        self.st_model_name = "all-MiniLM-L6-v2"
        self._st = None
        self.label_map: Dict[str, int] = {"fake": 0, "real": 1}
        self.path = path

        if not os.path.exists(path):
            print(f"[FakeNewsModel] not found: {path}")
            return

        try:
            obj = joblib.load(path)
        except Exception as e:
            print("[FakeNewsModel] load error:", e)
            return

        # A) New portable dict
        if isinstance(obj, dict) and ("tfidf" in obj and "clf" in obj):
            print("[FakeNewsModel] loaded portable dict")
            self.tfidf = obj["tfidf"]
            self.clf = obj["clf"]
            self.st_model_name = obj.get("st_model_name", self.st_model_name)
            lm = obj.get("label_map")
            if isinstance(lm, dict) and lm:
                self.label_map = lm
            self.ok = (self.tfidf is not None) and (self.clf is not None)
            return

        # B) Old dict with Fusion
        if isinstance(obj, dict) and ("fusion" in obj and "clf" in obj):
            print("[FakeNewsModel] loaded legacy dict (fusion+clf)")
            fusion = obj["fusion"]
            self.clf = obj["clf"]
            lm = obj.get("label_map")
            if isinstance(lm, dict) and lm:
                self.label_map = lm
            self.tfidf = getattr(fusion, "t", None)
            self.st_model_name = getattr(getattr(fusion, "b", None), "model_name", self.st_model_name)
            self.ok = (self.tfidf is not None) and (self.clf is not None)
            return

        # C) Tuple
        if isinstance(obj, (list, tuple)) and len(obj) >= 2:
            print("[FakeNewsModel] loaded tuple (fusion, clf)")
            fusion, self.clf = obj[0], obj[1]
            self.tfidf = getattr(fusion, "t", None)
            self.st_model_name = getattr(getattr(fusion, "b", None), "model_name", self.st_model_name)
            self.ok = (self.tfidf is not None) and (self.clf is not None)
            return

        # D) Fusion only
        if hasattr(obj, "transform"):
            print("[FakeNewsModel] legacy Fusion only; unusable")
            return

        print("[FakeNewsModel] unknown artifact format:", type(obj))

    def _st_model(self):
        if self._st is None:
            try:
                self._st = SentenceTransformer(self.st_model_name)
            except Exception as e:
                print("[FakeNewsModel] SBERT load failed, fallback:", e)
                self._st = SentenceTransformer("all-MiniLM-L6-v2")
        return self._st

    def available(self) -> bool:
        return bool(self.ok)

    def predict(self, text: str) -> Dict[str, Any]:
        if not self.available():
            guess = "fake" if any(k in text.lower() for k in ["rumor","hoax","fake","unverified"]) else "real"
            return {"warning": "fake model not fully loaded; heuristic", "label": guess, "probs": {guess: 0.6}}

        st = self._st_model()
        emb = st.encode([text], show_progress_bar=False)  # (1, d)
        tf  = self.tfidf.transform([text]).toarray()      # (1, v)
        X   = np.hstack([emb, tf])

        inv = {v:k for k,v in self.label_map.items()}
        prob = self.clf.predict_proba(X)[0]
        idx  = int(np.argmax(prob))
        return {"label": inv.get(idx, str(idx)),
                "probs": {inv.get(i, str(i)): float(p) for i,p in enumerate(prob)}}




__all__ = ["TextEncoder", "ImageEncoder", "DisasterMultitaskModel", "FakeNewsModel", "DEVICE"]
