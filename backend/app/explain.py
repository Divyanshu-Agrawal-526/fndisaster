# backend/app/explain.py
from typing import List, Dict, Any, Callable
import html, re, numpy as np

try:
    from lime.lime_text import LimeTextExplainer
    HAVE_LIME = True
except Exception as _e:
    HAVE_LIME = False
    _LIME_ERR = str(_e)

CLASS_NAMES = ["fake", "real"]

_EXPLAINER = None
if HAVE_LIME:
    _EXPLAINER = LimeTextExplainer(
        class_names=CLASS_NAMES,
        bow=True,
        split_expression=r"\W+",
        random_state=13
    )

def _wrap_predict_proba(fake_predict_one: Callable[[str], Dict[str, Any]]):
    def fn(texts: List[str]) -> np.ndarray:
        out = []
        for t in texts:
            try:
                res = fake_predict_one(t) or {}
                probs = res.get("probs", {}) if isinstance(res, dict) else {}
                p_fake = probs.get("fake")
                p_real = probs.get("real")
                if p_fake is None and p_real is not None:
                    p_fake = 1.0 - float(p_real)
                if p_fake is None:
                    p_fake = 0.5
                p_fake = float(max(0.0, min(1.0, p_fake)))
                out.append([p_fake, 1.0 - p_fake])
            except Exception:
                out.append([0.5, 0.5])
        return np.asarray(out, dtype=float)
    return fn

def _simple_highlight(text: str) -> Dict[str, Any]:
    """
    Fallback when LIME is unavailable: highlight top unique words by length.
    This keeps the UI working instead of failing.
    """
    tokens = [t for t in re.split(r"\W+", text or "") if t]
    # crude weights by token length
    pairs = sorted({t.lower(): len(t) for t in tokens}.items(), key=lambda x: -x[1])[:10]
    weight_map = dict(pairs)
    max_abs = max(weight_map.values(), default=1) or 1
    parts = re.split(r"(\W+)", text or "")
    hl = []
    for p in parts:
        key = re.sub(r"\W+", "", p.lower())
        w = weight_map.get(key)
        if not p.strip() or w is None:
            hl.append(html.escape(p))
        else:
            inten = min(1.0, w / max_abs)
            hl.append(f'<span class="lime-pos" style="--w:{inten:.3f}" title="w=+{float(w):.3f}">{html.escape(p)}</span>')
    return {
        "target_class": "fake",
        "num_features": len(pairs),
        "weights": [{"token": t, "weight": float(w), "sign": 1} for t, w in pairs],
        "highlight_html": "".join(hl),
        "warning": "LIME not installed; showing simple heuristic highlight."
    }

def explain_text(
    text: str,
    fake_predict_one: Callable[[str], Dict[str, Any]],
    num_features: int = 12,
    top_class: str = "fake"
) -> Dict[str, Any]:
    if not HAVE_LIME or _EXPLAINER is None:
        return _simple_highlight(text)

    predict_fn = _wrap_predict_proba(fake_predict_one)
    cidx = 0 if top_class == "fake" else 1
    exp = _EXPLAINER.explain_instance(text or "", predict_fn, num_features=num_features, labels=[cidx])

    tuples = exp.as_list(label=cidx)  # [(token, weight)]
    weight_map = {tok.lower(): w for tok, w in tuples}
    max_abs = max((abs(w) for w in weight_map.values()), default=1.0)

    parts = re.split(r"(\W+)", text or "")
    hl = []
    for p in parts:
        key = p.lower()
        w = weight_map.get(key)
        if w is None:
            key2 = re.sub(r"\W+", "", key)
            w = weight_map.get(key2) if key2 else None
        if w is None or not p.strip():
            hl.append(html.escape(p))
        else:
            cls = "lime-pos" if w >= 0 else "lime-neg"
            inten = min(1.0, abs(w) / max_abs)
            hl.append(f'<span class="{cls}" style="--w:{inten:.3f}" title="w={w:+.3f}">{html.escape(p)}</span>')

    return {
        "target_class": "fake" if cidx == 0 else "real",
        "num_features": num_features,
        "weights": [{"token": t, "weight": float(w), "sign": 1 if w>=0 else -1} for t, w in tuples],
        "highlight_html": "".join(hl),
    }
