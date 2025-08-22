from pathlib import Path
from typing import Optional, List
from fastapi import FastAPI, UploadFile, File, Form, Body, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import json
from urllib.parse import urlparse
import numpy as np
import re
from .inference import DisasterMultitaskModel, FakeNewsModel
from .geotag import geotag_and_cluster
from .db import Base, engine, get_db
from .models_db import Analysis, AlertRule, SourceRep
from sqlalchemy.orm import Session
from sqlalchemy import text
from fastapi import Depends, Body
from .db import Base, engine, get_db
from .models_db import Analysis
from fastapi import Body
from .explain import explain_text
from .notify import send_email, send_webhook

BASE = Path(__file__).resolve().parent
STATIC = BASE / "static"
MODELS = BASE / "models"
UPLOADS = BASE / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)

# Create DB tables
Base.metadata.create_all(bind=engine)

app = FastAPI(title="Fake News + Disaster Multitask API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# Serve UI under /ui
app.mount("/ui", StaticFiles(directory=str(STATIC), html=True), name="ui")

@app.get("/")
def root():
    return RedirectResponse(url="/ui")

# load models
fn_path = "backend/app/models/fn_bert_tfidf.joblib"
dm_path = str(MODELS / "crisismmd_multitask_mm.joblib")
fake_model = FakeNewsModel(fn_path)
disaster_model = DisasterMultitaskModel(dm_path)

# Optional helplines
HELPLINES = {}
helplines_file = BASE / "helplines.json"
if helplines_file.exists():
    HELPLINES = json.loads(helplines_file.read_text())

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "models": {"fake_news": fake_model.available(), "disaster": disaster_model.available()},
    }

@app.get("/api/helplines")
def helplines(country: str = "US", state: Optional[str] = None):
    c = HELPLINES.get("countries", {}).get(country.upper())
    if not c:
        return {"country": country, "helplines": []}
    out = list(c.get("default", []))
    if state:
        out += c.get("states", {}).get(state.upper(), [])
    return {"country": country, "state": state, "helplines": out}

# ---------- Credibility helpers ----------
# conservative defaults
DEFAULT_REP = 50  # out of 100
DOMAIN_REP = {
    # examples — tune as you like
    "bbc.com": 85,
    "reuters.com": 90,
    "apnews.com": 88,
    "cnn.com": 75,
    "nytimes.com": 82,
    "x.com": 40,
    "twitter.com": 40,
    "facebook.com": 35,
    "tiktok.com": 30,
}

_domain_re = re.compile(r"^www\d*\.", re.I)
def domain_from_url(u: str | None) -> str | None:
    if not u:
        return None
    try:
        netloc = urlparse(u).netloc.lower()
        netloc = _domain_re.sub("", netloc)
        return netloc or None
    except Exception:
        return None


def credibility_score(
    p_fake: float | None,
    info_conf: float | None,
    domain_rep: float | None,
) -> int:
    """
    Returns a 0–100 credibility score.
    - p_fake: P(content is fake) in [0,1] (higher = worse)
    - info_conf: best disaster/ informative confidence in [0,1]
    - domain_rep: reputation of domain in [0,100]
    """
    # Safe component values (don't default to 1.0!)
    s_fake = (1.0 - float(p_fake)) if (p_fake is not None) else 0.40   # unknown → slightly pessimistic
    s_info = float(info_conf) if (info_conf is not None) else 0.50      # unknown → neutral
    s_dom  = (float(domain_rep) / 100.0) if (domain_rep is not None) else (DEFAULT_REP / 100.0)

    # Weights (sum to 1). Fake-prob drives most of the score.
    w_fake, w_info, w_dom = 0.55, 0.25, 0.20

    raw = (w_fake * s_fake) + (w_info * s_info) + (w_dom * s_dom)

    # Hard caps when model thinks it's likely fake
    if p_fake is not None:
        if p_fake >= 0.80:
            raw = min(raw, 0.20)  # cap at 20/100
        elif p_fake >= 0.60:
            raw = min(raw, 0.35)  # cap at 35/100

    score = max(0, min(100, round(raw * 100)))
    return score
# ---------- LIME Explainer ----------
def _predict_proba_fake(texts: List[str]):
    out = []
    for t in texts:
        fn_pred = fake_model.predict(t)
        if isinstance(fn_pred, dict) and "probs" in fn_pred and "fake" in fn_pred["probs"]:
            p_fake = float(fn_pred["probs"]["fake"])
        else:
            p_fake = 0.5
        out.append([1.0 - p_fake, p_fake])  # [p_real, p_fake]
    return np.array(out)

try:
    explainer = FakeNewsExplainer(_predict_proba_fake)
except Exception:
    explainer = None

# ---------- Alerts ----------
def text_contains_all(text: str, csv_keywords: Optional[str]) -> bool:
    if not csv_keywords: return True
    parts = [p.strip().lower() for p in csv_keywords.split(",") if p.strip()]
    tl = text.lower()
    return all(p in tl for p in parts)

def label_match_any(label: Optional[str], csv_labels: Optional[str]) -> bool:
    if not csv_labels: return True
    labs = [l.strip().lower() for l in csv_labels.split(",") if l.strip()]
    return (label or "").lower() in labs

def maybe_send_alerts(db: Session, a: Analysis):
    rules = db.query(AlertRule).filter(AlertRule.active == True).all()
    for r in rules:
        if not text_contains_all(a.text, r.must_contain): continue
        if r.min_fake_prob is not None and (a.fake_prob or 0.0) < r.min_fake_prob: continue
        best_conf = max(x for x in [a.info_score or 0, a.hum_score or 0, a.dam_score or 0])
        if r.min_disaster_conf is not None and best_conf < r.min_disaster_conf: continue
        if not any([
            label_match_any(a.info_label, r.disaster_contains),
            label_match_any(a.hum_label,  r.disaster_contains),
            label_match_any(a.dam_label,  r.disaster_contains)
        ]): continue

        payload = {
            "rule": r.name, "text": a.text, "fake_prob": a.fake_prob,
            "info_label": a.info_label, "info_score": a.info_score,
            "hum_label": a.hum_label,   "hum_score": a.hum_score,
            "dam_label": a.dam_label,   "dam_score": a.dam_score,
            "cred_score": a.cred_score, "url": a.url, "ts": str(a.ts),
        }
        if r.channel == "email":
            import os
            try:
                send_email(
                    os.environ["SMTP_HOST"], int(os.environ.get("SMTP_PORT", "465")),
                    os.environ["SMTP_USER"], os.environ["SMTP_PASS"],
                    os.environ.get("SMTP_FROM", os.environ["SMTP_USER"]),
                    r.target, f"[ALERT] {r.name}", json.dumps(payload, indent=2)
                )
            except Exception as e:
                print("Email failed:", e)
        else:
            try:
                send_webhook(r.target, payload)
            except Exception as e:
                print("Webhook failed:", e)

# ---------- API: analyze ----------
@app.post("/api/analyze")
async def analyze(
    text: str = Form(...),
    url: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
    db: Session = Depends(get_db),
):
    saved = None
    if image is not None:
        fname = image.filename.replace(" ", "_")
        saved = str(UPLOADS / f"up_{fname}")
        with open(saved, "wb") as f:
            f.write(await image.read())

    fn_pred = fake_model.predict(text)
    dis_pred = disaster_model.predict(text, saved)

    # Parse fake prob
    # --- extract model signals ---
    p_fake = None
    fake_label=None
    if isinstance(fn_pred, dict) and isinstance(fn_pred.get("probs"), dict):
        if "fake" in fn_pred["probs"]:
             p_fake = float(fn_pred["probs"]["fake"])
        elif "real" in fn_pred["probs"]:
             p_fake = 1.0 - float(fn_pred["probs"]["real"])

    best_info = None
    try:
        # take the best of informative/humanitarian/damage as a general "signal quality"
        p_inf = dis_pred["predictions"]["informative"]["probs"]
        p_hum = dis_pred["predictions"]["humanitarian"]["probs"]
        p_dam = dis_pred["predictions"]["damage"]["probs"]
        best_info = max(
            max(p_inf.values()) if p_inf else 0.0,
            max(p_hum.values()) if p_hum else 0.0,
            max(p_dam.values()) if p_dam else 0.0,
        )
    except Exception:
      pass

    dom = domain_from_url(url)
    rep = DOMAIN_REP.get(dom) if dom else None

    cred = credibility_score(p_fake, best_info, rep)

    # Parse disaster tops
    def top(probs_dict):
        if not probs_dict: return (None, None)
        best = max(probs_dict.items(), key=lambda kv: kv[1])
        return best[0], float(best[1])
    info_label = info_score = hum_label = hum_score = dam_label = dam_score = None
    try:
        info_probs = dis_pred["predictions"]["informative"]["probs"]
        hum_probs  = dis_pred["predictions"]["humanitarian"]["probs"]
        dam_probs  = dis_pred["predictions"]["damage"]["probs"]
        info_label, info_score = top(info_probs)
        hum_label,  hum_score  = top(hum_probs)
        dam_label,  dam_score  = top(dam_probs)
    except Exception:
        pass

    dom = domain_from_url(url)
    rep = None
    if dom:
        rec = db.get(SourceRep, dom)
        rep = rec.reputation if rec else None
    cred = credibility_score(p_fake, info_score, rep)

    payload = {
        "input": {"text": text, "url": url, "image_saved": saved},
        "predictions": {"fake_news": fn_pred, "disaster": dis_pred},
        "credibility": {"domain": dom, "domain_reputation": rep, "score": cred}
    }

    a = Analysis(
        text=text, image_path=saved, url=url,
        fake_prob=p_fake, fake_label=fake_label,
        info_label=info_label, info_score=info_score,
        hum_label=hum_label,   hum_score=hum_score,
        dam_label=dam_label,   dam_score=dam_score,
        source_domain=dom, cred_score=cred, raw=payload
    )
    db.add(a); db.commit(); db.refresh(a)
    maybe_send_alerts(db, a)

    return JSONResponse(payload)

# ---------- API: geotag ----------
@app.post("/api/geotag")
@app.post("/api/geotag")
def geotag(payload: dict = Body(...)):
    text = payload.get("text", "") or ""
    eps_km = float(payload.get("eps_km", 50))
    min_samples = int(payload.get("min_samples", 2))
    country_bias = payload.get("country_bias")  # e.g., "in" or "us"
    try:
        data = geotag_and_cluster(text, eps_km=eps_km, min_samples=min_samples, country_bias=country_bias) or {}
    except Exception as e:
        return {
            "input": {"text": text, "eps_km": eps_km, "min_samples": min_samples, "country_bias": country_bias},
            "result": {"markers": [], "dbscan": {"clusters": []}, "places": []},
            "error": str(e),
        }
    # normalize
    data.setdefault("markers", [])
    data.setdefault("dbscan", {"clusters": []})
    data["dbscan"].setdefault("clusters", [])
    data.setdefault("places", [])
    return {
        "input": {"text": text, "eps_km": eps_km, "min_samples": min_samples, "country_bias": country_bias},
        "result": data
    }
    text = payload.get("text", "") or ""
@app.post("/api/analyze")
async def analyze(
    text: str = Form(...),
    url: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
    db: Session = Depends(get_db),
):
    saved = None
    if image is not None:
        fname = image.filename.replace(" ", "_")
        saved = str(UPLOADS / f"up_{fname}")
        with open(saved, "wb") as f:
            f.write(await image.read())

    fn_pred = fake_model.predict(text)
    dis_pred = disaster_model.predict(text, saved)

    # --- credibility (same as your current) ---
    p_fake = None
    if isinstance(fn_pred, dict) and isinstance(fn_pred.get("probs"), dict):
        if "fake" in fn_pred["probs"]:
            p_fake = float(fn_pred["probs"]["fake"])

    info_score = 0.0
    try:
        info_probs = dis_pred["predictions"]["informative"]["probs"]
        info_score = float(max(info_probs.values()))
    except Exception:
        pass

    dom = _domain_from_url(url)
    rep = DOMAIN_REP.get(dom, DEFAULT_REP) if dom else None
    cred = credibility_score(p_fake, info_score, rep)

    # --- disaster tops for storage ---
    def top_label(probs_dict):
        if not probs_dict:
            return None, None
        k = max(probs_dict, key=probs_dict.get)
        return k, float(probs_dict[k])

    info_label = hum_label = dam_label = None
    info_top = hum_top = dam_top = (None, None)
    try:
        info_top = top_label(dis_pred["predictions"]["informative"]["probs"])
        hum_top  = top_label(dis_pred["predictions"]["humanitarian"]["probs"])
        dam_top  = top_label(dis_pred["predictions"]["damage"]["probs"])
        info_label, info_s = info_top
        hum_label, hum_s = hum_top
        dam_label, dam_s = dam_top
    except Exception:
        info_s = hum_s = dam_s = None

    payload = {
        "input": {"text": text, "url": url, "image_saved": saved},
        "predictions": {"fake_news": fn_pred, "disaster": dis_pred},
        "credibility": {"domain": dom, "domain_reputation": rep, "score": cred},
    }

    # --- persist row ---
    row = Analysis(
        text=text, url=url, image_path=saved,
        fake_prob=p_fake, fake_label=fn_pred.get("label") if isinstance(fn_pred, dict) else None,
        info_label=info_label, info_score=info_s,
        hum_label=hum_label,  hum_score=hum_s,
        dam_label=dam_label,  dam_score=dam_s,
        source_domain=dom, cred_score=cred,
        raw=payload
    )
    db.add(row); db.commit(); db.refresh(row)

    return JSONResponse(payload)
    eps_km = float(payload.get("eps_km", 50))
    min_samples = int(payload.get("min_samples", 2))
    data = geotag_and_cluster(text, eps_km=eps_km, min_samples=min_samples)
    return {"input": {"text": text, "eps_km": eps_km, "min_samples": min_samples}, "result": data}

# ---------- API: explain (LIME) ----------
@app.post("/api/explain")
def api_explain(payload: dict = Body(...)):
    text_s = (payload.get("text") or "").strip()

    # normalize FakeNewsModel output: {"probs":{"fake":..,"real":..}}
    def _predict_one(s: str):
        res = fake_model.predict(s)
        if isinstance(res, dict) and "probs" in res:
            return res
        return {"probs": {}}

    try:
        out = explain_text(text_s, _predict_one, num_features=int(payload.get("num_features", 12)))
        return out
    except Exception as e:
        return {"error": str(e)}

    if explainer is None:
        return JSONResponse({"detail": "explainer not available"}, status_code=503)
    text = payload.get("text") or ""
    k = int(payload.get("top_k", 10))
    weights = explainer.explain(text, num_features=k)
    return {"text": text, "top_k": k, "weights": weights}

# ---------- API: alerts CRUD ----------
from pydantic import BaseModel

class AlertIn(BaseModel):
    name: str
    must_contain: Optional[str] = None
    min_fake_prob: Optional[float] = None
    disaster_contains: Optional[str] = None
    min_disaster_conf: Optional[float] = None
    region: Optional[str] = None
    channel: str = "webhook"
    target: str
    active: bool = True

@app.get("/api/alerts")
def list_alerts(db: Session = Depends(get_db)):
    return db.query(AlertRule).all()

@app.post("/api/alerts")
def create_alert(rule: AlertIn, db: Session = Depends(get_db)):
    r = AlertRule(**rule.dict())
    db.add(r); db.commit(); db.refresh(r)
    return r

@app.patch("/api/alerts/{rid}")
def update_alert(rid: int, rule: AlertIn, db: Session = Depends(get_db)):
    r = db.query(AlertRule).get(rid)
    if not r: return JSONResponse({"detail": "not found"}, status_code=404)
    for k, v in rule.dict().items(): setattr(r, k, v)
    db.commit(); db.refresh(r)
    return r

@app.delete("/api/alerts/{rid}")
def delete_alert(rid: int, db: Session = Depends(get_db)):
    r = db.query(AlertRule).get(rid)
    if not r: return JSONResponse({"detail": "not found"}, status_code=404)
    db.delete(r); db.commit(); return {"ok": True}

# ---------- API: stats ----------
from sqlalchemy import text as sa_text

@app.get("/api/stats/summary")
def stats_summary(db: Session = Depends(get_db)):
    total = db.query(Analysis).count()
    real = db.query(Analysis).filter((Analysis.fake_prob != None) & (Analysis.fake_prob < 0.5)).count()
    fake = db.query(Analysis).filter((Analysis.fake_prob != None) & (Analysis.fake_prob >= 0.5)).count()

    def top_counts(col):
        rows = db.query(col).all()
        from collections import Counter
        cnt = Counter([r[0] for r in rows if r[0]])
        return cnt.most_common(5)

    return {
        "total": total,
        "real": real, "fake": fake,
        "top_humanitarian": top_counts(Analysis.hum_label),
        "top_damage": top_counts(Analysis.dam_label),
    }

@app.get("/api/stats/timeseries")
def stats_timeseries(db: Session = Depends(get_db)):
    sql = """
    SELECT strftime('%Y-%m-%d', ts) AS d,
           COUNT(*) AS n,
           SUM(CASE WHEN fake_prob>=0.5 THEN 1 ELSE 0 END) AS fake_n
    FROM analyses
    GROUP BY 1 ORDER BY 1
    """
    rows = db.execute(text(sql)).fetchall()  # <-- use text(...)
    return [{"date": r[0], "count": r[1], "fake": r[2]} for r in rows]


    from sqlalchemy import text as sa_text
    sql = """
    SELECT strftime('%Y-%m-%d', ts) AS d,
           COUNT(*) AS n,
           SUM(CASE WHEN fake_prob>=0.5 THEN 1 ELSE 0 END) AS fake_n
    FROM analyses GROUP BY 1 ORDER BY 1
    """
    rows = list(db.execute(sa_text(sql)))
    return [{"date": r[0], "count": r[1], "fake": r[2]} for r in rows]
