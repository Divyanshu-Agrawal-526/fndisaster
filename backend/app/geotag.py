# backend/app/geotag.py
import re, time, math, json
from pathlib import Path
from typing import List, Dict, Any, Tuple
import spacy
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
from sklearn.cluster import DBSCAN
import numpy as np

# --- spaCy ---
try:
    nlp = spacy.load("en_core_web_sm")
except Exception as e:
    raise RuntimeError("spaCy model 'en_core_web_sm' is not installed. Run: python -m spacy download en_core_web_sm") from e

# --- Geocoder + cache ---
CACHE_PATH = Path(__file__).resolve().parent / "geocache.json"
if CACHE_PATH.exists():
    try:
        GEO_CACHE = json.loads(CACHE_PATH.read_text())
    except Exception:
        GEO_CACHE = {}
else:
    GEO_CACHE = {}

_geolocator = Nominatim(user_agent="fndisaster-app")
_geocode = RateLimiter(_geolocator.geocode, min_delay_seconds=1.0)  # be nice to Nominatim

def _save_cache():
    try:
        CACHE_PATH.write_text(json.dumps(GEO_CACHE))
    except Exception:
        pass

def _haversine_km(lat1, lon1, lat2, lon2):
    R=6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2-lat1)
    dlambda = math.radians(lon2-lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2*R*math.asin(math.sqrt(a))

def _to_rad(coords: np.ndarray) -> np.ndarray:
    return np.radians(coords)

def _dbscan(coords: List[Tuple[float,float]], eps_km=75.0, min_samples=2):
    if not coords:
        return {"labels": [], "clusters": []}
    X = np.array(coords, dtype=float)
    kms_per_radian = 6371.0088
    eps = eps_km / kms_per_radian
    clustering = DBSCAN(eps=eps, min_samples=int(min_samples), metric="haversine").fit(_to_rad(X))
    labels = clustering.labels_.tolist()
    # build clusters
    clusters = []
    for lbl in sorted(set(labels)):
        if lbl == -1:  # noise
            continue
        pts = X[np.array(labels)==lbl]
        if len(pts)==0: continue
        centroid = {"lat": float(pts[:,0].mean()), "lon": float(pts[:,1].mean())}
        clusters.append({"label": int(lbl), "count": int(len(pts)), "centroid": centroid, "members": []})
    return {"labels": labels, "clusters": clusters}

# --- NER + pattern fallback ---
CITY_COUNTRY_RE = re.compile(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)\s*,\s*([A-Z][a-zA-Z]+)\b")

def extract_place_strings(text: str) -> List[str]:
    out = set()
    doc = nlp(text)
    for ent in doc.ents:
        if ent.label_ in ("GPE", "LOC", "FAC"):
            out.add(ent.text.strip())
    # fallback: City, Country patterns
    for m in CITY_COUNTRY_RE.finditer(text):
        out.add(m.group(0))
    # light cleanup
    cleaned = set()
    for s in out:
        s2 = re.sub(r"[#@\(\)\[\]\{\}]", "", s).strip()
        if len(s2) >= 2:
            cleaned.add(s2)
    # de-duplicate case-insensitively
    dedup = []
    seen = set()
    for s in cleaned:
        k = s.lower()
        if k not in seen:
            dedup.append(s)
            seen.add(k)
    return dedup

def geocode_one(name: str, country_bias: str = None):
    key = (name, country_bias or "")
    if key in GEO_CACHE:
        return GEO_CACHE[key]
    try:
        loc = _geocode(name, country_codes=country_bias) if country_bias else _geocode(name)
        if loc:
            res = {"name": name, "lat": float(loc.latitude), "lon": float(loc.longitude)}
            GEO_CACHE[key] = res
            _save_cache()
            return res
    except Exception:
        pass
    GEO_CACHE[key] = None
    _save_cache()
    return None

def geotag_and_cluster(text: str, eps_km: float = 75.0, min_samples: int = 2, country_bias: str = None) -> Dict[str, Any]:
    text = text or ""
    places = extract_place_strings(text)
    markers = []
    for p in places:
        g = geocode_one(p, country_bias=country_bias)
        if g:
            markers.append(g)

    coords = [(m["lat"], m["lon"]) for m in markers]
    db = _dbscan(coords, eps_km=eps_km, min_samples=min_samples)
    return {
        "places": places,
        "markers": markers,
        "dbscan": db
    }
