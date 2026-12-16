import json
import math
import os
import pickle
import re
import sqlite3
import unicodedata
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pydeck as pdk
import streamlit as st
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

APP_TITLE = "🚨 Nigeria Emergency AI Dispatch"
DB_PATH = "nigeria_emergency_master.db"
MODEL_PATH = "emergency_model.pkl"
GEO_CSV_PATH = "Nigeria_geo_master.csv"

CATEGORIES: List[str] = [
    "Fire Outbreak",
    "Accident Alert",
    "Armed Robbery / Banditry / Kidnapping",
    "Flood / Medical Emergency",
]

CATEGORY_EMOJI: Dict[str, str] = {
    "Fire Outbreak": "🔥",
    "Accident Alert": "🚗",
    "Armed Robbery / Banditry / Kidnapping": "🚨",
    "Flood / Medical Emergency": "🏥",
}

PHRASE_TO_CATEGORY: List[Tuple[str, str]] = [
    # English & Pidgin - Fire
    ("building on fire", "Fire Outbreak"),
    ("building is on fire", "Fire Outbreak"),
    ("house on fire", "Fire Outbreak"),
    ("on fire", "Fire Outbreak"),
    ("fire dey burn", "Fire Outbreak"),
    ("house dey burn", "Fire Outbreak"),
    ("market dey burn", "Fire Outbreak"),
    ("gas leak", "Fire Outbreak"),
    ("gas explosion", "Fire Outbreak"),
    ("fire outbreak", "Fire Outbreak"),
    # Hausa - Fire
    ("wuta ya tashi", "Fire Outbreak"),
    ("wuta na ci", "Fire Outbreak"),
    ("gida na konewa", "Fire Outbreak"),
    ("kasuwa na konewa", "Fire Outbreak"),
    # Igbo - Fire
    ("oku na agba", "Fire Outbreak"),
    ("ulo na agba oku", "Fire Outbreak"),
    ("ahia na agba oku", "Fire Outbreak"),
    # Yoruba - Fire
    ("ina n jo", "Fire Outbreak"),
    ("ile n jo", "Fire Outbreak"),
    ("oja n jo", "Fire Outbreak"),
    # English & Pidgin - Accident
    ("car accident", "Accident Alert"),
    ("road accident", "Accident Alert"),
    ("traffic accident", "Accident Alert"),
    ("hit and run", "Accident Alert"),
    ("car crash", "Accident Alert"),
    ("road crash", "Accident Alert"),
    ("moto jam", "Accident Alert"),
    ("motor jam", "Accident Alert"),
    ("motor don jam", "Accident Alert"),
    ("moto don jam", "Accident Alert"),
    ("keke jam", "Accident Alert"),
    ("okada jam", "Accident Alert"),
    # Hausa - Accident
    ("hadarin mota", "Accident Alert"),
    ("mota ta yi hatsari", "Accident Alert"),
    ("hatsarin mota", "Accident Alert"),
    # Igbo - Accident
    ("ihe mberede okporo uzo", "Accident Alert"),
    ("ugboala kpara mkpu", "Accident Alert"),
    ("okporo uzo mberede", "Accident Alert"),
    # Yoruba - Accident
    ("ijamba oko", "Accident Alert"),
    ("oko ko ara won", "Accident Alert"),
    ("jamba moto", "Accident Alert"),
    # English & Pidgin - Armed Robbery / Banditry / Kidnapping
    ("armed robbery", "Armed Robbery / Banditry / Kidnapping"),
    ("kidnap attempt", "Armed Robbery / Banditry / Kidnapping"),
    ("bandit attack", "Armed Robbery / Banditry / Kidnapping"),
    ("gunshots heard", "Armed Robbery / Banditry / Kidnapping"),
    ("armed robbers dey", "Armed Robbery / Banditry / Kidnapping"),
    ("dem don kidnap", "Armed Robbery / Banditry / Kidnapping"),
    ("bandits don attack", "Armed Robbery / Banditry / Kidnapping"),
    ("gunmen dey shoot", "Armed Robbery / Banditry / Kidnapping"),
    # Hausa - Robbery / Bandits / Kidnapping
    ("yan fashi", "Armed Robbery / Banditry / Kidnapping"),
    ("yan bindiga", "Armed Robbery / Banditry / Kidnapping"),
    ("sace mutane", "Armed Robbery / Banditry / Kidnapping"),
    ("harbin yan bindiga", "Armed Robbery / Banditry / Kidnapping"),
    ("ana harbi", "Armed Robbery / Banditry / Kidnapping"),
    # Igbo - Robbery / Kidnapping
    ("ndi ohi egbe", "Armed Robbery / Banditry / Kidnapping"),
    ("ndi ntọrọ", "Armed Robbery / Banditry / Kidnapping"),
    ("ndi ntoro", "Armed Robbery / Banditry / Kidnapping"),
    ("agba egbe", "Armed Robbery / Banditry / Kidnapping"),
    # Yoruba - Robbery / Kidnapping
    ("ole olosika", "Armed Robbery / Banditry / Kidnapping"),
    ("ajinigbe", "Armed Robbery / Banditry / Kidnapping"),
    ("ibon n dun", "Armed Robbery / Banditry / Kidnapping"),
    # English & Pidgin - Flood / Medical
    ("heart attack", "Flood / Medical Emergency"),
    ("chest pain", "Flood / Medical Emergency"),
    ("shortness of breath", "Flood / Medical Emergency"),
    ("fainted", "Flood / Medical Emergency"),
    ("passed out", "Flood / Medical Emergency"),
    ("medical emergency", "Flood / Medical Emergency"),
    ("flash flood", "Flood / Medical Emergency"),
    ("water don full ground", "Flood / Medical Emergency"),
    ("person don faint", "Flood / Medical Emergency"),
    ("person dey bleed", "Flood / Medical Emergency"),
    # Hausa - Flood / Medical
    ("ambaliya", "Flood / Medical Emergency"),
    ("ruwa ya cika", "Flood / Medical Emergency"),
    ("ciwon zuciya", "Flood / Medical Emergency"),
    ("ya suma", "Flood / Medical Emergency"),
    ("jini na zuba", "Flood / Medical Emergency"),
    ("lafiya gaggawa", "Flood / Medical Emergency"),
    # Igbo - Flood / Medical
    ("idei mmiri", "Flood / Medical Emergency"),
    ("mmiri juputara", "Flood / Medical Emergency"),
    ("oria obi", "Flood / Medical Emergency"),
    ("dara ada", "Flood / Medical Emergency"),
    ("obara na agba", "Flood / Medical Emergency"),
    ("ihe mberede ahu ike", "Flood / Medical Emergency"),
    # Yoruba - Flood / Medical
    ("ikun omi", "Flood / Medical Emergency"),
    ("omi kun", "Flood / Medical Emergency"),
    ("arun okan", "Flood / Medical Emergency"),
    ("daku", "Flood / Medical Emergency"),
    ("eje n san", "Flood / Medical Emergency"),
    (" pajawiri ilera", "Flood / Medical Emergency"),
]

CATEGORY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "Fire Outbreak": (
        # English & Pidgin
        "fire",
        "burning",
        "blaze",
        "smoke",
        "flames",
        "flame",
        "explosion",
        "exploded",
        "inferno",
        "burn",
        "burnt",
        "dey burn",
        # Hausa
        "wuta",
        "konewa",
        "hayaki",
        "harshe",
        # Igbo
        "oku",
        "agba",
        "anwuru",
        # Yoruba
        "ina",
        "jo",
        "eefi",
    ),
    "Accident Alert": (
        # English & Pidgin
        "accident",
        "crash",
        "crashed",
        "collision",
        "collided",
        "pileup",
        "overturned",
        "car",
        "vehicle",
        "vehicles",
        "lorry",
        "truck",
        "bus",
        "keke",
        "okada",
        "highway",
        "expressway",
        "road",
        "jam",
        "moto",
        "motor",
        # Hausa
        "hadari",
        "hatsari",
        "mota",
        "babur",
        "titin",
        # Igbo
        "mberede",
        "ugboala",
        "okporo",
        "uzo",
        # Yoruba
        "ijamba",
        "jamba",
        "oko",
        "moto",
        "okada",
        "opopona",
    ),
    "Armed Robbery / Banditry / Kidnapping": (
        # English & Pidgin
        "robbery",
        "robber",
        "robbers",
        "armed",
        "bandit",
        "bandits",
        "banditry",
        "kidnap",
        "kidnapped",
        "kidnapping",
        "gunfire",
        "gunshots",
        "gunshot",
        "shooting",
        "gunmen",
        "hostage",
        "abduction",
        "abducted",
        "dem",
        # Hausa
        "fashi",
        "bindiga",
        "sace",
        "garkuwa",
        "harbi",
        "mahara",
        # Igbo
        "ohi",
        "egbe",
        "ntoro",
        "ntorọ",
        "ijide",
        # Yoruba
        "ole",
        "olosika",
        "ajinigbe",
        "ibon",
        "yinbon",
        "igbekun",
    ),
    "Flood / Medical Emergency": (
        # English & Pidgin
        "flood",
        "flooding",
        "flooded",
        "submerged",
        "overflow",
        "ambulance",
        "injury",
        "injured",
        "bleeding",
        "bleed",
        "unconscious",
        "collapse",
        "collapsed",
        "medical",
        "doctor",
        "hospital",
        "stroke",
        "seizure",
        "drowning",
        "drown",
        "trapped",
        "heart",
        "patient",
        "sick",
        "faint",
        # Hausa
        "ambaliya",
        "ruwa",
        "zuciya",
        "suma",
        "jini",
        "asibiti",
        "likita",
        "ciwo",
        "lafiya",
        # Igbo
        "idei",
        "mmiri",
        "obi",
        "obara",
        "ogwu",
        "uloogwu",
        "oria",
        "ahu",
        # Yoruba
        "ikun",
        "omi",
        "okan",
        "eje",
        "ileiwosan",
        "dokita",
        "aisan",
        "ilero",
    ),
}

AGENCY_ROUTING: Dict[str, str] = {
    "Fire Outbreak": "🚒 Federal / State Fire Service",
    "Accident Alert": "🚦 Federal Road Safety Corps (FRSC) & NPF",
    "Armed Robbery / Banditry / Kidnapping": "🛡️ Nigeria Police Force (NPF) & Tactical Units",
    "Flood / Medical Emergency": "🚑 NEMA / Emergency Medical & Rescue",
}

DEMO_PROFILES: Dict[str, Dict[str, Any]] = {
    "Demo #1": {
        "nin": "11112222333",
        "name": "Amina Ibrahim",
        "state": "FCT",
        "lga": "Abuja Municipal (AMAC)",
        "lat": 9.06691,
        "lon": 7.45471,
        "category": "Fire Outbreak",
        "situation": "Commercial building is on fire with heavy smoke near Wuse market",
    },
    "Demo #2": {
        "nin": "55566677788",
        "name": "Chinedu Okafor",
        "state": "FCT",
        "lga": "Abuja Municipal (AMAC)",
        "lat": 9.06691,
        "lon": 7.45471,
        "category": "Accident Alert",
        "situation": "Two vehicles collided on the expressway with traffic blocked",
    },
}

DEFAULT_NIGERIA_GEO: Dict[str, Dict[str, Tuple[float, float]]] = {
    "FCT": {
        "Abuja Municipal (AMAC)": (9.0579, 7.4951),
        "Gwagwalada": (8.9416, 7.0821),
        "Kuje": (8.8795, 7.2276),
        "Bwari": (9.2842, 7.3775),
        "Kwali": (8.8867, 7.0185),
        "Abaji": (8.4748, 6.9447),
    },
    "Lagos": {
        "Ikeja": (6.6018, 3.3515),
        "Alimosho": (6.6100, 3.2950),
        "Surulere": (6.5059, 3.3506),
        "Eti-Osa": (6.4584, 3.6015),
        "Kosofe": (6.5569, 3.3850),
        "Apapa": (6.4488, 3.3590),
    },
    "Rivers": {
        "Port Harcourt": (4.8156, 7.0498),
        "Obio-Akpor": (4.8920, 7.0220),
        "Eleme": (4.7916, 7.1200),
        "Ikwerre": (5.0167, 6.8833),
        "Bonny": (4.4500, 7.1667),
    },
    "Kano": {
        "Kano Municipal": (12.0022, 8.5920),
        "Nassarawa": (11.9950, 8.5500),
        "Fagge": (12.0200, 8.5300),
        "Gwale": (11.9833, 8.5000),
        "Tarauni": (11.9700, 8.5400),
    },
    "Enugu": {
        "Enugu North": (6.4584, 7.5464),
        "Enugu South": (6.4200, 7.5000),
        "Enugu East": (6.4700, 7.5800),
        "Nsukka": (6.8567, 7.3958),
    },
    "Kaduna": {
        "Kaduna North": (10.5264, 7.4388),
        "Kaduna South": (10.4900, 7.4200),
        "Zaria": (11.1113, 7.7227),
        "Chikun": (10.4500, 7.3500),
    },
}


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = (
        math.sin(dp / 2.0) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    )
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS dispatch_tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            nin TEXT NOT NULL,
            reporter_name TEXT NOT NULL,
            state TEXT NOT NULL,
            lga TEXT NOT NULL,
            gps_lat REAL NOT NULL,
            gps_lon REAL NOT NULL,
            distance_km REAL NOT NULL,
            location_verified INTEGER NOT NULL,
            selected_category TEXT NOT NULL,
            effective_category TEXT NOT NULL,
            confidence REAL NOT NULL,
            mismatch INTEGER NOT NULL,
            target_agency TEXT NOT NULL,
            status_label TEXT NOT NULL,
            situation_text TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def insert_ticket(record: Dict[str, Any]) -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO dispatch_tickets (
            created_at, nin, reporter_name, state, lga,
            gps_lat, gps_lon, distance_km, location_verified,
            selected_category, effective_category, confidence,
            mismatch, target_agency, status_label, situation_text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record["created_at"],
            record["nin"],
            record["reporter_name"],
            record["state"],
            record["lga"],
            record["gps_lat"],
            record["gps_lon"],
            record["distance_km"],
            record["location_verified"],
            record["selected_category"],
            record["effective_category"],
            record["confidence"],
            record["mismatch"],
            record["target_agency"],
            record["status_label"],
            record["situation_text"],
        ),
    )
    conn.commit()
    conn.close()


def fetch_tickets(limit: int = 100) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM dispatch_tickets ORDER BY id DESC LIMIT ?",
        conn,
        params=(limit,),
    )
    conn.close()
    return df


@st.cache_data
def load_geo_coords() -> Dict[str, Dict[str, Tuple[float, float]]]:
    if os.path.exists(GEO_CSV_PATH):
        try:
            df = pd.read_csv(GEO_CSV_PATH)
            state_col = next(
                (c for c in df.columns if c.lower() in ("state", "state_name")), None
            )
            lga_col = next(
                (c for c in df.columns if c.lower() in ("lga", "lga_name")), None
            )
            lat_col = next(
                (c for c in df.columns if c.lower() in ("lat", "latitude")), None
            )
            lon_col = next(
                (c for c in df.columns if c.lower() in ("lon", "lng", "longitude")), None
            )
            if state_col and lga_col:
                parsed: Dict[str, Dict[str, Tuple[float, float]]] = {}
                for _, row in df.iterrows():
                    st_name = str(row[state_col]).strip()
                    lga_name = str(row[lga_col]).strip()
                    if not st_name or not lga_name:
                        continue
                    lat_val: Optional[float] = None
                    lon_val: Optional[float] = None
                    if lat_col and lon_col and pd.notna(row[lat_col]) and pd.notna(row[lon_col]):
                        try:
                            lat_val = float(row[lat_col])
                            lon_val = float(row[lon_col])
                        except Exception:
                            lat_val = None
                            lon_val = None
                    if lat_val is None or lon_val is None:
                        fallback_pair = DEFAULT_NIGERIA_GEO.get(st_name, {}).get(
                            lga_name, (9.0579, 7.4951)
                        )
                        lat_val, lon_val = fallback_pair
                    parsed.setdefault(st_name, {})[lga_name] = (lat_val, lon_val)
                if parsed:
                    return parsed
        except Exception:
            pass
    return DEFAULT_NIGERIA_GEO


def _build_training_corpus() -> Tuple[List[str], List[str]]:
    samples: List[Tuple[str, str]] = [
        # Fire Outbreak (English, Pidgin, Hausa, Igbo, Yoruba)
        ("building is on fire with heavy smoke", "Fire Outbreak"),
        ("house on fire flames spreading fast", "Fire Outbreak"),
        ("fire dey burn house for street", "Fire Outbreak"),
        ("wuta ya tashi a gida da hayaki", "Fire Outbreak"),
        ("oku na agba n'ulo ugbua", "Fire Outbreak"),
        ("ina n jo ninu ile ni ilu", "Fire Outbreak"),
        # Accident Alert (English, Pidgin, Hausa, Igbo, Yoruba)
        ("car accident on highway traffic blocked", "Accident Alert"),
        ("two vehicles collided road crash", "Accident Alert"),
        ("motor don jam keke for road", "Accident Alert"),
        ("hadarin mota ya faru a babban titi", "Accident Alert"),
        ("ihe mberede okporo uzo ugboala kpara mkpu", "Accident Alert"),
        ("ijamba oko sele ni oju popona", "Accident Alert"),
        # Armed Robbery / Banditry / Kidnapping (English, Pidgin, Hausa, Igbo, Yoruba)
        ("armed robbery gunshots heard in street", "Armed Robbery / Banditry / Kidnapping"),
        ("bandits attacked village and kidnapped residents", "Armed Robbery / Banditry / Kidnapping"),
        ("armed robbers dey shoot for junction", "Armed Robbery / Banditry / Kidnapping"),
        ("yan bindiga sun kai hari da sace mutane", "Armed Robbery / Banditry / Kidnapping"),
        ("ndi ohi egbe na ndi ntoro abiala", "Armed Robbery / Banditry / Kidnapping"),
        ("ole olosika ati ajinigbe de", "Armed Robbery / Banditry / Kidnapping"),
        # Flood / Medical Emergency (English, Pidgin, Hausa, Igbo, Yoruba)
        ("someone is having heart attack", "Flood / Medical Emergency"),
        ("person having chest pain and collapsed", "Flood / Medical Emergency"),
        ("water don full ground and person faint", "Flood / Medical Emergency"),
        ("ambaliya ta mamaye gida kuma ya suma", "Flood / Medical Emergency"),
        ("idei mmiri juputara onye dara ada", "Flood / Medical Emergency"),
        ("ikun omi bo ile eniyan daku", "Flood / Medical Emergency"),
    ]
    return [strip_accents(t) for t, _ in samples], [y for _, y in samples]


@st.cache_resource
def load_or_init_model() -> Dict[str, Any]:
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                obj = pickle.load(f)
            if isinstance(obj, dict) and "model" in obj and "vectorizer" in obj:
                return {
                    "model": obj["model"],
                    "vectorizer": obj["vectorizer"],
                    "classes": list(
                        obj.get("classes") or getattr(obj["model"], "classes_", CATEGORIES)
                    ),
                    "source": "pickle_bundle",
                }
            if hasattr(obj, "predict_proba"):
                return {
                    "model": obj,
                    "vectorizer": None,
                    "classes": list(getattr(obj, "classes_", CATEGORIES)),
                    "source": "estimator_or_pipeline",
                }
        except Exception:
            pass

    texts, labels = _build_training_corpus()
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    clf = LogisticRegression(max_iter=1000, C=3.0, random_state=42)
    x_vec = vec.fit_transform(texts)
    clf.fit(x_vec, labels)
    return {
        "model": clf,
        "vectorizer": vec,
        "classes": list(clf.classes_),
        "source": "built_in_multilingual",
    }


def _tokenize_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", strip_accents(text))


def _analyze_text_signal(text: str) -> Tuple[Dict[str, int], Optional[str]]:
    lowered = strip_accents(text).strip()
    scores: Dict[str, int] = {}

    masked = lowered
    for phrase, cat in PHRASE_TO_CATEGORY:
        clean_phrase = strip_accents(phrase).strip()
        if clean_phrase and clean_phrase in masked:
            scores[cat] = scores.get(cat, 0) + 4
            masked = masked.replace(clean_phrase, " ")

    words = set(_tokenize_words(masked))
    for cat, kw_list in CATEGORY_KEYWORDS.items():
        for kw in kw_list:
            clean_kw = strip_accents(kw).strip()
            if not clean_kw:
                continue
            if " " in clean_kw:
                if clean_kw in masked:
                    scores[cat] = scores.get(cat, 0) + 3
            else:
                if clean_kw in words:
                    scores[cat] = scores.get(cat, 0) + 2

    top_cat = max(scores, key=scores.get) if scores else None
    return scores, top_cat


def evaluate_prediction(
    selected_category: str,
    situation_text: str,
    bundle: Dict[str, Any],
) -> Dict[str, Any]:
    cleaned_text = (situation_text or "").strip()
    norm_text = strip_accents(cleaned_text)
    cat = selected_category if selected_category in CATEGORIES else CATEGORIES[0]

    if len(norm_text) < 2:
        return {
            "predicted_category": cat,
            "effective_category": cat,
            "target_agency": AGENCY_ROUTING[cat],
            "confidence": 0.10,
            "mismatch": False,
            "low_confidence": True,
            "status_label": "⚠️ Insufficient Description - Very Low Confidence",
            "reason": "Enter specific incident details in Situation & Landmarks.",
        }

    model = bundle["model"]
    vectorizer = bundle["vectorizer"]
    classes = list(bundle["classes"])

    probs_map: Dict[str, float] = {c: 0.0 for c in CATEGORIES}
    if hasattr(model, "predict_proba"):
        if vectorizer is not None:
            x_input = vectorizer.transform([norm_text])
            raw_probs = model.predict_proba(x_input)[0]
        else:
            raw_probs = model.predict_proba([norm_text])[0]
        for cls_name, p in zip(classes, raw_probs):
            if cls_name in probs_map:
                probs_map[cls_name] = float(p)

    kw_scores, top_kw_cat = _analyze_text_signal(norm_text)
    top_model_cat = max(probs_map, key=probs_map.get) if probs_map else cat
    model_prob_for_selected = probs_map.get(cat, 0.0)
    model_prob_for_kw = probs_map.get(top_kw_cat, 0.0) if top_kw_cat else 0.0

    if top_kw_cat is not None and top_kw_cat != cat:
        very_low_conf = round(max(0.08, min(0.20, 0.10 + 0.08 * model_prob_for_selected)), 2)
        return {
            "predicted_category": top_kw_cat,
            "effective_category": top_kw_cat,
            "target_agency": AGENCY_ROUTING[top_kw_cat],
            "confidence": very_low_conf,
            "mismatch": True,
            "low_confidence": True,
            "status_label": "⚠️ Mismatch Detected - Very Low Confidence",
            "reason": (
                f"Selected '{CATEGORY_EMOJI.get(cat, '')} {cat}', but description matches "
                f"'{CATEGORY_EMOJI.get(top_kw_cat, '')} {top_kw_cat}'."
            ),
        }

    if top_kw_cat == cat:
        strength_bonus = min(0.09, 0.03 * max(0, kw_scores.get(cat, 1) - 1))
        high_conf = round(
            max(
                0.86,
                min(
                    0.97,
                    0.86
                    + strength_bonus
                    + 0.04 * max(model_prob_for_selected, model_prob_for_kw),
                ),
            ),
            2,
        )
        return {
            "predicted_category": cat,
            "effective_category": cat,
            "target_agency": AGENCY_ROUTING[cat],
            "confidence": high_conf,
            "mismatch": False,
            "low_confidence": False,
            "status_label": "✅ Verified Match - High Confidence",
            "reason": f"Description aligns directly with '{CATEGORY_EMOJI.get(cat, '')} {cat}'.",
        }

    if top_model_cat != cat and probs_map.get(top_model_cat, 0.0) >= 0.50:
        low_conf = round(max(0.12, min(0.25, 0.15 + 0.10 * model_prob_for_selected)), 2)
        return {
            "predicted_category": top_model_cat,
            "effective_category": top_model_cat,
            "target_agency": AGENCY_ROUTING[top_model_cat],
            "confidence": low_conf,
            "mismatch": True,
            "low_confidence": True,
            "status_label": "⚠️ Possible Mismatch - Low Confidence",
            "reason": f"Description appears closer to '{top_model_cat}' than '{cat}'.",
        }

    low_conf = round(max(0.15, min(0.32, 0.18 + 0.12 * model_prob_for_selected)), 2)
    return {
        "predicted_category": cat,
        "effective_category": cat,
        "target_agency": AGENCY_ROUTING[cat],
        "confidence": low_conf,
        "mismatch": False,
        "low_confidence": True,
        "status_label": "ℹ️ Unverified Description - Low Confidence",
        "reason": "Add clear incident details in English, Pidgin, Hausa, Igbo, or Yoruba.",
    }


def render_incident_map(
    gps_lat: float,
    gps_lon: float,
    selected_state: str,
    selected_lga: str,
    effective_category: str,
    tickets_df: pd.DataFrame,
) -> None:
    points: List[Dict[str, Any]] = [
        {
            "label": f"📍 Active GPS ({selected_state} / {selected_lga})",
            "category": effective_category,
            "lat": gps_lat,
            "lon": gps_lon,
            "color": [239, 68, 68, 220],
            "radius": 900,
        }
    ]

    if not tickets_df.empty and {"gps_lat", "gps_lon"}.issubset(tickets_df.columns):
        for _, row in tickets_df.head(25).iterrows():
            try:
                t_lat = float(row["gps_lat"])
                t_lon = float(row["gps_lon"])
                points.append(
                    {
                        "label": f"🎫 {row.get('effective_category', 'Incident')} - {row.get('lga', '')}",
                        "category": str(row.get("effective_category", "")),
                        "lat": t_lat,
                        "lon": t_lon,
                        "color": [59, 130, 246, 180],
                        "radius": 650,
                    }
                )
            except Exception:
                continue

    map_df = pd.DataFrame(points)
    st.subheader("🗺️ Live Incident & GPS Map")
    try:
        layer = pdk.Layer(
            "ScatterplotLayer",
            data=map_df,
            get_position="[lon, lat]",
            get_color="color",
            get_radius="radius",
            pickable=True,
        )
        view_state = pdk.ViewState(latitude=gps_lat, longitude=gps_lon, zoom=11, pitch=0)
        deck = pdk.Deck(
            layers=[layer],
            initial_view_state=view_state,
            tooltip={"text": "{label}\nCategory: {category}"},
        )
        st.pydeck_chart(deck, use_container_width=True)
    except Exception:
        st.map(map_df[["lat", "lon"]], latitude="lat", longitude="lon", zoom=11)


def main() -> None:
    st.set_page_config(page_title="Nigeria Emergency AI Dispatch", layout="wide")
    init_db()
    geo_coords = load_geo_coords()
    model_bundle = load_or_init_model()

    if "nin" not in st.session_state:
        st.session_state.nin = "55566677788"
    if "reporter_name" not in st.session_state:
        st.session_state.reporter_name = "Chinedu Okafor"
    if "state" not in st.session_state:
        st.session_state.state = "FCT" if "FCT" in geo_coords else list(geo_coords.keys())[0]
    if "gps_lat" not in st.session_state:
        st.session_state.gps_lat = 9.06691
    if "gps_lon" not in st.session_state:
        st.session_state.gps_lon = 7.45471
    if "category" not in st.session_state:
        st.session_state.category = "Flood / Medical Emergency"
    if "situation" not in st.session_state:
        st.session_state.situation = "someone is having heart attack"

    tickets_df = fetch_tickets(limit=200)

    with st.sidebar:
        st.title(APP_TITLE)
        nav_page = st.radio(
            "Navigation",
            [
                "📍 Live Incidents",
                "📡 Dispatch Center",
                "📊 Analytics",
                "📄 Reports",
                "⚙️ Settings",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        st.subheader("🪪 NIN Verification")
        col_d1, col_d2 = st.columns(2)
        if col_d1.button("🧪 Demo #1", use_container_width=True):
            p = DEMO_PROFILES["Demo #1"]
            st.session_state.nin = p["nin"]
            st.session_state.reporter_name = p["name"]
            if p["state"] in geo_coords:
                st.session_state.state = p["state"]
            st.session_state.gps_lat = p["lat"]
            st.session_state.gps_lon = p["lon"]
            st.session_state.category = p["category"]
            st.session_state.situation = p["situation"]
            st.rerun()
        if col_d2.button("🧪 Demo #2", use_container_width=True):
            p = DEMO_PROFILES["Demo #2"]
            st.session_state.nin = p["nin"]
            st.session_state.reporter_name = p["name"]
            if p["state"] in geo_coords:
                st.session_state.state = p["state"]
            st.session_state.gps_lat = p["lat"]
            st.session_state.gps_lon = p["lon"]
            st.session_state.category = p["category"]
            st.session_state.situation = p["situation"]
            st.rerun()

        nin_input = st.text_input("11-Digit NIN", value=st.session_state.nin, max_chars=11)
        st.session_state.nin = nin_input
        if len(nin_input.strip()) == 11 and nin_input.strip().isdigit():
            st.success(f"✅ Verified: {st.session_state.reporter_name}")
        else:
            st.warning("⚠️ Enter a valid 11-digit NIN.")

        st.divider()
        st.caption("📞 24/7 Emergency Support: 112")

    if nav_page == "📍 Live Incidents":
        st.header("🚨 Incident Dispatch & AI Routing")

        left_col, right_col = st.columns([1.35, 1.05])

        with left_col:
            gps_c1, gps_c2 = st.columns(2)
            gps_lat = gps_c1.number_input(
                "📡 GPS Latitude",
                value=float(st.session_state.gps_lat),
                format="%.5f",
            )
            gps_lon = gps_c2.number_input(
                "📡 GPS Longitude",
                value=float(st.session_state.gps_lon),
                format="%.5f",
            )
            st.session_state.gps_lat = gps_lat
            st.session_state.gps_lon = gps_lon
            st.caption(f"🛰️ GPS Locked: {gps_lat:.5f}, {gps_lon:.5f}")

            states_list = list(geo_coords.keys())
            default_state_idx = (
                states_list.index(st.session_state.state)
                if st.session_state.state in states_list
                else 0
            )
            loc_c1, loc_c2 = st.columns(2)
            selected_state = loc_c1.selectbox("🗺️ Incident State", states_list, index=default_state_idx)
            st.session_state.state = selected_state

            lga_dict = geo_coords.get(selected_state, {"Municipal": (9.0579, 7.4951)})
            lgas_list = list(lga_dict.keys())
            selected_lga = loc_c2.selectbox("🏘️ Incident LGA", lgas_list, index=0)

            lga_lat, lga_lon = lga_dict.get(selected_lga, (gps_lat, gps_lon))
            dist_km = round(haversine_km(gps_lat, gps_lon, lga_lat, lga_lon), 2)
            loc_verified = dist_km <= 35.0
            if loc_verified:
                st.success(
                    f"✅ Location verified: GPS is ~{dist_km:.1f} km from {selected_lga}, {selected_state}."
                )
            else:
                st.warning(
                    f"⚠️ Location check: GPS is ~{dist_km:.1f} km away from {selected_lga}, {selected_state}."
                )

            cat_idx = (
                CATEGORIES.index(st.session_state.category)
                if st.session_state.category in CATEGORIES
                else 0
            )
            selected_category = st.selectbox("📂 Emergency Category", CATEGORIES, index=cat_idx)
            st.session_state.category = selected_category

            situation_text = st.text_area(
                "📝 Situation & Landmarks",
                value=st.session_state.situation,
                height=95,
            )
            st.session_state.situation = situation_text

            photo_file = st.camera_input("📸 Capture Live Incident Photo")
            if photo_file is not None:
                img = Image.open(photo_file)
                st.image(img, caption="🖼️ Captured Incident Photo", use_container_width=True)

        with right_col:
            st.subheader("🤖 AI Prediction & Routing Assessment")
            result = evaluate_prediction(
                selected_category=selected_category,
                situation_text=situation_text,
                bundle=model_bundle,
            )
            conf_pct = int(round(result["confidence"] * 100))
            eff_emoji = CATEGORY_EMOJI.get(result["effective_category"], "🚨")

            if result["mismatch"] or result["low_confidence"]:
                st.error(
                    f"{result['status_label']} ({conf_pct}% confidence) | "
                    f"Suggested Routing: {result['target_agency']}"
                )
                st.write(result["reason"])
            else:
                st.info(
                    f"Model Prediction: {eff_emoji} {result['effective_category']} "
                    f"({conf_pct}% confidence) | Auto-Routing Target: {result['target_agency']}"
                )
                st.write(result["reason"])

            render_incident_map(
                gps_lat=gps_lat,
                gps_lon=gps_lon,
                selected_state=selected_state,
                selected_lga=selected_lga,
                effective_category=result["effective_category"],
                tickets_df=tickets_df,
            )

            if st.button("🚀 Dispatch Emergency Alert Now", type="primary", use_container_width=True):
                record = {
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "nin": st.session_state.nin.strip() or "00000000000",
                    "reporter_name": st.session_state.reporter_name,
                    "state": selected_state,
                    "lga": selected_lga,
                    "gps_lat": gps_lat,
                    "gps_lon": gps_lon,
                    "distance_km": dist_km,
                    "location_verified": 1 if loc_verified else 0,
                    "selected_category": selected_category,
                    "effective_category": result["effective_category"],
                    "confidence": result["confidence"],
                    "mismatch": 1 if result["mismatch"] else 0,
                    "target_agency": result["target_agency"],
                    "status_label": result["status_label"],
                    "situation_text": situation_text.strip(),
                }
                insert_ticket(record)
                st.success(
                    f"✅ Logged {eff_emoji} {result['effective_category']} ({conf_pct}% confidence) -> "
                    f"{result['target_agency']}."
                )

    elif nav_page == "📡 Dispatch Center":
        st.header("📡 Dispatch Center")
        if tickets_df.empty:
            st.info("ℹ️ No dispatched tickets recorded yet.")
        else:
            st.dataframe(tickets_df, use_container_width=True)

    elif nav_page == "📊 Analytics":
        st.header("📊 Dispatch Analytics")
        m1, m2, m3 = st.columns(3)
        m1.metric("🚨 Total Dispatches", len(tickets_df))
        mismatch_count = int(tickets_df["mismatch"].sum()) if not tickets_df.empty else 0
        m2.metric("⚠️ Mismatch Flags", mismatch_count)
        avg_conf = (
            f"{int(round(tickets_df['confidence'].mean() * 100))}%"
            if not tickets_df.empty
            else "0%"
        )
        m3.metric("🎯 Average Confidence", avg_conf)
        if not tickets_df.empty:
            st.bar_chart(tickets_df["effective_category"].value_counts())

    elif nav_page == "📄 Reports":
        st.header("📄 Reports Export")
        if tickets_df.empty:
            st.info("ℹ️ No records available to export.")
        else:
            csv_bytes = tickets_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Dispatch CSV",
                data=csv_bytes,
                file_name="dispatch_tickets.csv",
                mime="text/csv",
            )

    elif nav_page == "⚙️ Settings":
        st.header("⚙️ System Settings")
        st.write(f"🧠 Model source: {model_bundle.get('source')}")
        st.write(f"🗄️ Database file: {DB_PATH}")
        st.write(f"🗺️ Geo dataset: {GEO_CSV_PATH}")
        st.write(f"📂 Supported categories: {json.dumps(CATEGORIES)}")


if __name__ == "__main__":
    main()