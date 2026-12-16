import math
import pickle
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st
from streamlit_geolocation import streamlit_geolocation

st.set_page_config(
    page_title="Nigeria Emergency AI Dispatch",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_emergency_model():
    for candidate in ["emergency_model.pkl", "model.pkl", "mlp_emergency_model.pkl"]:
        model_path = Path(candidate)
        if model_path.exists():
            try:
                with open(model_path, "rb") as f:
                    return pickle.load(f)
            except Exception:
                return None
    return None


EMERGENCY_MODEL = load_emergency_model()


def _extract_estimator_and_vectorizer(bundle):
    if bundle is None:
        return None, None
    if isinstance(bundle, dict):
        clf = (
            bundle.get("model")
            or bundle.get("classifier")
            or bundle.get("estimator")
            or bundle.get("pipeline")
        )
        vec = bundle.get("vectorizer") or bundle.get("tfidf") or bundle.get("encoder")
        return clf, vec
    if isinstance(bundle, (tuple, list)) and len(bundle) >= 2:
        first, second = bundle[0], bundle[1]
        if hasattr(first, "transform") and hasattr(second, "predict"):
            return second, first
        if hasattr(first, "predict") and hasattr(second, "transform"):
            return first, second
    return bundle, None


def _map_label_to_agency(label_str: str, fallback_text: str) -> str | None:
    low = (label_str or "").lower()
    if any(k in low for k in ["fire", "blaze", "smoke", "gas", "explosion"]):
        return "Federal / State Fire Service & NEMA"
    if any(k in low for k in ["accident", "crash", "collision", "frsc", "road", "highway"]):
        return "Federal Road Safety Corps (FRSC) & NPF"
    if any(k in low for k in ["kidnap", "bandit", "robbery", "gun", "attack", "armed", "security", "npf", "dss", "police"]):
        return "Nigeria Police Force (NPF), DSS & Joint Task Force"
    if any(k in low for k in ["flood", "collapse", "medical", "ambulance", "injury", "nema", "sema", "rescue"]):
        return "NEMA / SEMA Emergency Medical & Rescue"

    text = (fallback_text or "").lower()
    if any(k in text for k in ["fire", "blaze", "burning", "smoke", "explosion", "gas"]):
        return "Federal / State Fire Service & NEMA"
    if any(k in text for k in ["accident", "crash", "collision", "highway", "road"]):
        return "Federal Road Safety Corps (FRSC) & NPF"
    if any(k in text for k in ["kidnap", "bandit", "robbery", "gun", "attack", "armed"]):
        return "Nigeria Police Force (NPF), DSS & Joint Task Force"
    if any(k in text for k in ["flood", "collapse", "medical", "ambulance", "injury"]):
        return "NEMA / SEMA Emergency Medical & Rescue"
    return None


def predict_incident_with_model(description: str, selected_category: str = "") -> dict:
    """Let the trained model predict what is happening from the incident report."""
    cleaned = (description or "").strip()
    if not cleaned:
        return {
            "ok": False,
            "prediction": "Awaiting Report",
            "confidence": None,
            "summary": "Enter situation details for the model to analyze.",
        }

    clf, vec = _extract_estimator_and_vectorizer(EMERGENCY_MODEL)
    if clf is None or not hasattr(clf, "predict"):
        return {
            "ok": False,
            "prediction": selected_category or "Unclassified",
            "confidence": None,
            "summary": "Model artifact not loaded; using fallback routing.",
        }

    try:
        features = vec.transform([cleaned]) if vec is not None and hasattr(vec, "transform") else [cleaned]
        raw_pred = clf.predict(features)[0]
        pred_label = str(raw_pred).strip()

        confidence = None
        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(features)[0]
            confidence = float(max(proba))

        conf_text = f" ({confidence:.0%} confidence)" if confidence is not None else ""
        return {
            "ok": True,
            "prediction": pred_label,
            "confidence": confidence,
            "summary": f"Model Prediction: {pred_label}{conf_text}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "prediction": selected_category or "Model Error",
            "confidence": None,
            "summary": f"Model inference error: {exc}",
        }


st.markdown(
    """
<style>
.stApp {
    background: linear-gradient(180deg, #070d19 0%, #0b1324 100%);
    color: #f8fafc;
}
.brand-wrap {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 6px;
}
.brand-logo-box {
    width: 46px;
    height: 46px;
    border-radius: 12px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.35);
    display: flex;
    align-items: center;
    justify-content: center;
}
.brand-title {
    font-size: 1.05rem;
    font-weight: 800;
    line-height: 1.15;
    margin: 0;
    color: #ffffff;
}
.brand-green {
    color: #22c55e;
}
.brand-tagline {
    font-size: 0.78rem;
    color: #94a3b8;
    margin: 0 0 12px 0;
}
.support-box {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 12px;
    padding: 12px;
    text-align: center;
    margin-top: 14px;
}
.support-sub {
    font-size: 0.75rem;
    color: #94a3b8;
}
.support-num {
    font-size: 1.45rem;
    font-weight: 900;
    color: #ef4444;
    margin: 2px 0;
}
.topbar-card {
    background: rgba(15, 23, 42, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 12px 18px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
    flex-wrap: wrap;
    gap: 10px;
}
.search-pill {
    background: rgba(30, 41, 59, 0.9);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 999px;
    padding: 6px 16px;
    font-size: 0.84rem;
    color: #94a3b8;
}
.topbar-right {
    display: flex;
    align-items: center;
    gap: 16px;
    font-size: 0.85rem;
}
.online-status {
    color: #4ade80;
    font-weight: 700;
}
.bell-badge {
    background: #ef4444;
    color: #ffffff;
    border-radius: 999px;
    padding: 1px 7px;
    font-size: 0.72rem;
    font-weight: 800;
}
.kpi-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin-bottom: 16px;
}
.kpi-card {
    background: rgba(15, 23, 42, 0.9);
    border-radius: 14px;
    padding: 14px 18px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border: 1px solid rgba(148, 163, 184, 0.18);
}
.kpi-red {
    border-left: 4px solid #ef4444;
}
.kpi-green {
    border-left: 4px solid #22c55e;
}
.kpi-blue {
    border-left: 4px solid #38bdf8;
}
.kpi-label {
    font-size: 0.8rem;
    color: #94a3b8;
    margin: 0;
}
.kpi-value {
    font-size: 1.5rem;
    font-weight: 800;
    color: #ffffff;
    margin: 2px 0 0 0;
}
.kpi-delta-up {
    font-size: 0.78rem;
    font-weight: 700;
    color: #4ade80;
}
.kpi-delta-down {
    font-size: 0.78rem;
    font-weight: 700;
    color: #38bdf8;
}
.panel-card {
    background: rgba(15, 23, 42, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 14px;
}
.panel-title {
    font-size: 1.02rem;
    font-weight: 800;
    color: #ffffff;
    margin: 0 0 10px 0;
}
.panel-sub {
    font-size: 0.82rem;
    color: #94a3b8;
}
.ambulance-visual-card {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.16) 0%, rgba(15, 23, 42, 0.95) 65%, rgba(59, 130, 246, 0.16) 100%);
    border: 1px solid rgba(239, 68, 68, 0.35);
    border-radius: 12px;
    padding: 18px 14px;
    text-align: center;
    margin-bottom: 10px;
}
.ambulance-emoji {
    font-size: 3.1rem;
    line-height: 1.1;
    display: block;
    margin-bottom: 6px;
}
.ambulance-tag {
    display: inline-block;
    background: rgba(239, 68, 68, 0.22);
    color: #fca5a5;
    border: 1px solid rgba(239, 68, 68, 0.45);
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
}
.ticket-card {
    background: #0f172a;
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-left: 4px solid #ef4444;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 12px;
}
.ticket-header {
    font-size: 1.02rem;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 6px;
}
.ticket-meta {
    font-size: 0.85rem;
    color: #cbd5e1;
    line-height: 1.55;
}
.badge-verified {
    background: rgba(34, 197, 94, 0.18);
    color: #4ade80;
    border: 1px solid rgba(34, 197, 94, 0.4);
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 700;
}
.badge-flagged {
    background: rgba(245, 158, 11, 0.18);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.4);
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 700;
}
.bottom-ai-banner {
    background: linear-gradient(90deg, #062b1d 0%, #0b1628 55%, #071b26 100%);
    border: 1px solid rgba(34, 197, 94, 0.28);
    border-radius: 14px;
    padding: 14px 20px;
    margin-top: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
}
.banner-left {
    display: flex;
    align-items: center;
    gap: 12px;
}
.banner-ai-icon {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: rgba(34, 197, 94, 0.16);
    border: 1px solid rgba(34, 197, 94, 0.4);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.45rem;
    flex-shrink: 0;
}
.banner-title {
    font-size: 1.15rem;
    font-weight: 800;
    color: #ffffff;
    margin: 0;
}
.banner-green {
    color: #22c55e;
}
.banner-checks {
    display: flex;
    gap: 18px;
    flex-wrap: wrap;
    font-size: 0.86rem;
    font-weight: 700;
    color: #e2e8f0;
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #dc2626 0%, #b91c1c 100%);
    color: #ffffff;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 0.65rem 1rem;
}
</style>
""",
    unsafe_allow_html=True,
)

NIGERIA_STATE_CENTERS = {
    "Abia": (5.4527, 7.5248),
    "Adamawa": (9.3265, 12.3984),
    "Akwa Ibom": (5.0377, 7.9128),
    "Anambra": (6.2209, 6.9370),
    "Bauchi": (10.3158, 9.8442),
    "Bayelsa": (4.7719, 6.0699),
    "Benue": (7.3369, 8.7404),
    "Borno": (11.8311, 13.1510),
    "Cross River": (5.8702, 8.5988),
    "Delta": (5.7040, 5.9339),
    "Ebonyi": (6.2649, 8.0137),
    "Edo": (6.6342, 5.9304),
    "Ekiti": (7.6678, 5.3104),
    "Enugu": (6.5244, 7.5186),
    "FCT": (9.0765, 7.3986),
    "Gombe": (10.2897, 11.1673),
    "Imo": (5.5720, 7.0588),
    "Jigawa": (12.2280, 9.5616),
    "Kaduna": (10.5105, 7.4165),
    "Kano": (12.0022, 8.5920),
    "Katsina": (12.9908, 7.6008),
    "Kebbi": (12.4539, 4.1975),
    "Kogi": (7.7337, 6.6906),
    "Kwara": (8.9669, 4.3874),
    "Lagos": (6.5244, 3.3792),
    "Nasarawa": (8.5705, 8.3088),
    "Niger": (9.9309, 5.5983),
    "Ogun": (6.9980, 3.4737),
    "Ondo": (7.2508, 5.2103),
    "Osun": (7.5629, 4.5200),
    "Oyo": (8.1574, 3.6147),
    "Plateau": (9.2182, 9.5179),
    "Rivers": (4.8396, 6.9112),
    "Sokoto": (13.0059, 5.2476),
    "Taraba": (7.9994, 10.7740),
    "Yobe": (12.2939, 11.4390),
    "Zamfara": (12.1222, 6.2236),
}

DEFAULT_LGAS = {
    "Abia": ["Aba North", "Aba South", "Umuahia North", "Umuahia South"],
    "Adamawa": ["Yola North", "Yola South", "Mubi North", "Numan"],
    "Akwa Ibom": ["Uyo", "Eket", "Ikot Ekpene", "Oron"],
    "Anambra": ["Awka North", "Awka South", "Onitsha North", "Nnewi North"],
    "Bauchi": ["Bauchi", "Azare", "Misau", "Jama'are"],
    "Bayelsa": ["Yenagoa", "Brass", "Ogbia", "Sagbama"],
    "Benue": ["Makurdi", "Gboko", "Otukpo", "Katsina-Ala"],
    "Borno": ["Maiduguri", "Jere", "Biu", "Dikwa"],
    "Cross River": ["Calabar Municipal", "Calabar South", "Ikom", "Ogoja"],
    "Delta": ["Warri South", "Uvwie", "Oshimili South (Asaba)", "Sapele"],
    "Ebonyi": ["Abakaliki", "Afikpo North", "Ezza North", "Ikwo"],
    "Edo": ["Oredo", "Egor", "Ikpoba-Okha", "Etsako West"],
    "Ekiti": ["Ado-Ekiti", "Ikere", "Ikole", "Oye"],
    "Enugu": ["Enugu North", "Enugu South", "Nsukka", "Agbani"],
    "FCT": ["Abuja Municipal (AMAC)", "Gwagwalada", "Kuje", "Bwari", "Kwali", "Abaji"],
    "Gombe": ["Gombe", "Kaltungo", "Dukku", "Billiri"],
    "Imo": ["Owerri Municipal", "Owerri North", "Orlu", "Okigwe"],
    "Jigawa": ["Dutse", "Hadejia", "Gumel", "Kazaure"],
    "Kaduna": ["Kaduna North", "Kaduna South", "Zaria", "Kafanchan (Jema'a)"],
    "Kano": ["Kano Municipal", "Nassarawa", "Fagge", "Tarauni", "Gwale", "Dala"],
    "Katsina": ["Katsina", "Daura", "Funtua", "Malumfashi"],
    "Kebbi": ["Birnin Kebbi", "Argungu", "Yauri", "Zuru"],
    "Kogi": ["Lokoja", "Okene", "Idah", "Anyigba (Dekina)"],
    "Kwara": ["Ilorin West", "Ilorin East", "Offa", "Omu-Aran"],
    "Lagos": ["Ikeja", "Lagos Island", "Surulere", "Alimosho", "Eti-Osa", "Badagry"],
    "Nasarawa": ["Lafia", "Keffi", "Karu", "Akwanga"],
    "Niger": ["Minna (Chanchaga)", "Bida", "Kontagora", "Suleja"],
    "Ogun": ["Abeokuta South", "Abeokuta North", "Ado-Odo/Ota", "Ijebu Ode"],
    "Ondo": ["Akure South", "Akure North", "Ondo West", "Owo"],
    "Osun": ["Osogbo", "Ile-Ife", "Ilesa East", "Iwo"],
    "Oyo": ["Ibadan North", "Ibadan South-West", "Ogbomoso North", "Oyo East"],
    "Plateau": ["Jos North", "Jos South", "Barkin Ladi", "Shendam"],
    "Rivers": ["Port Harcourt", "Obio-Akpor", "Eleme", "Bonny"],
    "Sokoto": ["Sokoto North", "Sokoto South", "Tambuwal", "Gwadabawa"],
    "Taraba": ["Jalingo", "Wukari", "Bali", "Takum"],
    "Yobe": ["Damaturu", "Potiskum", "Gashua (Bade)", "Nguru"],
    "Zamfara": ["Gusau", "Kaura Namoda", "Talata Mafara", "Anka"],
}

DEMO_NIN_RECORDS = {
    "11122233344": {
        "full_name": "Amina Usman",
        "status": "VERIFIED (DEMO)",
        "photo_url": "https://api.dicebear.com/9.x/initials/svg?seed=Amina%20Usman&backgroundColor=16a34a",
    },
    "55566677788": {
        "full_name": "Chinedu Okafor",
        "status": "VERIFIED (DEMO)",
        "photo_url": "https://api.dicebear.com/9.x/initials/svg?seed=Chinedu%20Okafor&backgroundColor=2563eb",
    },
}


@st.cache_data
def load_geo_master() -> pd.DataFrame | None:
    for candidate in ["geo_master.csv", "Nigeria_geo_master.csv"]:
        p = Path(candidate)
        if p.exists():
            try:
                return pd.read_csv(p)
            except Exception:
                return None
    return None


def get_states_list(geo_df: pd.DataFrame | None) -> list[str]:
    if geo_df is not None and not geo_df.empty:
        cols = {c.lower(): c for c in geo_df.columns}
        sc = cols.get("state")
        if sc:
            vals = sorted({str(s).strip() for s in geo_df[sc].dropna().unique() if str(s).strip()})
            if vals:
                return vals
    return sorted(NIGERIA_STATE_CENTERS.keys())


def get_lgas_for_state(state_name: str, geo_df: pd.DataFrame | None) -> list[str]:
    if geo_df is not None and not geo_df.empty and state_name:
        cols = {c.lower(): c for c in geo_df.columns}
        sc = cols.get("state")
        lc = cols.get("lga")
        if sc and lc:
            sub = geo_df[geo_df[sc].astype(str).str.strip().str.lower() == state_name.strip().lower()]
            vals = sorted({str(x).strip() for x in sub[lc].dropna().unique() if str(x).strip()})
            if vals:
                return vals
    return DEFAULT_LGAS.get(state_name, ["Central Zone"])


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def route_security_agency(incident_type: str, description: str, model_prediction: str | None = None) -> str:
    """Route based on the model's prediction first, with keyword fallback if needed."""
    candidates = [model_prediction or "", incident_type or "", description or ""]
    for src in candidates:
        mapped = _map_label_to_agency(src, f"{incident_type} {description}")
        if mapped:
            return mapped
    return "Nigeria Police Force (NPF) Command Dispatch"


def verify_nin(nin_val: str) -> dict:
    cleaned = (nin_val or "").strip()
    if not re.fullmatch(r"\d{11}", cleaned):
        return {
            "nin": cleaned,
            "is_valid": False,
            "verified": False,
            "full_name": None,
            "photo_url": None,
            "message": "NIN must be 11 digits.",
        }
    rec = DEMO_NIN_RECORDS.get(cleaned)
    if rec:
        return {
            "nin": cleaned,
            "is_valid": True,
            "verified": True,
            "full_name": rec["full_name"],
            "photo_url": rec["photo_url"],
            "message": f"Verified: {rec['full_name']}",
        }
    return {
        "nin": cleaned,
        "is_valid": True,
        "verified": False,
        "full_name": None,
        "photo_url": None,
        "message": "Unverified NIN (flagged for review).",
    }


def check_location_mismatch(
    gps_lat: float | None,
    gps_lon: float | None,
    state_name: str,
    lga_name: str | None,
    geo_df: pd.DataFrame | None,
    threshold_km: float = 85.0,
) -> dict:
    if gps_lat is None or gps_lon is None:
        return {
            "status": "NO_GPS",
            "is_mismatch": False,
            "message": "GPS not locked yet. Click the GPS button to verify location.",
        }
    coords = None
    if geo_df is not None and not geo_df.empty and state_name:
        cols = {c.lower(): c for c in geo_df.columns}
        sc = cols.get("state")
        lc = cols.get("lga")
        ltc = cols.get("lat") or cols.get("latitude")
        lnc = cols.get("lon") or cols.get("lng") or cols.get("longitude")
        if sc and ltc and lnc:
            sub = geo_df[geo_df[sc].astype(str).str.strip().str.lower() == state_name.strip().lower()]
            if lga_name and lc:
                lsub = sub[sub[lc].astype(str).str.strip().str.lower() == lga_name.strip().lower()]
                if not lsub.empty:
                    sub = lsub
            if not sub.empty:
                la = float(pd.to_numeric(sub[ltc], errors="coerce").dropna().mean())
                lo = float(pd.to_numeric(sub[lnc], errors="coerce").dropna().mean())
                if not (math.isnan(la) or math.isnan(lo)):
                    coords = (la, lo)
    if coords is None:
        coords = NIGERIA_STATE_CENTERS.get(state_name, (9.0765, 7.3986))

    dist = round(haversine_km(gps_lat, gps_lon, coords[0], coords[1]), 1)
    if dist > threshold_km:
        return {
            "status": "MISMATCH",
            "is_mismatch": True,
            "message": f"Location mismatch: GPS is ~{dist} km from {lga_name or state_name}, {state_name}.",
        }
    return {
        "status": "MATCHED",
        "is_mismatch": False,
        "message": f"Location verified: GPS is ~{dist} km from {lga_name or state_name}, {state_name}.",
    }


def get_target_coords(state_name: str, lga_name: str | None, geo_df: pd.DataFrame | None) -> tuple[float, float, str]:
    if geo_df is not None and not geo_df.empty and state_name:
        cols = {c.lower(): c for c in geo_df.columns}
        sc = cols.get("state")
        lc = cols.get("lga")
        ltc = cols.get("lat") or cols.get("latitude")
        lnc = cols.get("lon") or cols.get("lng") or cols.get("longitude")
        if sc and ltc and lnc:
            sub = geo_df[geo_df[sc].astype(str).str.strip().str.lower() == state_name.strip().lower()]
            if lga_name and lc:
                lsub = sub[sub[lc].astype(str).str.strip().str.lower() == lga_name.strip().lower()]
                if not lsub.empty:
                    la = float(pd.to_numeric(lsub[ltc], errors="coerce").dropna().mean())
                    lo = float(pd.to_numeric(lsub[lnc], errors="coerce").dropna().mean())
                    if not (math.isnan(la) or math.isnan(lo)):
                        return la, lo, f"{lga_name}, {state_name}"
            if not sub.empty:
                la = float(pd.to_numeric(sub[ltc], errors="coerce").dropna().mean())
                lo = float(pd.to_numeric(sub[lnc], errors="coerce").dropna().mean())
                if not (math.isnan(la) or math.isnan(lo)):
                    return la, lo, f"{lga_name}, {state_name}" if lga_name else state_name

    la, lo = NIGERIA_STATE_CENTERS.get(state_name, (9.0765, 7.3986))
    lbl = f"{lga_name}, {state_name}" if lga_name else state_name
    return la, lo, lbl


def render_nigeria_map(selected_state: str, selected_lga: str, t_lat: float, t_lon: float, target_label: str, gps_lat: float | None, gps_lon: float | None):
    map_points = [
        {"lat": t_lat, "lon": t_lon, "color": [239, 68, 68, 240], "radius": 22000, "name": f"Selected: {target_label}"},
        {"lat": 6.5244, "lon": 3.3792, "color": [34, 197, 94, 210], "radius": 15000, "name": "Lagos Node"},
        {"lat": 12.0022, "lon": 8.5920, "color": [239, 68, 68, 210], "radius": 15000, "name": "Kano Node"},
        {"lat": 4.8396, "lon": 6.9112, "color": [34, 197, 94, 210], "radius": 15000, "name": "Rivers Node"},
    ]
    if gps_lat is not None and gps_lon is not None:
        map_points.append(
            {"lat": gps_lat, "lon": gps_lon, "color": [59, 130, 246, 230], "radius": 14000, "name": "Device GPS Lock"}
        )

    st.pydeck_chart(
        pdk.Deck(
            layers=[
                pdk.Layer(
                    "ScatterplotLayer",
                    data=pd.DataFrame(map_points),
                    get_position="[lon, lat]",
                    get_color="color",
                    get_radius="radius",
                    pickable=True,
                )
            ],
            initial_view_state=pdk.ViewState(latitude=t_lat, longitude=t_lon, zoom=6.0, pitch=0),
            tooltip={"text": "{name}"},
        ),
        use_container_width=True,
    )


def render_responder_feed_cards():
    reports = st.session_state.dispatched_reports
    if not reports:
        st.info("No citizen SOS reports dispatched yet. Use 'Live Incidents (12)' to submit an emergency report.")
        return

    for idx, rep in enumerate(reports, start=1):
        badge_html = (
            '<span class="badge-verified">NIN VERIFIED</span>'
            if rep.get("nin_verified")
            else '<span class="badge-flagged">UNVERIFIED NIN - PRIORITY AUDIT</span>'
        )
        gps_text = (
            f"{rep['gps_lat']:.4f}, {rep['gps_lon']:.4f}"
            if rep.get("gps_lat") is not None and rep.get("gps_lon") is not None
            else "Not Locked"
        )
        ai_verdict = rep.get("ai_summary", "Model Prediction Pending")
        st.markdown(
            f"""
            <div class="ticket-card">
                <div class="ticket-header">INCIDENT #{idx}: {rep['type']} - {rep['lga']}, {rep['state']} &nbsp; {badge_html}</div>
                <div class="ticket-meta">
                    <strong>Timestamp:</strong> {rep['time']} &nbsp;|&nbsp; <strong>Status:</strong> {rep['status']}<br>
                    <strong>Reporter Name:</strong> {rep['reporter']} &nbsp;|&nbsp; <strong>NIN:</strong> {rep['nin']}<br>
                    <strong>Target Agency:</strong> {rep['agency']}<br>
                    <strong>Device GPS:</strong> {gps_text} &nbsp;|&nbsp; <strong>Location Audit:</strong> {rep['audit_msg']}<br>
                    <strong>AI Model Output:</strong> {ai_verdict}<br>
                    <strong>Situation Brief:</strong> {rep['description']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c_img, c_act = st.columns([1.2, 2.0])
        with c_img:
            if rep.get("photo"):
                st.image(rep["photo"], caption="Captured Incident Evidence", width=220)
            elif rep.get("reporter_photo"):
                st.image(rep["reporter_photo"], caption="Verified NIN Portrait", width=110)
        with c_act:
            if st.button(f"Acknowledge & Mobilize Unit (#{idx})", key=f"ack_{idx}"):
                st.session_state.dispatched_reports[idx - 1]["status"] = "RESPONSE UNIT EN ROUTE"
                st.success(f"Response unit mobilized for Incident #{idx} ({rep['lga']}, {rep['state']}).")


if "dispatched_reports" not in st.session_state:
    st.session_state.dispatched_reports = []
if "nin_input_val" not in st.session_state:
    st.session_state.nin_input_val = ""
if "live_dispatch_sent" not in st.session_state:
    st.session_state.live_dispatch_sent = False
if "mismatch_threshold_km" not in st.session_state:
    st.session_state.mismatch_threshold_km = 85.0
if "auto_route_enabled" not in st.session_state:
    st.session_state.auto_route_enabled = True

geo_df = load_geo_master()
states_list = get_states_list(geo_df)

# ---------------------------------------------------------
# Sidebar with Custom Nigerian Shield & Flag Crest SVG
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-wrap">
            <div class="brand-logo-box">
                <svg width="36" height="36" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d="M32 4L10 13V30C10 45.2 19.4 58.6 32 62C44.6 58.6 54 45.2 54 30V13L32 4Z" fill="#0B1320" stroke="#22C55E" stroke-width="3"/>
                    <rect x="17" y="18" width="10" height="26" rx="2" fill="#008751"/>
                    <rect x="27" y="18" width="10" height="26" fill="#FFFFFF"/>
                    <rect x="37" y="18" width="10" height="26" rx="2" fill="#008751"/>
                    <path d="M23 26L32 34L41 26" stroke="#0B1320" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
            </div>
            <div>
                <p class="brand-title">Nigeria<br><span class="brand-green">Emergency</span><br>AI Dispatch</p>
            </div>
        </div>
        <p class="brand-tagline">Fast Response. Safer Nigeria.</p>
        """,
        unsafe_allow_html=True,
    )

    nav_section = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Live Incidents (12)",
            "Dispatch Center",
            "Analytics",
            "Reports",
            "Settings",
        ],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**NIN Verification**")
    c_d1, c_d2 = st.columns(2)
    with c_d1:
        if st.button("Demo #1", use_container_width=True):
            st.session_state.nin_input_val = "11122233344"
    with c_d2:
        if st.button("Demo #2", use_container_width=True):
            st.session_state.nin_input_val = "55566677788"

    nin_val = st.text_input(
        "11-Digit NIN",
        key="nin_input_val",
        max_chars=11,
        placeholder="Enter 11-digit NIN...",
    )
    nin_info = verify_nin(nin_val)
    if nin_val.strip():
        if not nin_info["is_valid"]:
            st.error(nin_info["message"])
        elif nin_info["verified"]:
            st.success(nin_info["message"])
            if nin_info["photo_url"]:
                st.image(nin_info["photo_url"], width=68)
        else:
            st.warning(nin_info["message"])

    st.markdown(
        """
        <div class="support-box">
            <div class="support-sub">24/7 Support</div>
            <div class="support-num">112</div>
            <div class="support-sub">Nationwide</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# Top Header & 3 KPI Cards
# ---------------------------------------------------------
active_count = 24 + len(st.session_state.dispatched_reports)
resolved_count = 187

st.markdown(
    """
    <div class="topbar-card">
        <div class="search-pill">Search location, incident...</div>
        <div class="topbar-right">
            <span class="online-status">Online</span>
            <span>Alerts <span class="bell-badge">3</span></span>
            <span><strong>Hamzak</strong> <span style="color:#94a3b8;">Admin</span></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="kpi-row">
        <div class="kpi-card kpi-red">
            <div>
                <p class="kpi-label">Active Incidents</p>
                <p class="kpi-value">{active_count}</p>
            </div>
            <span class="kpi-delta-up">+{2 + len(st.session_state.dispatched_reports)}</span>
        </div>
        <div class="kpi-card kpi-green">
            <div>
                <p class="kpi-label">Resolved Today</p>
                <p class="kpi-value">{resolved_count}</p>
            </div>
            <span class="kpi-delta-up">+12</span>
        </div>
        <div class="kpi-card kpi-blue">
            <div>
                <p class="kpi-label">Response Time</p>
                <p class="kpi-value">3.5 min</p>
            </div>
            <span class="kpi-delta-down">-0.8</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# VIEW 1: DASHBOARD (National Command Overview)
# ---------------------------------------------------------
if nav_section == "Dashboard":
    col_main, col_side = st.columns([1.65, 1.0], gap="medium")

    with col_main:
        st.markdown('<div class="panel-card"><p class="panel-title">Nigeria Command Map Overview</p>', unsafe_allow_html=True)
        loc_col1, loc_col2 = st.columns(2)
        with loc_col1:
            default_state_idx = states_list.index("FCT") if "FCT" in states_list else 0
            selected_state = st.selectbox("Inspect State", options=states_list, index=default_state_idx)
        with loc_col2:
            lgas_list = get_lgas_for_state(selected_state, geo_df)
            selected_lga = st.selectbox("Inspect LGA", options=lgas_list)

        t_lat, t_lon, target_label = get_target_coords(selected_state, selected_lga, geo_df)
        render_nigeria_map(selected_state, selected_lga, t_lat, t_lon, target_label, None, None)
        st.markdown("</div>", unsafe_allow_html=True)

        b_col1, b_col2 = st.columns(2, gap="medium")
        with b_col1:
            st.markdown('<div class="panel-card"><p class="panel-title">Incident Types (24 Active)</p>', unsafe_allow_html=True)
            types_df = pd.DataFrame(
                {"Type": ["Accident", "Medical", "Security", "Fire"], "Share (%)": [40, 30, 20, 10]}
            ).set_index("Type")
            st.bar_chart(types_df, height=160)
            st.markdown("</div>", unsafe_allow_html=True)

        with b_col2:
            st.markdown('<div class="panel-card"><p class="panel-title">Top Regions</p>', unsafe_allow_html=True)
            regions_df = pd.DataFrame(
                {"Region": ["Lagos", "Abuja", "Kano", "Rivers", "Oyo"], "Incidents": [42, 36, 28, 24, 20]}
            ).set_index("Region")
            st.bar_chart(regions_df, height=160)
            st.markdown("</div>", unsafe_allow_html=True)

    with col_side:
        st.markdown(
            """
            <div class="panel-card">
                <p class="panel-title">Live Dispatch</p>
                <div class="ambulance-visual-card">
                    <span class="ambulance-emoji">+</span>
                    <span class="ambulance-tag">EMERGENCY MEDICAL &amp; RESCUE UNIT</span>
                </div>
                <p style="font-size:1.05rem; font-weight:800; color:#ffffff; margin:0;">Accident Alert</p>
                <p class="panel-sub" style="margin:4px 0 10px 0;">Gwarinpa, Abuja • 2 min ago</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Send Response", use_container_width=True):
            st.session_state.live_dispatch_sent = True
        if st.session_state.live_dispatch_sent:
            st.success("Response unit dispatched to Gwarinpa, Abuja.")

        st.markdown('<div class="panel-card"><p class="panel-title">Latest Responder Feed</p>', unsafe_allow_html=True)
        render_responder_feed_cards()
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# VIEW 2: LIVE INCIDENTS (12) - Citizen SOS Intake, GPS Lock, Camera & Submit
# ---------------------------------------------------------
elif nav_section == "Live Incidents (12)":
    col_form, col_map = st.columns([1.15, 1.0], gap="medium")

    with col_form:
        st.markdown('<div class="panel-card"><p class="panel-title">Citizen SOS Incident Intake</p>', unsafe_allow_html=True)
        st.caption("Lock your device GPS, verify NIN in the sidebar, capture live photo evidence, and dispatch.")

        geo_lock = streamlit_geolocation()
        gps_lat = float(geo_lock["latitude"]) if isinstance(geo_lock, dict) and geo_lock.get("latitude") else None
        gps_lon = float(geo_lock["longitude"]) if isinstance(geo_lock, dict) and geo_lock.get("longitude") else None

        if gps_lat is not None and gps_lon is not None:
            st.success(f"GPS Locked: {gps_lat:.5f}, {gps_lon:.5f}")
        else:
            st.info("Click the GPS button above to lock device coordinates.")

        c1, c2 = st.columns(2)
        with c1:
            default_state_idx = states_list.index("FCT") if "FCT" in states_list else 0
            selected_state = st.selectbox("Incident State", options=states_list, index=default_state_idx)
        with c2:
            selected_lga = st.selectbox("Incident LGA", options=get_lgas_for_state(selected_state, geo_df))

        audit = check_location_mismatch(
            gps_lat,
            gps_lon,
            selected_state,
            selected_lga,
            geo_df,
            threshold_km=st.session_state.mismatch_threshold_km,
        )
        if audit["status"] == "MATCHED":
            st.success(audit["message"])
        elif audit["status"] == "MISMATCH":
            st.warning(audit["message"])

        incident_type = st.selectbox(
            "Emergency Category",
            [
                "Accident Alert",
                "Armed Robbery / Banditry / Kidnapping",
                "Fire Outbreak",
                "Flood / Medical Emergency",
            ],
        )
        evidence_photo = st.camera_input("Capture Live Incident Photo")
        description = st.text_area(
            "Situation & Landmarks",
            placeholder="Describe incident and nearby landmarks...",
        )

        live_ai = predict_incident_with_model(description, incident_type)
        predicted_incident = live_ai["prediction"] if live_ai["ok"] else incident_type
        agency = (
            route_security_agency(incident_type, description, model_prediction=predicted_incident)
            if st.session_state.auto_route_enabled
            else "Manual Command Desk Assignment"
        )
        st.info(f"**{live_ai['summary']}**  |  Auto-Routing Target: **{agency}**")

        if st.button("Dispatch Emergency Alert Now", type="primary", use_container_width=True):
            if not nin_info["is_valid"]:
                st.error("Enter a valid 11-digit NIN in the sidebar before dispatching.")
            elif not description.strip():
                st.error("Enter situation details before dispatching.")
            else:
                ai_out = predict_incident_with_model(description, incident_type)
                final_type = ai_out["prediction"] if ai_out["ok"] else incident_type
                final_agency = (
                    route_security_agency(final_type, description, model_prediction=ai_out["prediction"])
                    if st.session_state.auto_route_enabled
                    else "Manual Command Desk Assignment"
                )
                st.session_state.dispatched_reports.insert(
                    0,
                    {
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "state": selected_state,
                        "lga": selected_lga,
                        "type": final_type,
                        "agency": final_agency,
                        "nin": nin_info["nin"],
                        "nin_verified": nin_info["verified"],
                        "reporter": nin_info["full_name"] or "Unverified Citizen Reporter",
                        "reporter_photo": nin_info["photo_url"],
                        "gps_lat": gps_lat,
                        "gps_lon": gps_lon,
                        "audit_msg": audit["message"],
                        "ai_prediction": ai_out["prediction"],
                        "ai_summary": ai_out["summary"],
                        "description": description.strip(),
                        "photo": evidence_photo.getvalue() if evidence_photo is not None else None,
                        "status": "DISPATCHED TO AGENCY",
                    },
                )
                st.success(
                    f"{ai_out['summary']} — dispatched to {final_agency}. "
                    "View full ticket in Dispatch Center."
                )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_map:
        st.markdown('<div class="panel-card"><p class="panel-title">Live Incident Pin & Audit Map</p>', unsafe_allow_html=True)
        t_lat, t_lon, target_label = get_target_coords(selected_state, selected_lga, geo_df)
        render_nigeria_map(selected_state, selected_lga, t_lat, t_lon, target_label, gps_lat, gps_lon)
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# VIEW 3: DISPATCH CENTER - Personnel & Responder Command Feed
# ---------------------------------------------------------
elif nav_section == "Dispatch Center":
    st.markdown('<div class="panel-card"><p class="panel-title">Personnel Dispatch & Responder Command Feed</p>', unsafe_allow_html=True)
    st.caption("Full reporter identity, NIN verification status, GPS audit trail, target security agency, and live photos.")
    render_responder_feed_cards()
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# VIEW 4: ANALYTICS
# ---------------------------------------------------------
elif nav_section == "Analytics":
    st.markdown('<div class="panel-card"><p class="panel-title">National Incident Analytics</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.bar_chart(
            pd.DataFrame(
                {"Type": ["Accident", "Medical", "Security", "Fire"], "Count": [40, 30, 20, 10]}
            ).set_index("Type")
        )
    with c2:
        st.bar_chart(
            pd.DataFrame(
                {"Region": ["Lagos", "Abuja", "Kano", "Rivers", "Oyo"], "Incidents": [42, 36, 28, 24, 20]}
            ).set_index("Region")
        )
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# VIEW 5: REPORTS
# ---------------------------------------------------------
elif nav_section == "Reports":
    st.markdown('<div class="panel-card"><p class="panel-title">Dispatched Incident Reports Log</p>', unsafe_allow_html=True)
    if not st.session_state.dispatched_reports:
        st.info("No live reports submitted yet in this session.")
    else:
        rows = [
            {
                "Time": r["time"],
                "State": r["state"],
                "LGA": r["lga"],
                "Model Prediction": r.get("ai_prediction", r["type"]),
                "Agency": r["agency"],
                "Reporter": r["reporter"],
                "NIN": r["nin"],
                "Verified": "Yes" if r["nin_verified"] else "Flagged",
                "AI Output": r.get("ai_summary", ""),
                "Status": r["status"],
                "Details": r["description"],
            }
            for r in st.session_state.dispatched_reports
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# VIEW 6: SETTINGS
# ---------------------------------------------------------
elif nav_section == "Settings":
    st.markdown('<div class="panel-card"><p class="panel-title">Command Center Settings</p>', unsafe_allow_html=True)
    st.session_state.auto_route_enabled = st.toggle(
        "Enable Automatic Agency Routing", value=st.session_state.auto_route_enabled
    )
    st.session_state.mismatch_threshold_km = st.slider(
        "GPS Location Mismatch Threshold (km)",
        min_value=10.0,
        max_value=200.0,
        value=float(st.session_state.mismatch_threshold_km),
    )
    st.success("Command settings active for this session.")
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# Bottom Banner
# ---------------------------------------------------------
st.markdown(
    """
    <div class="bottom-ai-banner">
        <div class="banner-left">
            <div class="banner-ai-icon">AI</div>
            <p class="banner-title">Powered by AI • Built for a <span class="banner-green">Safer Nigeria</span></p>
        </div>
        <div class="banner-checks">
            <span>✓ Real-Time Dispatch</span>
            <span>✓ Smart Location Tracking</span>
            <span>✓ Faster Emergency Response</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)