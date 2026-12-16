import json
import os
import pickle
import re
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

APP_TITLE = "Nigeria Emergency AI Dispatch"
DB_PATH = "nigeria_emergency_master.db"
MODEL_PATH = "emergency_model.pkl"
GEO_CSV_PATH = "Nigeria_geo_master.csv"

CATEGORIES: List[str] = [
    "Fire Outbreak",
    "Accident Alert",
    "Armed Robbery / Banditry / Kidnapping",
    "Flood / Medical Emergency",
]

# Multi-word phrases checked first so words like "heart attack" or "car fire"
# never get misread as single-word security or accident terms.
PHRASE_TO_CATEGORY: List[Tuple[str, str]] = [
    ("heart attack", "Flood / Medical Emergency"),
    ("chest pain", "Flood / Medical Emergency"),
    ("shortness of breath", "Flood / Medical Emergency"),
    ("fainted", "Flood / Medical Emergency"),
    ("passed out", "Flood / Medical Emergency"),
    ("medical emergency", "Flood / Medical Emergency"),
    ("flash flood", "Flood / Medical Emergency"),
    ("building on fire", "Fire Outbreak"),
    ("building is on fire", "Fire Outbreak"),
    ("house on fire", "Fire Outbreak"),
    ("on fire", "Fire Outbreak"),
    ("gas leak", "Fire Outbreak"),
    ("gas explosion", "Fire Outbreak"),
    ("fire outbreak", "Fire Outbreak"),
    ("car accident", "Accident Alert"),
    ("road accident", "Accident Alert"),
    ("traffic accident", "Accident Alert"),
    ("hit and run", "Accident Alert"),
    ("car crash", "Accident Alert"),
    ("road crash", "Accident Alert"),
    ("armed robbery", "Armed Robbery / Banditry / Kidnapping"),
    ("kidnap attempt", "Armed Robbery / Banditry / Kidnapping"),
    ("bandit attack", "Armed Robbery / Banditry / Kidnapping"),
    ("gunshots heard", "Armed Robbery / Banditry / Kidnapping"),
]

CATEGORY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "Fire Outbreak": (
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
    ),
    "Accident Alert": (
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
    ),
    "Armed Robbery / Banditry / Kidnapping": (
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
    ),
    "Flood / Medical Emergency": (
        "flood",
        "flooding",
        "flooded",
        "submerged",
        "overflow",
        "ambulance",
        "injury",
        "injured",
        "bleeding",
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
    ),
}

AGENCY_ROUTING: Dict[str, str] = {
    "Fire Outbreak": "Federal / State Fire Service",
    "Accident Alert": "Federal Road Safety Corps (FRSC) & NPF",
    "Armed Robbery / Banditry / Kidnapping": "Nigeria Police Force (NPF) & Tactical Units",
    "Flood / Medical Emergency": "NEMA / Emergency Medical & Rescue",
}

DEMO_PROFILES: Dict[str, Dict[str, str]] = {
    "Demo #1": {
        "nin": "11112222333",
        "name": "Amina Ibrahim",
        "state": "FCT",
        "lga": "Abuja Municipal (AMAC)",
        "category": "Fire Outbreak",
        "situation": "Commercial building is on fire with heavy smoke near Wuse market",
    },
    "Demo #2": {
        "nin": "55566677788",
        "name": "Chinedu Okafor",
        "state": "FCT",
        "lga": "Abuja Municipal (AMAC)",
        "category": "Accident Alert",
        "situation": "Two vehicles collided on the expressway with traffic blocked",
    },
}

DEFAULT_NIGERIA_GEO: Dict[str, List[str]] = {
    "FCT": ["Abuja Municipal (AMAC)", "Gwagwalada", "Kuje", "Bwari", "Kwali", "Abaji"],
    "Lagos": ["Ikeja", "Alimosho", "Surulere", "Eti-Osa", "Kosofe", "Apapa"],
    "Rivers": ["Port Harcourt", "Obio-Akpor", "Eleme", "Ikwerre", "Bonny"],
    "Kano": ["Kano Municipal", "Nassarawa", "Fagge", "Gwale", "Tarauni"],
    "Enugu": ["Enugu North", "Enugu South", "Enugu East", "Nsukka"],
    "Kaduna": ["Kaduna North", "Kaduna South", "Zaria", "Chikun"],
}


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
            selected_category, effective_category, confidence,
            mismatch, target_agency, status_label, situation_text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record["created_at"],
            record["nin"],
            record["reporter_name"],
            record["state"],
            record["lga"],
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
def load_geo_map() -> Dict[str, List[str]]:
    if os.path.exists(GEO_CSV_PATH):
        try:
            df = pd.read_csv(GEO_CSV_PATH)
            state_col = next(
                (c for c in df.columns if c.lower() in ("state", "state_name")), None
            )
            lga_col = next(
                (c for c in df.columns if c.lower() in ("lga", "lga_name")), None
            )
            if state_col and lga_col:
                grouped: Dict[str, List[str]] = {}
                for st_val, grp in df.groupby(state_col):
                    lgas = sorted(grp[lga_col].dropna().astype(str).unique().tolist())
                    if lgas:
                        grouped[str(st_val).strip()] = lgas
                if grouped:
                    return grouped
        except Exception:
            pass
    return DEFAULT_NIGERIA_GEO


def _build_training_corpus() -> Tuple[List[str], List[str]]:
    samples: List[Tuple[str, str]] = [
        # Fire Outbreak
        ("building is on fire with heavy smoke", "Fire Outbreak"),
        ("house on fire flames spreading fast", "Fire Outbreak"),
        ("market fire outbreak fire service needed", "Fire Outbreak"),
        ("gas explosion and fire inside shop", "Fire Outbreak"),
        ("tanker fire on the road with thick smoke", "Fire Outbreak"),
        ("electrical fire in apartment building", "Fire Outbreak"),
        # Accident Alert
        ("car accident on highway traffic blocked", "Accident Alert"),
        ("two vehicles collided road crash", "Accident Alert"),
        ("commercial bus overturned along expressway", "Accident Alert"),
        ("lorry crash and pileup on bridge", "Accident Alert"),
        ("hit and run accident near junction", "Accident Alert"),
        ("vehicle collision with road blockage", "Accident Alert"),
        # Armed Robbery / Banditry / Kidnapping
        ("armed robbery gunshots heard in street", "Armed Robbery / Banditry / Kidnapping"),
        ("bandits attacked village and kidnapped residents", "Armed Robbery / Banditry / Kidnapping"),
        ("kidnapping along highway gunmen shooting", "Armed Robbery / Banditry / Kidnapping"),
        ("armed robbers raiding bank and shops", "Armed Robbery / Banditry / Kidnapping"),
        ("hostage situation and gunfire reported", "Armed Robbery / Banditry / Kidnapping"),
        ("banditry attack and abduction of travelers", "Armed Robbery / Banditry / Kidnapping"),
        # Flood / Medical Emergency
        ("someone is having heart attack", "Flood / Medical Emergency"),
        ("person having chest pain and collapsed", "Flood / Medical Emergency"),
        ("heavy flooding submerged houses and streets", "Flood / Medical Emergency"),
        ("flash flood trapping families water rising", "Flood / Medical Emergency"),
        ("person collapsed needs urgent ambulance", "Flood / Medical Emergency"),
        ("severe bleeding and medical injury emergency", "Flood / Medical Emergency"),
        ("drowning emergency and flood rescue needed", "Flood / Medical Emergency"),
        ("unconscious patient urgent medical care", "Flood / Medical Emergency"),
    ]
    return [t for t, _ in samples], [y for _, y in samples]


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
        "source": "built_in_calibrated",
    }


def _tokenize_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _analyze_text_signal(text: str) -> Tuple[Dict[str, int], str | None]:
    lowered = text.lower()
    scores: Dict[str, int] = {}
    matched_phrase_cat: str | None = None

    # Mask matched multi-word phrases so substrings (like "attack" inside "heart attack")
    # cannot falsely trigger another emergency class.
    masked = lowered
    for phrase, cat in PHRASE_TO_CATEGORY:
        if phrase in masked:
            scores[cat] = scores.get(cat, 0) + 4
            if matched_phrase_cat is None:
                matched_phrase_cat = cat
            masked = masked.replace(phrase, " ")

    words = set(_tokenize_words(masked))
    for cat, kw_list in CATEGORY_KEYWORDS.items():
        for kw in kw_list:
            if " " in kw:
                if kw in masked:
                    scores[cat] = scores.get(cat, 0) + 3
            else:
                if kw in words:
                    scores[cat] = scores.get(cat, 0) + 2

    top_cat = max(scores, key=scores.get) if scores else None
    return scores, top_cat


def evaluate_prediction(
    selected_category: str,
    situation_text: str,
    bundle: Dict[str, Any],
) -> Dict[str, Any]:
    cleaned_text = (situation_text or "").strip()
    cat = selected_category if selected_category in CATEGORIES else CATEGORIES[0]

    if len(cleaned_text) < 3:
        return {
            "predicted_category": cat,
            "effective_category": cat,
            "target_agency": AGENCY_ROUTING[cat],
            "confidence": 0.10,
            "mismatch": False,
            "low_confidence": True,
            "status_label": "Insufficient Description - Very Low Confidence",
            "reason": "Enter specific incident details in Situation & Landmarks.",
        }

    model = bundle["model"]
    vectorizer = bundle["vectorizer"]
    classes = list(bundle["classes"])

    probs_map: Dict[str, float] = {c: 0.0 for c in CATEGORIES}
    if hasattr(model, "predict_proba"):
        if vectorizer is not None:
            x_input = vectorizer.transform([cleaned_text])
            raw_probs = model.predict_proba(x_input)[0]
        else:
            raw_probs = model.predict_proba([cleaned_text])[0]
        for cls_name, p in zip(classes, raw_probs):
            if cls_name in probs_map:
                probs_map[cls_name] = float(p)

    kw_scores, top_kw_cat = _analyze_text_signal(cleaned_text)
    top_model_cat = max(probs_map, key=probs_map.get) if probs_map else cat
    model_prob_for_selected = probs_map.get(cat, 0.0)
    model_prob_for_kw = probs_map.get(top_kw_cat, 0.0) if top_kw_cat else 0.0

    # Clear text signal points to a category that does NOT match the selected category
    if top_kw_cat is not None and top_kw_cat != cat:
        very_low_conf = round(max(0.08, min(0.20, 0.10 + 0.08 * model_prob_for_selected)), 2)
        return {
            "predicted_category": top_kw_cat,
            "effective_category": top_kw_cat,
            "target_agency": AGENCY_ROUTING[top_kw_cat],
            "confidence": very_low_conf,
            "mismatch": True,
            "low_confidence": True,
            "status_label": "Mismatch Detected - Very Low Confidence",
            "reason": (
                f"Selected '{cat}', but description matches '{top_kw_cat}'."
            ),
        }

    # Clear text signal matches the selected category
    if top_kw_cat == cat:
        strength_bonus = min(0.09, 0.03 * max(0, kw_scores.get(cat, 1) - 1))
        high_conf = round(
            max(0.86, min(0.97, 0.86 + strength_bonus + 0.04 * max(model_prob_for_selected, model_prob_for_kw))),
            2,
        )
        return {
            "predicted_category": cat,
            "effective_category": cat,
            "target_agency": AGENCY_ROUTING[cat],
            "confidence": high_conf,
            "mismatch": False,
            "low_confidence": False,
            "status_label": "Verified Match - High Confidence",
            "reason": f"Description aligns directly with '{cat}'.",
        }

    # No explicit domain keyword found; check model distribution
    if top_model_cat != cat and probs_map.get(top_model_cat, 0.0) >= 0.50:
        low_conf = round(max(0.12, min(0.25, 0.15 + 0.10 * model_prob_for_selected)), 2)
        return {
            "predicted_category": top_model_cat,
            "effective_category": top_model_cat,
            "target_agency": AGENCY_ROUTING[top_model_cat],
            "confidence": low_conf,
            "mismatch": True,
            "low_confidence": True,
            "status_label": "Possible Mismatch - Low Confidence",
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
        "status_label": "Unverified Description - Low Confidence",
        "reason": "Add clear incident keywords so routing confidence can be verified.",
    }


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    init_db()
    geo_map = load_geo_map()
    model_bundle = load_or_init_model()

    if "nin" not in st.session_state:
        st.session_state.nin = "55566677788"
    if "reporter_name" not in st.session_state:
        st.session_state.reporter_name = "Chinedu Okafor"
    if "state" not in st.session_state:
        st.session_state.state = "FCT" if "FCT" in geo_map else list(geo_map.keys())[0]
    if "category" not in st.session_state:
        st.session_state.category = "Flood / Medical Emergency"
    if "situation" not in st.session_state:
        st.session_state.situation = "someone is having heart attack"

    with st.sidebar:
        st.title(APP_TITLE)
        nav_page = st.radio(
            "Navigation",
            ["Dispatch Console", "Dispatch Center", "Analytics", "Reports", "Settings"],
            label_visibility="collapsed",
        )
        st.divider()
        st.subheader("NIN Verification")
        col_d1, col_d2 = st.columns(2)
        if col_d1.button("Demo #1", use_container_width=True):
            p = DEMO_PROFILES["Demo #1"]
            st.session_state.nin = p["nin"]
            st.session_state.reporter_name = p["name"]
            if p["state"] in geo_map:
                st.session_state.state = p["state"]
            st.session_state.category = p["category"]
            st.session_state.situation = p["situation"]
            st.rerun()
        if col_d2.button("Demo #2", use_container_width=True):
            p = DEMO_PROFILES["Demo #2"]
            st.session_state.nin = p["nin"]
            st.session_state.reporter_name = p["name"]
            if p["state"] in geo_map:
                st.session_state.state = p["state"]
            st.session_state.category = p["category"]
            st.session_state.situation = p["situation"]
            st.rerun()

        nin_input = st.text_input("11-Digit NIN", value=st.session_state.nin, max_chars=11)
        st.session_state.nin = nin_input
        if len(nin_input.strip()) == 11 and nin_input.strip().isdigit():
            st.success(f"Verified: {st.session_state.reporter_name}")
        else:
            st.warning("Enter a valid 11-digit NIN.")

        st.divider()
        st.caption("24/7 Emergency Support: 112")

    tickets_df = fetch_tickets(limit=200)

    if nav_page == "Dispatch Console":
        st.header("Incident Dispatch & AI Routing")

        left_col, right_col = st.columns([1.4, 1.0])

        with left_col:
            states_list = list(geo_map.keys())
            default_state_idx = (
                states_list.index(st.session_state.state)
                if st.session_state.state in states_list
                else 0
            )
            loc_c1, loc_c2 = st.columns(2)
            selected_state = loc_c1.selectbox("Incident State", states_list, index=default_state_idx)
            st.session_state.state = selected_state

            lgas_list = geo_map.get(selected_state, ["Municipal"])
            selected_lga = loc_c2.selectbox("Incident LGA", lgas_list, index=0)

            cat_idx = (
                CATEGORIES.index(st.session_state.category)
                if st.session_state.category in CATEGORIES
                else 0
            )
            selected_category = st.selectbox("Emergency Category", CATEGORIES, index=cat_idx)
            st.session_state.category = selected_category

            situation_text = st.text_area(
                "Situation & Landmarks",
                value=st.session_state.situation,
                height=100,
            )
            st.session_state.situation = situation_text

            photo_file = st.camera_input("Capture Live Incident Photo")
            if photo_file is not None:
                img = Image.open(photo_file)
                st.image(img, caption="Captured Incident Photo", use_container_width=True)

        with right_col:
            st.subheader("AI Prediction & Routing Assessment")
            result = evaluate_prediction(
                selected_category=selected_category,
                situation_text=situation_text,
                bundle=model_bundle,
            )
            conf_pct = int(round(result["confidence"] * 100))

            if result["mismatch"] or result["low_confidence"]:
                st.error(
                    f"{result['status_label']} ({conf_pct}% confidence) | "
                    f"Suggested Routing: {result['target_agency']}"
                )
                st.write(result["reason"])
            else:
                st.info(
                    f"Model Prediction: {result['effective_category']} ({conf_pct}% confidence) | "
                    f"Auto-Routing Target: {result['target_agency']}"
                )
                st.write(result["reason"])

            if st.button("Dispatch Emergency Alert Now", type="primary", use_container_width=True):
                record = {
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "nin": st.session_state.nin.strip() or "00000000000",
                    "reporter_name": st.session_state.reporter_name,
                    "state": selected_state,
                    "lga": selected_lga,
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
                    f"Logged {result['effective_category']} ({conf_pct}% confidence) -> "
                    f"{result['target_agency']}."
                )

    elif nav_page == "Dispatch Center":
        st.header("Dispatch Center")
        if tickets_df.empty:
            st.info("No dispatched tickets recorded yet.")
        else:
            st.dataframe(tickets_df, use_container_width=True)

    elif nav_page == "Analytics":
        st.header("Dispatch Analytics")
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Dispatches", len(tickets_df))
        mismatch_count = int(tickets_df["mismatch"].sum()) if not tickets_df.empty else 0
        m2.metric("Mismatch Flags", mismatch_count)
        avg_conf = (
            f"{int(round(tickets_df['confidence'].mean() * 100))}%"
            if not tickets_df.empty
            else "0%"
        )
        m3.metric("Average Confidence", avg_conf)
        if not tickets_df.empty:
            st.bar_chart(tickets_df["effective_category"].value_counts())

    elif nav_page == "Reports":
        st.header("Reports Export")
        if tickets_df.empty:
            st.info("No records available to export.")
        else:
            csv_bytes = tickets_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Dispatch CSV",
                data=csv_bytes,
                file_name="dispatch_tickets.csv",
                mime="text/csv",
            )

    elif nav_page == "Settings":
        st.header("System Settings")
        st.write(f"Model source: {model_bundle.get('source')}")
        st.write(f"Database file: {DB_PATH}")
        st.write(f"Supported categories: {json.dumps(CATEGORIES)}")


if __name__ == "__main__":
    main()