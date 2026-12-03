import math
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st
from streamlit_geolocation import streamlit_geolocation

# ---------------------------------------------------------------------------
# Page Configuration & Immersive UX Injector
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Nigeria Emergency AI Dispatch | Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        /* General Theme Base */
        .stApp {
            background-color: #0c0e14 !important;
            color: #f8fafc;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        /* Top Header Styling */
        header[data-testid="stHeader"] {
            background: rgba(12, 14, 20, 0.9);
            backdrop-filter: blur(10px);
        }

        /* Sidebar Styling: Full Identity Match */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #06090e 0%, #0d121c 100%) !important;
            border-right: 1px solid rgba(16, 185, 129, 0.15);
            width: 320px !important;
        }
        section[data-testid="stSidebar"] * {
            color: #f8fafc !important;
        }
        section[data-testid="stSidebar"] input {
            color: #f8fafc !important;
            background-color: #111827 !important;
            border: 1px solid rgba(16, 185, 129, 0.3) !important;
            border-radius: 8px !important;
        }

        /* Tactical Header and Identity HUD */
        .logo-container {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 24px;
        }
        .ai-dispatch-title {
            font-size: 1.4rem;
            font-weight: 800;
            line-height: 1.1;
            color: #ffffff;
            letter-spacing: -0.02em;
        }
        .ai-dispatch-sub {
            font-size: 0.72rem;
            color: #10b981;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            font-weight: 700;
        }

        /* Cyberpunk Card Base */
        .cyber-card {
            background: linear-gradient(145deg, #121824 0%, #0a0d14 100%);
            border: 1px solid rgba(16, 185, 129, 0.1);
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.4);
            margin-bottom: 1.1rem;
            position: relative;
            overflow: hidden;
        }
        .cyber-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 3px;
            background: linear-gradient(90deg, #10b981, #3b82f6);
            opacity: 0.8;
        }

        /* Top HUD Telemetry Stats */
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.85rem;
            margin-bottom: 1.1rem;
        }
        .stat-card {
            background: linear-gradient(135deg, #131924 0%, #0c0f17 100%);
            border: 1px solid rgba(255, 255, 255, 0.04);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .stat-card.red { border-left: 3px solid #ef4444; }
        .stat-card.green { border-left: 3px solid #10b981; }
        .stat-card.blue { border-left: 3px solid #3b82f6; }
        
        .stat-val {
            font-size: 1.45rem;
            font-weight: 800;
            color: #ffffff;
            margin: 0;
            line-height: 1;
        }
        .stat-label {
            font-size: 0.72rem;
            font-weight: 600;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.02em;
        }
        .stat-trend {
            font-size: 0.68rem;
            font-weight: 700;
            margin-left: auto;
        }
        .stat-trend.up { color: #10b981; }
        .stat-trend.down { color: #ef4444; }

        /* Step and HUD Badge tags */
        .cyber-badge {
            display: inline-block;
            background: rgba(16, 185, 129, 0.12);
            color: #10b981;
            font-size: 0.68rem;
            font-weight: 800;
            padding: 0.2rem 0.6rem;
            border-radius: 4px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.4rem;
            border: 1px solid rgba(16, 185, 129, 0.25);
        }

        /* Large Primary Dispatch Buttons */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(95deg, #ef4444 0%, #b91c1c 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.7rem 1rem !important;
            font-weight: 700 !important;
            font-size: 0.88rem !important;
            letter-spacing: 0.04em !important;
            text-transform: uppercase;
            box-shadow: 0 4px 15px rgba(239, 68, 68, 0.25) !important;
            width: 100% !important;
            transition: all 0.2s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 20px rgba(239, 68, 68, 0.45) !important;
        }

        /* Footing Slogan Badge Graphics */
        .footer-banner {
            background: linear-gradient(90deg, #05070a 0%, #0f1624 50%, #05070a 100%);
            border: 1px solid rgba(16, 185, 129, 0.08);
            border-radius: 12px;
            padding: 0.75rem 1.25rem;
            margin-top: 1.5rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
        }
        .footer-left {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .ai-pulsar {
            width: 8px;
            height: 8px;
            background: #10b981;
            border-radius: 50%;
            animation: pulse 2s infinite;
        }
        @keyframes pulse {
            0% { transform: scale(0.9); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.5); }
            70% { transform: scale(1); box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
            100% { transform: scale(0.9); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Master Geographic Dataset & Target Indexing
# ---------------------------------------------------------------------------
NIGERIA_STATE_CENTERS = {
    "Abia": (5.4527, 7.5248), "Adamawa": (9.3265, 12.3984), "Akwa Ibom": (5.0377, 7.9128),
    "Anambra": (6.2209, 6.9370), "Bauchi": (10.3158, 9.8442), "Bayelsa": (4.7719, 6.0699),
    "Benue": (7.3369, 8.7404), "Borno": (11.8311, 13.1510), "Cross River": (5.8702, 8.5988),
    "Delta": (5.7040, 5.9339), "Ebonyi": (6.2649, 8.0137), "Edo": (6.6342, 5.9304),
    "Ekiti": (7.6678, 5.3104), "Enugu": (6.5244, 7.5186), "FCT": (9.0765, 7.3986),
    "Gombe": (10.2897, 11.1673), "Imo": (5.5720, 7.0588), "Jigawa": (12.2280, 9.5616),
    "Kaduna": (10.5105, 7.4165), "Kano": (12.0022, 8.5920), "Katsina": (12.9908, 7.6008),
    "Kebbi": (12.4539, 4.1975), "Kogi": (7.7337, 6.6906), "Kwara": (8.9669, 4.3874),
    "Lagos": (6.5244, 3.3792), "Nasarawa": (8.5705, 8.3088), "Niger": (9.9309, 5.5983),
    "Ogun": (6.9980, 3.4737), "Ondo": (7.2508, 5.2103), "Osun": (7.5629, 4.5200),
    "Oyo": (8.1574, 3.6147), "Plateau": (9.2182, 9.5179), "Rivers": (4.8396, 6.9112),
    "Sokoto": (13.0059, 5.2476), "Taraba": (7.9994, 10.7740), "Yobe": (12.2939, 11.4390),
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
        "photo_url": "https://api.dicebear.com/9.x/initials/svg?seed=Amina%20Usman&backgroundColor=059669",
    },
    "55566677788": {
        "full_name": "Chinedu Okafor",
        "status": "VERIFIED (DEMO)",
        "photo_url": "https://api.dicebear.com/9.x/initials/svg?seed=Chinedu%20Okafor&backgroundColor=1e3a8a",
    },
}

# ---------------------------------------------------------------------------
# Background Service Helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_geo_master() -> pd.DataFrame | None:
    geo_path = Path("geo_master.csv")
    if geo_path.exists():
        try:
            return pd.read_csv(geo_path)
        except Exception:
            return None
    return None

def get_states_list(geo_df: pd.DataFrame | None) -> list[str]:
    if geo_df is not None and not geo_df.empty:
        cols = {c.lower(): c for c in geo_df.columns}
        state_col = cols.get("state")
        if state_col:
            states = sorted({str(s).strip() for s in geo_df[state_col].dropna().unique() if str(s).strip()})
            if states:
                return states
    return sorted(NIGERIA_STATE_CENTERS.keys())

def get_lgas_for_state(state_name: str, geo_df: pd.DataFrame | None) -> list[str]:
    if geo_df is not None and not geo_df.empty and state_name:
        cols = {c.lower(): c for c in geo_df.columns}
        state_col = cols.get("state")
        lga_col = cols.get("lga")
        if state_col and lga_col:
            matches = geo_df[geo_df[state_col].astype(str).str.strip().str.lower() == state_name.strip().lower()]
            lgas = sorted({str(x).strip() for x in matches[lga_col].dropna().unique() if str(x).strip()})
            if lgas:
                return lgas
    return DEFAULT_LGAS.get(state_name, ["Central Zone"])

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = math.sin(d_lat/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(d_lon/2)**2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def route_security_agency(incident_type: str, description: str) -> str:
    text = f"{incident_type} {description}".lower()
    if any(k in text for k in ["fire", "blaze", "burning", "explosion", "gas"]):
        return "Federal & State Fire Service / NEMA"
    if any(k in text for k in ["crash", "accident", "highway", "collision"]):
        return "Federal Road Safety Corps (FRSC) / NPF"
    if any(k in text for k in ["kidnap", "bandit", "robbery", "gun", "attack"]):
        return "Nigeria Police Force (NPF) / military Joint Task Force (JTF)"
    if any(k in text for k in ["flood", "collapse", "disaster", "medical", "injury"]):
        return "National Emergency Management Agency (NEMA) Rescue Team"
    return "Nigeria Police Force (NPF) Emergency Dispatch Unit"

# ---------------------------------------------------------------------------
# Biometric Identification Identity Validation
# ---------------------------------------------------------------------------
def check_nin(nin_string: str) -> dict:
    cleaned = (nin_string or "").strip()
    if not re.fullmatch(r"\d{11}", cleaned):
        return {
            "nin": cleaned, "is_valid": False, "verified": False,
            "name": None, "photo": None, "msg": "Format Alert: Enter an 11-digit NIN."
        }
    
    match = DEMO_NIN_RECORDS.get(cleaned)
    if match:
        return {
            "nin": cleaned, "is_valid": True, "verified": True,
            "name": match["full_name"], "photo": match["photo_url"],
            "msg": f"Verification Success: {match['full_name']}"
        }
    
    return {
        "nin": cleaned, "is_valid": True, "verified": False,
        "name": None, "photo": None, "msg": "Identity Mismatch: NIN not found in master records."
    }

def draw_nin_identity_panel() -> dict:
    st.markdown("### 🪪 Biometric NIN Validation")
    st.caption("Secure identity submission for immediate resource allocation.")
    
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        if st.button("ID Profile #1", use_container_width=True):
            st.session_state.nin_str_val = "11122233344"
    with col_d2:
        if st.button("ID Profile #2", use_container_width=True):
            st.session_state.nin_str_val = "55566677788"

    nin_input = st.text_input(
        "NIN",
        key="nin_str_val",
        max_chars=11,
        placeholder="Input 11-digit number...",
        label_visibility="collapsed"
    )
    
    result = check_nin(nin_input)
    if not nin_input.strip():
        st.info("Input NIN or choose a test profile above.")
        return result
        
    if not result["is_valid"]:
        st.error(result["msg"])
    elif result["verified"]:
        st.success(result["msg"])
        col_img, col_txt = st.columns([1, 2.2])
        with col_img:
            if result["photo"]:
                st.image(result["photo"], width=72)
        with col_txt:
            st.markdown(f"**Full Name:**\n{result['name']}")
            st.markdown("**Validation:** `ACTIVE`")
    else:
        st.warning(result["msg"])
        
    return result

# ---------------------------------------------------------------------------
# Dynamic Interactive Mapping & Spatial Audits
# ---------------------------------------------------------------------------
def evaluate_geospatial_audit(gps_lat: float | None, gps_lon: float | None, state: str, lga: str | None, geo_df: pd.DataFrame | None) -> dict:
    if gps_lat is None or gps_lon is None:
        return {"status": "NO_TELEMETRY", "is_mismatch": False, "msg": "Awaiting device lock in step 1."}
        
    if state and geo_df is not None and not geo_df.empty:
        cols = {c.lower(): c for c in geo_df.columns}
        sc, lc, ltc, lnc = cols.get("state"), cols.get("lga"), cols.get("lat") or cols.get("latitude"), cols.get("lon") or cols.get("longitude")
        
        if sc and ltc and lnc:
            matched_state = geo_df[geo_df[sc].astype(str).str.strip().str.lower() == state.strip().lower()]
            if lga and lc:
                matched_lga = matched_state[matched_state[lc].astype(str).str.strip().str.lower() == lga.strip().lower()]
                if not matched_lga.empty:
                    matched_state = matched_lga
            
            if not matched_state.empty:
                r_lat = float(pd.to_numeric(matched_state[ltc], errors="coerce").dropna().mean())
                r_lon = float(pd.to_numeric(matched_state[lnc], errors="coerce").dropna().mean())
                if not (math.isnan(r_lat) or math.isnan(r_lon)):
                    dist = round(haversine_km(gps_lat, gps_lon, r_lat, r_lon), 1)
                    if dist > 85.0:
                        return {
                            "status": "MISMATCH_ALERT", "is_mismatch": True, "dist": dist,
                            "msg": f"Discrepancy: Location is ~{dist} km from current coordinates."
                        }
                    return {
                        "status": "MATCHED", "is_mismatch": False, "dist": dist,
                        "msg": f"Matching confirmation: Coordinates verified (~{dist} km)."
                    }
                    
    c_state = (state or "").strip()
    s_coords = next((coords for n, coords in NIGERIA_STATE_CENTERS.items() if n.lower() == c_state.lower()), None)
    if not s_coords:
        return {"status": "UNAUDITED", "is_mismatch": False, "msg": "Audit verification unavailable."}
        
    dist = round(haversine_km(gps_lat, gps_lon, s_coords[0], s_coords[1]), 1)
    if dist > 85.0:
         return {
            "status": "MISMATCH_ALERT", "is_mismatch": True, "dist": dist,
            "msg": f"Telemetry Mismatch: Lock is ~{dist} km away."
         }
    return {
        "status": "MATCHED", "is_mismatch": False, "dist": dist,
        "msg": f"Identity matches locked coordinates (~{dist} km)."
    }

def determine_dot_centroid(state: str, lga: str | None, geo_df: pd.DataFrame | None) -> tuple[float, float, str]:
    if geo_df is not None and not geo_df.empty and state:
        cols = {c.lower(): c for c in geo_df.columns}
        sc, lc, ltc, lnc = cols.get("state"), cols.get("lga"), cols.get("lat") or cols.get("latitude"), cols.get("lon") or cols.get("longitude")
        if sc and ltc and lnc:
            st_matches = geo_df[geo_df[sc].astype(str).str.strip().str.lower() == state.strip().lower()]
            if lga and lc:
                lga_matches = st_matches[st_matches[lc].astype(str).str.strip().str.lower() == lga.strip().lower()]
                if not lga_matches.empty:
                    la = float(pd.to_numeric(lga_matches[ltc], errors="coerce").dropna().mean())
                    lo = float(pd.to_numeric(lga_matches[lnc], errors="coerce").dropna().mean())
                    if not (math.isnan(la) or math.isnan(lo)):
                        return la, lo, f"{lga}, {state}"
            if not st_matches.empty:
                la = float(pd.to_numeric(st_matches[ltc], errors="coerce").dropna().mean())
                lo = float(pd.to_numeric(st_matches[lnc], errors="coerce").dropna().mean())
                if not (math.isnan(la) or math.isnan(lo)):
                    return la, lo, f"{lga}, {state}" if lga else state
                    
    cs = (state or "FCT").strip()
    for name, crd in NIGERIA_STATE_CENTERS.items():
        if name.lower() == cs.lower():
            return crd[0], crd[1], f"{lga}, {name}" if lga else name
    return 9.0765, 7.3986, "FCT (Abuja)"

def render_tactical_visual_map(state: str, lga: str | None, geo_df: pd.DataFrame | None, gps_lat: float | None, gps_lon: float | None):
    t_lat, t_lon, label = determine_dot_centroid(state, lga, geo_df)
    layers = []
    
    # Selected state center
    layers.append(pdk.Layer(
        "ScatterplotLayer",
        data=pd.DataFrame([{"lat": t_lat, "lon": t_lon, "lbl": f"Emergency Point: {label}"}]),
        get_position="[lon, lat]",
        get_color="[239, 68, 68, 250]",
        get_radius=15000,
        pickable=True
    ))
    
    # Active user trace location
    if gps_lat is not None and gps_lon is not None:
        layers.append(pdk.Layer(
            "ScatterplotLayer",
            data=pd.DataFrame([{"lat": gps_lat, "lon": gps_lon, "lbl": "Verified telemetry lock"}]),
            get_position="[lon, lat]",
            get_color="[59, 130, 246, 210]",
            get_radius=9000,
            pickable=True
        ))
        
    st.caption(f"🔴 Selected Coordinate Pin: {label} ({t_lat:.4f}, {t_lon:.4f}) {' | 🔵 Telemetry Locked' if gps_lat else ''}")
    st.pydeck_chart(pdk.Deck(
        map_style="mapbox://styles/mapbox/dark-v10",
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=t_lat, longitude=t_lon, zoom=7.2 if lga else 6.2, pitch=0),
        tooltip={"text": "{lbl}"}
    ), use_container_width=True)

# ---------------------------------------------------------------------------
# Interface Orchestrator Layout
# ---------------------------------------------------------------------------
if "dispatched_reports" not in st.session_state:
    st.session_state.dispatched_reports = []
    
geo_df = load_geo_master()
states_master = get_states_list(geo_df)

# Top Nav HUD and Control Bar
with st.sidebar:
    st.markdown(
        """
        <div class="logo-container">
            <img src="https://upload.wikimedia.org/wikipedia/commons/7/70/Coat_of_arms_of_Nigeria.svg" width="48" style="filter: drop-shadow(0 0 6px rgba(16, 185, 129, 0.4));" />
            <div>
                <div class="ai-dispatch-title">Nigeria Emergency</div>
                <div class="ai-dispatch-sub">AI Dispatch Center</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    view_tier = st.radio(
        "NAVIGATION",
        ["Dashboard", "Incident Dispatch", "Responder Command Feed"],
        index=1,
        label_visibility="collapsed"
    )
    
    st.divider()
    id_package = draw_nin_sidebar = draw_nin_identity_panel()
    st.divider()
    st.caption("🚨 Hotlines: **112** (Nigeria Toll-Free)")

# Core HUD Panels
st.markdown(
    """
    <div class="stats-grid">
        <div class="stat-card red">
            <div>
                <p class="stat-label">Active Incidents</p>
                <h3 class="stat-val">24</h3>
            </div>
            <span class="stat-trend up">↑ +2</span>
        </div>
        <div class="stat-card green">
            <div>
                <p class="stat-label">Resolved Today</p>
                <h3 class="stat-val">187</h3>
            </div>
            <span class="stat-trend up">↑ +12</span>
        </div>
        <div class="stat-card blue">
            <div>
                <p class="stat-label">Response Time</p>
                <h3 class="stat-val">3.5 min</h3>
            </div>
            <span class="stat-trend down">↓ -0.8</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

if view_tier == "Dashboard":
    # Complete high-level executive report panel
    st.subheader("Operational Readiness Control Panel")
    st.info("Select navigation view in the sidebar to review live dispatches and respond to incoming feeds.")
    
elif view_tier == "Incident Dispatch":
    sec_left, sec_right = st.columns([1.1, 0.9], gap="medium")
    
    with sec_left:
        # Step 1: Device Telemetry Location Capture
        st.markdown(
            """
            <div class="cyber-card">
                <span class="cyber-badge">Telemetry Status</span>
                <p style="font-size: 1.05rem; font-weight: 700; color: #ffffff; margin-bottom: 2px;">Capturing Live Coordinate Geolocation</p>
                <p style="font-size: 0.82rem; color: #94a3b8; margin: 0;">Provide temporary browser access to verify your actual physical threat presence.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        telemetry_capture = streamlit_geolocation()
        device_lat = float(telemetry_capture["latitude"]) if isinstance(telemetry_capture, dict) and telemetry_capture.get("latitude") is not None else None
        device_lon = float(telemetry_capture["longitude"]) if isinstance(telemetry_capture, dict) and telemetry_capture.get("longitude") is not None else None
        
        if device_lat is not None and device_lon is not None:
            st.success(f"Locked Network coordinates: Lat {device_lat:.4f}, Lon {device_lon:.4f}")
        else:
            st.info("Browser checking trace permissions. Grant lock approval.")
            
        # Step 2: Emergency Details Input Form
        st.markdown(
            """
            <div class="cyber-card">
                <span class="cyber-badge">Classification</span>
                <p style="font-size: 1.05rem; font-weight: 700; color: #ffffff; margin-bottom: 2px;">Locality & Hazard Classifications</p>
                <p style="font-size: 0.82rem; color: #94a3b8; margin: 0;">Specify coordinates. Submissions automatically activate localized agency support.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        row_st, row_lga = st.columns(2)
        with row_st:
            d_index = states_master.index("FCT") if "FCT" in states_master else 0
            chosen_state = st.selectbox("Hazard State", options=states_master, index=d_index)
        with row_lga:
            chosen_lga = st.selectbox("LGA / Area Zone", options=get_lgas_for_state(chosen_state, geo_df))
            
        alert_category = st.selectbox(
            "Crisis Tier Threat Class",
            [
                "Armed Assault / Kidnapping",
                "Severe Fire Outbreak / Gas Ignitions",
                "High-Speed Highway Vehicle Crushes",
                "Disaster Fluvial Flooding / Structural Collapse",
                "Critical Medical Urgent Need Case"
            ]
        )
        
        spatial_audit = evaluate_geospatial_audit(device_lat, device_lon, chosen_state, chosen_lga, geo_df)
        if spatial_audit["status"] == "MISMATCH_ALERT":
            st.warning(spatial_audit["msg"])
        elif spatial_audit["status"] == "MATCHED":
            st.success(spatial_audit["msg"])
        else:
            st.info(spatial_audit["msg"])
            
        # Step 3: Situation Report Capture and Send Button
        st.markdown(
            """
            <div class="cyber-card">
                <span class="cyber-badge">Visuals & Context</span>
                <p style="font-size: 1.05rem; font-weight: 700; color: #ffffff; margin-bottom: 2px;">Camera Evidence Capture & Situation Brief</p>
                <p style="font-size: 0.82rem; color: #94a3b8; margin: 0;">Take real-time photo confirmation (if safe) and mention specific landmarks.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        captured_image = st.camera_input("Optical scene capture")
        visual_situation = st.text_area("Critical situation description and landmark indications", placeholder="Enter specific landmark Details...", height=105)
        
        destination_agency = route_security_agency(alert_category, visual_situation)
        st.info(f"👉 Recommended Auto-Routing Target: **{destination_agency}**")
        
        if st.button("🚨 DISPATCH EMERGENCY ALERT NOW", type="primary", use_container_width=True):
            if not id_package.get("is_valid"):
                st.error("Submission requires a valid 11-digit NIN.")
            elif not visual_situation.strip():
                st.error("Identify at least a minor specific incident brief.")
            else:
                dispatch_ticket = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "nin": id_package.get("nin"),
                    "reporter": id_package.get("name") or "System Record-Linked Alert",
                    "id_state": id_package.get("verified"),
                    "id_img": id_package.get("photo"),
                    "state": chosen_state,
                    "lga": chosen_lga,
                    "device_lat": device_lat,
                    "device_lon": device_lon,
                    "audit_class": spatial_audit["status"],
                    "audit_details": spatial_audit["msg"],
                    "threat": alert_category,
                    "details": visual_situation.strip(),
                    "routing": destination_agency,
                    "shot": captured_image.getvalue() if captured_image is not None else None
                }
                st.session_state.dispatched_reports.insert(0, dispatch_ticket)
                st.success(f"Broadcasting alarm status directly to responders. Resource mobilization underway.")
                
    with sec_right:
        st.markdown(
            """
            <div class="cyber-card">
                <span class="cyber-badge">Real-Time Tracker Map</span>
                <p style="font-size: 1.05rem; font-weight: 700; color: #ffffff; margin-bottom: 2px;">Dynamic Geographic Response Pin</p>
                <p style="font-size: 0.82rem; color: #94a3b8; margin: 0;">Red dot moves dynamically across Nigeria's 36 states and FCT based on your selections.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        render_tactical_visual_map(chosen_state, chosen_lga, geo_df, device_lat, device_lon)
        
        st.markdown(
            f"""
            <div class="cyber-card">
                <span class="cyber-badge">Summary Information Preview</span>
                <p style="font-size: 1.05rem; font-weight: 700; color: #ffffff; margin-bottom: 2px;">Dispatch Ticket Summary</p>
                <p style="font-size: 0.85rem; color: #94a3b8; margin: 0; line-height: 1.6;">
                    <strong>Hazard Zone:</strong> {chosen_lga}, {chosen_state}<br>
                    <strong>Classification Tier:</strong> {alert_category}<br>
                    <strong>National ID Record:</strong> {id_package.get('nin') or 'Unknown Entry'} ({'Verified' if id_package.get('verified') else 'Awaiting Validation'})<br>
                    <strong>Image Evidence:</strong> {'Confirmed attached ✅' if captured_image is not None else 'Unsubmitted'}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

else:
    st.markdown(
        """
        <div class="cyber-card">
            <span class="cyber-badge">Control HUD Panel</span>
            <p style="font-size: 1.1rem; font-weight: 700; color: #ffffff; margin-bottom: 2px;">Incoming Rapid Response Live Alerts Feed</p>
            <p style="font-size: 0.82rem; color: #94a3b8; margin: 0;">Coordinate deployment resources based on biometric and geospatial verification data.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    threat_log = st.session_state.dispatched_reports
    if not threat_log:
        st.info("Operational logs report no ongoing incidents. Use Incident Dispatch to initiate simulated data.")
    else:
        for ind, doc in enumerate(threat_log, start=1):
            with st.container(border=True):
                st.markdown(f"### ⚡ INCIDENT REPORT TICKET #{ind} - {doc['threat']}")
                col_c1, col_c2 = st.columns([2, 1])
                with col_c1:
                    st.markdown(f"**Dispatched Stamp:** {doc['timestamp']}")
                    st.markdown(f"**Target Zone:** {doc['lga']}, {doc['state']}")
                    st.markdown(f"**Dispatched Support Routing:** {doc['routing']}")
                    st.markdown(f"**Identity Tracker:** {doc['reporter']} (`{doc['nin']}`) — {'Verified' if doc['id_state'] else 'Audit Priority Flag'}")
                    st.markdown(f"**Audit Telemetry Info:** {doc['audit_details']}")
                    st.markdown(f"**Crisis Event details:** {doc['details']}")
                with col_c2:
                    if doc.get("shot"):
                        st.image(doc["shot"], caption="Verified dispatch optical evidence", use_container_width=True)
                    elif doc.get("id_img"):
                        st.image(doc["id_img"], caption="Matched NIN identity picture", width=120)

# ---------------------------------------------------------------------------
# Dynamic Footing Slogan Badge Graphics
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="footer-banner">
        <div class="footer-left">
            <div class="ai-pulsar"></div>
            <p style="font-size: 0.85rem; font-weight: 600; margin: 0; color: #ffffff;">Powered by AI • Built for a Safer Nigeria</p>
        </div>
        <div style="font-size: 0.78rem; color: #10b981; font-weight: 700; display: flex; gap: 16px;">
            <span>🛡️ Real-Time Dispatch</span>
            <span>📍 Smart Location Tracking</span>
            <span>⚡ Faster Emergency Response</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)