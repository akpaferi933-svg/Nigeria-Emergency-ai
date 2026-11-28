import math
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st
from streamlit_geolocation import streamlit_geolocation

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Nigeria National Emergency AI | Command & Dispatch Portal",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Web Application Styling (Modern Light-Blue & Tactical Navy UI)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        /* App Background & Typography */
        .stApp {
            background-color: #f1f5f9;
            color: #0f172a;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        /* Hide default Streamlit top decoration bar for a cleaner web feel */
        header[data-testid="stHeader"] {
            background: rgba(241, 245, 249, 0.85);
            backdrop-filter: blur(8px);
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
            color: #f8fafc;
        }
        section[data-testid="stSidebar"] * {
            color: #f8fafc;
        }
        section[data-testid="stSidebar"] input {
            color: #0f172a !important;
            background-color: #ffffff !important;
            border-radius: 8px !important;
        }

        /* Hero Command Banner */
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 60%, #0284c7 100%);
            padding: 1.6rem 2rem;
            border-radius: 16px;
            color: #ffffff;
            box-shadow: 0 12px 28px rgba(15, 23, 42, 0.16);
            margin-bottom: 1.25rem;
            border: 1px solid rgba(255, 255, 255, 0.15);
        }
        .hero-top-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
            margin-bottom: 0.65rem;
        }
        .live-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(16, 185, 129, 0.2);
            border: 1px solid rgba(52, 211, 153, 0.55);
            color: #a7f3d0;
            padding: 0.28rem 0.85rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }
        .pulse-dot {
            width: 8px;
            height: 8px;
            background-color: #34d399;
            border-radius: 50%;
            box-shadow: 0 0 0 4px rgba(52, 211, 153, 0.3);
        }
        .coverage-pill {
            background: rgba(255, 255, 255, 0.14);
            padding: 0.28rem 0.85rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #e0f2fe;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 800;
            margin: 0;
            letter-spacing: -0.02em;
            color: #ffffff;
        }
        .hero-subtitle {
            margin: 0.35rem 0 0 0;
            font-size: 0.96rem;
            color: #dbeafe;
            max-width: 780px;
        }

        /* Agency Status Strip */
        .agency-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.85rem;
            margin-bottom: 1.25rem;
        }
        @media (max-width: 900px) {
            .agency-grid {
                grid-template-columns: repeat(2, 1fr);
            }
        }
        .agency-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 4px solid #2563eb;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .agency-card.red { border-left-color: #dc2626; }
        .agency-card.amber { border-left-color: #d97706; }
        .agency-card.green { border-left-color: #059669; }
        .agency-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            color: #64748b;
            letter-spacing: 0.04em;
        }
        .agency-name {
            font-size: 0.98rem;
            font-weight: 700;
            color: #0f172a;
            margin-top: 2px;
        }
        .agency-status {
            font-size: 0.78rem;
            color: #059669;
            font-weight: 600;
            margin-top: 4px;
        }

        /* Section Cards */
        .web-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 1.2rem 1.35rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
            margin-bottom: 1rem;
        }
        .step-badge {
            display: inline-block;
            background: #dbeafe;
            color: #1d4ed8;
            font-size: 0.74rem;
            font-weight: 800;
            padding: 0.2rem 0.65rem;
            border-radius: 6px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.35rem;
        }
        .card-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0 0 0.25rem 0;
        }
        .card-desc {
            font-size: 0.86rem;
            color: #475569;
            margin: 0;
        }

        /* Primary Dispatch Button */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #dc2626 0%, #b91c1c 100%);
            color: white;
            border: none;
            border-radius: 10px;
            padding: 0.75rem 1.25rem;
            font-weight: 700;
            font-size: 1rem;
            letter-spacing: 0.02em;
            box-shadow: 0 6px 18px rgba(220, 38, 38, 0.28);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 22px rgba(220, 38, 38, 0.38);
        }

        /* Sidebar Secondary Buttons */
        section[data-testid="stSidebar"] div.stButton > button {
            background-color: rgba(255, 255, 255, 0.12);
            color: #ffffff;
            border: 1px solid rgba(255, 255, 255, 0.22);
            border-radius: 8px;
            font-size: 0.8rem;
        }
        section[data-testid="stSidebar"] div.stButton > button:hover {
            background-color: rgba(56, 189, 248, 0.25);
            border-color: #38bdf8;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Reference Data: All 36 States + FCT & Default LGAs
# ---------------------------------------------------------------------------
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
    "Abia": ["Aba North", "Aba South", "Umuahia North", "Umuahia South", "Ohafia"],
    "Adamawa": ["Yola North", "Yola South", "Mubi North", "Jimeta", "Numan"],
    "Akwa Ibom": ["Uyo", "Eket", "Ikot Ekpene", "Oron", "Ikono"],
    "Anambra": ["Awka North", "Awka South", "Onitsha North", "Onitsha South", "Nnewi North"],
    "Bauchi": ["Bauchi", "Azare", "Misau", "Jama'are", "Tafawa Balewa"],
    "Bayelsa": ["Yenagoa", "Brass", "Ogbia", "Sagbama", "Southern Ijaw"],
    "Benue": ["Makurdi", "Gboko", "Otukpo", "Katsina-Ala", "Vandeikya"],
    "Borno": ["Maiduguri", "Jere", "Biu", "Dikwa", "Monguno"],
    "Cross River": ["Calabar Municipal", "Calabar South", "Ikom", "Ogoja", "Obudu"],
    "Delta": ["Warri South", "Uvwie", "Oshimili South (Asaba)", "Ughelli North", "Sapele"],
    "Ebonyi": ["Abakaliki", "Afikpo North", "Ezza North", "Ikwo", "Onicha"],
    "Edo": ["Oredo", "Egor", "Ikpoba-Okha", "Etsako West", "Esan West"],
    "Ekiti": ["Ado-Ekiti", "Ikere", "Ikole", "Oye", "Ijero"],
    "Enugu": ["Enugu North", "Enugu South", "Enugu East", "Nsukka", "Agbani"],
    "FCT": ["Abuja Municipal (AMAC)", "Gwagwalada", "Kuje", "Bwari", "Kwali", "Abaji"],
    "Gombe": ["Gombe", "Kaltungo", "Dukku", "Nafada", "Billiri"],
    "Imo": ["Owerri Municipal", "Owerri North", "Orlu", "Okigwe", "Mbaitoli"],
    "Jigawa": ["Dutse", "Hadejia", "Gumel", "Kazaure", "Ringim"],
    "Kaduna": ["Kaduna North", "Kaduna South", "Zaria", "Kafanchan (Jema'a)", "Chikun"],
    "Kano": ["Kano Municipal", "Nassarawa", "Fagge", "Tarauni", "Gwale", "Dala"],
    "Katsina": ["Katsina", "Daura", "Funtua", "Malumfashi", "Dutsin-Ma"],
    "Kebbi": ["Birnin Kebbi", "Argungu", "Yauri", "Zuru", "Jega"],
    "Kogi": ["Lokoja", "Okene", "Idah", "Anyigba (Dekina)", "Kabba-Bunu"],
    "Kwara": ["Ilorin West", "Ilorin East", "Ilorin South", "Offa", "Omu-Aran"],
    "Lagos": ["Ikeja", "Lagos Island", "Surulere", "Alimosho", "Eti-Osa", "Badagry"],
    "Nasarawa": ["Lafia", "Keffi", "Karu", "Akwanga", "Nasarawa"],
    "Niger": ["Minna (Chanchaga)", "Bida", "Kontagora", "Suleja", "Lapai"],
    "Ogun": ["Abeokuta South", "Abeokuta North", "Ado-Odo/Ota", "Ijebu Ode", "Sagamu"],
    "Ondo": ["Akure South", "Akure North", "Ondo West", "Owo", "Okitipupa"],
    "Osun": ["Osogbo", "Ile-Ife", "Ilesa East", "Ede North", "Iwo"],
    "Oyo": ["Ibadan North", "Ibadan South-West", "Ogbomoso North", "Oyo East", "Iseyin"],
    "Plateau": ["Jos North", "Jos South", "Barkin Ladi", "Shendam", "Pankshin"],
    "Rivers": ["Port Harcourt", "Obio-Akpor", "Eleme", "Bonny", "Ikwerre"],
    "Sokoto": ["Sokoto North", "Sokoto South", "Tambuwal", "Wurno", "Gwadabawa"],
    "Taraba": ["Jalingo", "Wukari", "Bali", "Takum", "Gembu (Sardauna)"],
    "Yobe": ["Damaturu", "Potiskum", "Gashua (Bade)", "Nguru", "Geidam"],
    "Zamfara": ["Gusau", "Kaura Namoda", "Talata Mafara", "Anka", "Tsafe"],
}

# Demo/test NIN registry for testing identity & profile photo preview before connecting a live API
DEMO_NIN_RECORDS = {
    "11122233344": {
        "full_name": "Amina Usman",
        "status": "VERIFIED (DEMO)",
        "photo_url": "https://api.dicebear.com/9.x/initials/svg?seed=Amina%20Usman&backgroundColor=1d4ed8",
    },
    "55566677788": {
        "full_name": "Chinedu Okafor",
        "status": "VERIFIED (DEMO)",
        "photo_url": "https://api.dicebear.com/9.x/initials/svg?seed=Chinedu%20Okafor&backgroundColor=0f766e",
    },
}


# ---------------------------------------------------------------------------
# Data & Geospatial Helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_geo_master() -> pd.DataFrame | None:
    """Load geo_master.csv if available in the repository."""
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
            states = sorted(
                {str(s).strip() for s in geo_df[state_col].dropna().unique() if str(s).strip()}
            )
            if states:
                return states
    return sorted(NIGERIA_STATE_CENTERS.keys())


def get_lgas_for_state(state_name: str, geo_df: pd.DataFrame | None) -> list[str]:
    if geo_df is not None and not geo_df.empty and state_name:
        cols = {c.lower(): c for c in geo_df.columns}
        state_col = cols.get("state")
        lga_col = cols.get("lga")
        if state_col and lga_col:
            matches = geo_df[
                geo_df[state_col].astype(str).str.strip().str.lower()
                == state_name.strip().lower()
            ]
            lgas = sorted(
                {str(x).strip() for x in matches[lga_col].dropna().unique() if str(x).strip()}
            )
            if lgas:
                return lgas
    return DEFAULT_LGAS.get(state_name, ["Central / Headquarters LGA"])


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    return 2 * radius_km * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def route_security_agency(incident_type: str, description: str) -> str:
    text = f"{incident_type} {description}".lower()
    if any(k in text for k in ["fire", "burning", "blaze", "smoke", "explosion", "gas"]):
        return "Federal / State Fire Service & NEMA"
    if any(k in text for k in ["accident", "crash", "collision", "highway", "road"]):
        return "Federal Road Safety Corps (FRSC) & Nigeria Police Force"
    if any(k in text for k in ["bandit", "kidnap", "robbery", "armed", "attack", "gun"]):
        return "Nigeria Police Force (NPF), DSS & Joint Task Force (JTF)"
    if any(k in text for k in ["flood", "collapse", "building", "disaster", "medical"]):
        return "NEMA / SEMA Emergency Medical & Rescue Team"
    return "Nigeria Police Force (NPF) & National Emergency Control Center"


# ---------------------------------------------------------------------------
# NIN Verification Module
# ---------------------------------------------------------------------------
def verify_nin(nin_value: str, use_live_api: bool = False) -> dict:
    cleaned = (nin_value or "").strip()

    if not re.fullmatch(r"\d{11}", cleaned):
        return {
            "nin": cleaned,
            "is_valid": False,
            "verified": False,
            "full_name": None,
            "photo_url": None,
            "message": "Invalid format: NIN must be exactly 11 digits.",
        }

    # Live API integration hook via st.secrets["NIN_API_URL"] & st.secrets["NIN_API_KEY"]
    if use_live_api and "NIN_API_KEY" in st.secrets and "NIN_API_URL" in st.secrets:
        pass

    record = DEMO_NIN_RECORDS.get(cleaned)
    if record:
        return {
            "nin": cleaned,
            "is_valid": True,
            "verified": True,
            "full_name": record["full_name"],
            "photo_url": record["photo_url"],
            "message": f"Identity Verified: {record['full_name']}",
        }

    return {
        "nin": cleaned,
        "is_valid": True,
        "verified": False,
        "full_name": None,
        "photo_url": None,
        "message": "Unverified NIN: Not found in verified registry. Flagged for security review.",
    }


def render_nin_sidebar() -> dict:
    st.markdown("### 🪪 Citizen NIN Verification")
    st.caption("Mandatory identity binding to deter false alarms and spoofed dispatches.")

    if "nin_input_value" not in st.session_state:
        st.session_state.nin_input_value = ""

    col_demo1, col_demo2 = st.columns(2)
    with col_demo1:
        if st.button("Demo ID #1", use_container_width=True):
            st.session_state.nin_input_value = "11122233344"
    with col_demo2:
        if st.button("Demo ID #2", use_container_width=True):
            st.session_state.nin_input_value = "55566677788"

    nin_input = st.text_input(
        "11-Digit National Identity Number",
        key="nin_input_value",
        max_chars=11,
        placeholder="Enter 11-digit NIN...",
    )

    result = verify_nin(nin_input, use_live_api=False)

    if not nin_input.strip():
        st.info("Enter your 11-digit NIN or click a Demo ID button above to test photo verification.")
        return result

    if not result["is_valid"]:
        st.error(result["message"])
    elif result["verified"]:
        st.success(result["message"])
        c_img, c_txt = st.columns([1, 2])
        with c_img:
            if result["photo_url"]:
                st.image(result["photo_url"], width=80)
        with c_txt:
            st.markdown(f"**Name:** {result['full_name']}")
            st.markdown("**Status:** `VERIFIED`")
    else:
        st.warning(result["message"])

    return result


# ---------------------------------------------------------------------------
# Geospatial Location Mismatch & Dynamic Red-Dot Map
# ---------------------------------------------------------------------------
def check_location_mismatch(
    gps_lat: float | None,
    gps_lon: float | None,
    selected_state: str,
    selected_lga: str | None,
    geo_df: pd.DataFrame | None = None,
    max_distance_km: float = 85.0,
) -> dict:
    if gps_lat is None or gps_lon is None:
        return {
            "status": "NO_GPS",
            "is_mismatch": False,
            "distance_km": None,
            "message": "GPS not locked yet—click the location button in Step 1 to cross-check your physical position.",
        }

    if selected_state and geo_df is not None and not geo_df.empty:
        cols = {c.lower(): c for c in geo_df.columns}
        state_col = cols.get("state")
        lga_col = cols.get("lga")
        lat_col = cols.get("lat") or cols.get("latitude")
        lon_col = cols.get("lon") or cols.get("lng") or cols.get("longitude")

        if state_col and lat_col and lon_col:
            subset = geo_df[
                geo_df[state_col].astype(str).str.strip().str.lower()
                == selected_state.strip().lower()
            ]
            if selected_lga and lga_col:
                lga_matches = subset[
                    subset[lga_col].astype(str).str.strip().str.lower()
                    == selected_lga.strip().lower()
                ]
                if not lga_matches.empty:
                    subset = lga_matches
                    max_distance_km = min(max_distance_km, 45.0)

            if not subset.empty:
                ref_lat = float(pd.to_numeric(subset[lat_col], errors="coerce").dropna().mean())
                ref_lon = float(pd.to_numeric(subset[lon_col], errors="coerce").dropna().mean())
                if not (math.isnan(ref_lat) or math.isnan(ref_lon)):
                    dist = round(haversine_km(gps_lat, gps_lon, ref_lat, ref_lon), 1)
                    if dist > max_distance_km:
                        return {
                            "status": "MISMATCH_FLAGGED",
                            "is_mismatch": True,
                            "distance_km": dist,
                            "message": (
                                f"Location Mismatch Flagged: Device GPS ({gps_lat:.4f}, {gps_lon:.4f}) is ~{dist} km "
                                f"away from {selected_lga or selected_state} ({selected_state})."
                            ),
                        }
                    return {
                        "status": "MATCHED",
                        "is_mismatch": False,
                        "distance_km": dist,
                        "message": f"Location Verified: Device GPS matches {selected_lga or selected_state} (~{dist} km).",
                    }

    clean_state = (selected_state or "").strip()
    state_coords = next(
        (coords for s_name, coords in NIGERIA_STATE_CENTERS.items() if s_name.lower() == clean_state.lower()),
        None,
    )
    if state_coords is None:
        return {
            "status": "UNCHECKED",
            "is_mismatch": False,
            "distance_km": None,
            "message": "Reference coordinates unavailable for automatic mismatch check.",
        }

    dist = round(haversine_km(gps_lat, gps_lon, state_coords[0], state_coords[1]), 1)
    if dist > max_distance_km:
        return {
            "status": "MISMATCH_FLAGGED",
            "is_mismatch": True,
            "distance_km": dist,
            "message": (
                f"Location Mismatch Flagged: Device GPS ({gps_lat:.4f}, {gps_lon:.4f}) is ~{dist} km "
                f"away from {selected_state}."
            ),
        }

    return {
        "status": "MATCHED",
        "is_mismatch": False,
        "distance_km": dist,
        "message": f"Location Verified: Device GPS aligns (~{dist} km) with {selected_lga or selected_state}, {selected_state}.",
    }


def get_target_coordinates(
    selected_state: str,
    selected_lga: str | None = None,
    geo_df: pd.DataFrame | None = None,
) -> tuple[float, float, str]:
    """Resolve coordinates for the chosen State & LGA so the red dot moves dynamically across Nigeria."""
    if geo_df is not None and not geo_df.empty and selected_state:
        cols = {c.lower(): c for c in geo_df.columns}
        state_col = cols.get("state")
        lga_col = cols.get("lga")
        lat_col = cols.get("lat") or cols.get("latitude")
        lon_col = cols.get("lon") or cols.get("lng") or cols.get("longitude")

        if state_col and lat_col and lon_col:
            df_state = geo_df[
                geo_df[state_col].astype(str).str.strip().str.lower()
                == selected_state.strip().lower()
            ]
            if selected_lga and lga_col:
                df_lga = df_state[
                    df_state[lga_col].astype(str).str.strip().str.lower()
                    == selected_lga.strip().lower()
                ]
                if not df_lga.empty:
                    lat = float(pd.to_numeric(df_lga[lat_col], errors="coerce").dropna().mean())
                    lon = float(pd.to_numeric(df_lga[lon_col], errors="coerce").dropna().mean())
                    if not (math.isnan(lat) or math.isnan(lon)):
                        return lat, lon, f"{selected_lga}, {selected_state}"

            if not df_state.empty:
                lat = float(pd.to_numeric(df_state[lat_col], errors="coerce").dropna().mean())
                lon = float(pd.to_numeric(df_state[lon_col], errors="coerce").dropna().mean())
                if not (math.isnan(lat) or math.isnan(lon)):
                    label = f"{selected_lga}, {selected_state}" if selected_lga else selected_state
                    return lat, lon, label

    clean_state = (selected_state or "FCT").strip()
    for state_name, coords in NIGERIA_STATE_CENTERS.items():
        if state_name.lower() == clean_state.lower():
            label = f"{selected_lga}, {state_name}" if selected_lga else state_name
            return coords[0], coords[1], label

    return 9.0765, 7.3986, "FCT (Abuja)"


def render_dynamic_red_dot_map(
    selected_state: str,
    selected_lga: str | None = None,
    geo_df: pd.DataFrame | None = None,
    gps_lat: float | None = None,
    gps_lon: float | None = None,
):
    """Render interactive map with a prominent red dot on the selected State/LGA (plus optional blue dot for device GPS)."""
    target_lat, target_lon, label = get_target_coordinates(
        selected_state=selected_state,
        selected_lga=selected_lga,
        geo_df=geo_df,
    )

    layers = []

    # Red Dot: Selected Incident State / LGA
    incident_df = pd.DataFrame(
        [{"lat": target_lat, "lon": target_lon, "label": f"Incident Target: {label}"}]
    )
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=incident_df,
            get_position="[lon, lat]",
            get_color="[220, 38, 38, 245]",
            get_radius=18000,
            pickable=True,
        )
    )

    # Optional Blue Dot: Live Device GPS if locked
    if gps_lat is not None and gps_lon is not None:
        device_df = pd.DataFrame(
            [{"lat": gps_lat, "lon": gps_lon, "label": "Your Locked Device GPS"}]
        )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=device_df,
                get_position="[lon, lat]",
                get_color="[37, 99, 235, 220]",
                get_radius=12000,
                pickable=True,
            )
        )

    view_state = pdk.ViewState(
        latitude=target_lat,
        longitude=target_lon,
        zoom=7.4 if selected_lga else 6.4,
        pitch=0,
    )

    legend_text = f"🔴 **Incident Pin:** {label} (`{target_lat:.4f}, {target_lon:.4f}`)"
    if gps_lat is not None and gps_lon is not None:
        legend_text += f"  |  🔵 **Device GPS:** `{gps_lat:.4f}, {gps_lon:.4f}`"

    st.caption(legend_text)
    st.pydeck_chart(
        pdk.Deck(
            layers=layers,
            initial_view_state=view_state,
            tooltip={"text": "{label}\nLat: {lat}, Lon: {lon}"},
        ),
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Initialize Session State & Load Data
# ---------------------------------------------------------------------------
if "dispatched_reports" not in st.session_state:
    st.session_state.dispatched_reports = []

geo_df = load_geo_master()
states_list = get_states_list(geo_df)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ Command Navigation")
    access_mode = st.radio(
        "Select Portal View",
        ["Citizen SOS Dispatch", "Responder Command Feed"],
        index=0,
    )
    st.divider()
    nin_result = render_nin_sidebar()
    st.divider()
    st.caption("Emergency Hotlines: **112** (National Toll-Free)")

# ---------------------------------------------------------------------------
# Hero Banner & Live Agency Readiness Strip
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-top-row">
            <div class="live-pill"><span class="pulse-dot"></span> Tactical Dispatch Grid Online</div>
            <div class="coverage-pill">🇳🇬 36 States + FCT Active Coverage</div>
        </div>
        <h1 class="hero-title">Nigeria National Emergency AI Dispatch Portal</h1>
        <p class="hero-subtitle">
            Real-time citizen threat reporting with NIN identity verification, GPS geospatial cross-checking,
            live camera evidence capture, and automated multi-agency routing.
        </p>
    </div>

    <div class="agency-grid">
        <div class="agency-card">
            <div class="agency-label">Security & Tactical</div>
            <div class="agency-name">NPF / DSS / JTF</div>
            <div class="agency-status">● Stand-By Ready</div>
        </div>
        <div class="agency-card amber">
            <div class="agency-label">Highway & Traffic</div>
            <div class="agency-name">FRSC Response</div>
            <div class="agency-status">● Stand-By Ready</div>
        </div>
        <div class="agency-card red">
            <div class="agency-label">Fire & Rescue</div>
            <div class="agency-name">Federal / State Fire</div>
            <div class="agency-status">● Stand-By Ready</div>
        </div>
        <div class="agency-card green">
            <div class="agency-label">Disaster & Medical</div>
            <div class="agency-name">NEMA / SEMA Grid</div>
            <div class="agency-status">● Stand-By Ready</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# View 1: Citizen SOS Dispatch Portal
# ---------------------------------------------------------------------------
if access_mode == "Citizen SOS Dispatch":
    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        # Step 1: Live GPS Lock
        st.markdown(
            """
            <div class="web-card">
                <div class="step-badge">Step 1 • Device Telemetry</div>
                <div class="card-title">Automatic GPS Coordinate Lock</div>
                <p class="card-desc">Tap the button below to lock your device GPS for location verification.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        loc = streamlit_geolocation()
        gps_lat = float(loc["latitude"]) if isinstance(loc, dict) and loc.get("latitude") is not None else None
        gps_lon = float(loc["longitude"]) if isinstance(loc, dict) and loc.get("longitude") is not None else None

        if gps_lat is not None and gps_lon is not None:
            st.success(f"Device GPS Locked: Latitude **{gps_lat:.4f}**, Longitude **{gps_lon:.4f}**")
        else:
            st.info("Click the target button above to lock your live GPS coordinates.")

        # Step 2: Location & Threat Classification
        st.markdown(
            """
            <div class="web-card">
                <div class="step-badge">Step 2 • Incident Location & Category</div>
                <div class="card-title">Select Emergency Location & Threat Type</div>
                <p class="card-desc">Choosing any state or LGA immediately moves the red target dot on the map.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c_state, c_lga = st.columns(2)
        with c_state:
            default_idx = states_list.index("FCT") if "FCT" in states_list else 0
            selected_state = st.selectbox("Declared State", options=states_list, index=default_idx)

        lgas_list = get_lgas_for_state(selected_state, geo_df)
        with c_lga:
            selected_lga = st.selectbox("Declared LGA / Area", options=lgas_list)

        incident_type = st.selectbox(
            "Emergency Category",
            [
                "Armed Robbery / Banditry / Kidnapping",
                "Fire Outbreak / Explosion",
                "Road Crash / Highway Emergency",
                "Flood / Building Collapse / Medical SOS",
                "Other Urgent Security Threat",
            ],
        )

        # Mismatch Audit Feedback
        mismatch_result = check_location_mismatch(
            gps_lat=gps_lat,
            gps_lon=gps_lon,
            selected_state=selected_state,
            selected_lga=selected_lga,
            geo_df=geo_df,
        )
        if mismatch_result["status"] == "MISMATCH_FLAGGED":
            st.warning(mismatch_result["message"])
        elif mismatch_result["status"] == "MATCHED":
            st.success(mismatch_result["message"])
        else:
            st.info(mismatch_result["message"])

        # Step 3: Live Camera Evidence & Situation Description
        st.markdown(
            """
            <div class="web-card">
                <div class="step-badge">Step 3 • Visual Evidence & Situation Brief</div>
                <div class="card-title">Live Camera Capture & Incident Description</div>
                <p class="card-desc">Snap a real-time photo (only when safe) and describe landmarks or suspects.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        incident_photo = st.camera_input(
            "Capture live incident photo",
            help="Provides immediate visual confirmation for security & rescue responders.",
        )

        incident_description = st.text_area(
            "Describe what is happening & exact landmarks",
            placeholder="e.g., Armed robbery in progress near central market junction, red Toyota Camry spotted...",
            height=110,
        )

        routed_agency = route_security_agency(incident_type, incident_description)
        st.info(f"**Auto-Assigned Response Agency:** {routed_agency}")

        if st.button("🚨 DISPATCH EMERGENCY ALERT NOW", type="primary", use_container_width=True):
            if not nin_result.get("is_valid"):
                st.error("Please enter a valid 11-digit NIN in the sidebar before dispatching.")
            elif not incident_description.strip():
                st.error("Please write a short description of what is happening.")
            else:
                report = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "nin": nin_result.get("nin"),
                    "reporter_name": nin_result.get("full_name") or "Unverified Reporter",
                    "nin_verified": nin_result.get("verified"),
                    "nin_photo_url": nin_result.get("photo_url"),
                    "state": selected_state,
                    "lga": selected_lga,
                    "gps_lat": gps_lat,
                    "gps_lon": gps_lon,
                    "location_audit": mismatch_result["status"],
                    "location_audit_msg": mismatch_result["message"],
                    "incident_type": incident_type,
                    "description": incident_description.strip(),
                    "routed_agency": routed_agency,
                    "photo_bytes": incident_photo.getvalue() if incident_photo is not None else None,
                }
                st.session_state.dispatched_reports.insert(0, report)
                st.success(f"Alert transmitted! Routed immediately to **{routed_agency}**.")

    with right_col:
        st.markdown(
            """
            <div class="web-card">
                <div class="step-badge">Live Geospatial Target Map</div>
                <div class="card-title">Dynamic State & LGA Incident Pin</div>
                <p class="card-desc">Red dot dynamically locks onto whichever state and LGA you select across Nigeria.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_dynamic_red_dot_map(
            selected_state=selected_state,
            selected_lga=selected_lga,
            geo_df=geo_df,
            gps_lat=gps_lat,
            gps_lon=gps_lon,
        )

        # Live Dispatch Ticket Preview Card
        st.markdown(
            f"""
            <div class="web-card">
                <div class="step-badge">Live Dispatch Packet Preview</div>
                <div class="card-title">Pre-Transmission Summary</div>
                <p class="card-desc">
                    <strong>Target Area:</strong> {selected_lga}, {selected_state}<br>
                    <strong>Category:</strong> {incident_type}<br>
                    <strong>Reporter NIN:</strong> {nin_result.get('nin') or 'Not Entered'}
                    ({'Verified' if nin_result.get('verified') else 'Unverified / Pending'})<br>
                    <strong>Evidence Photo:</strong> {'Attached ✅' if incident_photo is not None else 'Not Captured Yet'}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# View 2: Responder Command Feed
# ---------------------------------------------------------------------------
else:
    st.markdown(
        """
        <div class="web-card">
            <div class="step-badge">Agency Operations Center</div>
            <div class="card-title">Incoming Citizen Emergency Dispatches</div>
            <p class="card-desc">Live feed showing verified reporter identity, GPS audit status, and captured scene photos.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    reports = st.session_state.dispatched_reports
    if not reports:
        st.info("No incident reports dispatched in this session yet. Switch to Citizen SOS Dispatch to send a test alert.")
    else:
        for idx, item in enumerate(reports, start=1):
            with st.container(border=True):
                st.markdown(f"### 🚨 Dispatch Ticket #{idx} — {item['incident_type']}")
                c1, c2 = st.columns([2, 1])
                with c1:
                    st.markdown(f"**Timestamp:** {item['timestamp']}")
                    st.markdown(f"**Target Location:** {item['lga']}, {item['state']}")
                    st.markdown(f"**Assigned Agency:** {item['routed_agency']}")
                    st.markdown(
                        f"**Reporter:** {item['reporter_name']} (`{item['nin']}`) — "
                        f"{'✅ Verified' if item['nin_verified'] else '⚠️ Unverified Flag'}"
                    )
                    st.markdown(f"**Geospatial Audit:** {item['location_audit_msg']}")
                    st.markdown(f"**Situation Details:** {item['description']}")
                with c2:
                    if item.get("photo_bytes"):
                        st.image(item["photo_bytes"], caption="Live Scene Evidence", use_container_width=True)
                    elif item.get("nin_photo_url"):
                        st.image(item["nin_photo_url"], caption="Reporter Profile Photo", width=130)