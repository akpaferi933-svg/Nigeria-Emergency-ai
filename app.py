import math
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from streamlit_geolocation import streamlit_geolocation

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Nigeria National Emergency AI Dispatch Portal",
    page_icon="🚨",
    layout="wide",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(90deg, #0f172a 0%, #1e3a8a 100%);
            padding: 1.2rem 1.5rem;
            border-radius: 10px;
            color: white;
            margin-bottom: 1rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.65rem;
            color: white;
        }
        .main-header p {
            margin: 0.25rem 0 0 0;
            color: #cbd5e1;
            font-size: 0.92rem;
        }
        .status-box {
            padding: 0.75rem 1rem;
            border-radius: 8px;
            margin: 0.5rem 0;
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
    "Akwa Ibom": ["Uyo", "Eket", "Ikot Ekpene", "Oron", "Eket"],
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

# Sample/demo records for testing UI & photo verification flow before connecting a live API.
# Replace or supplement with a live API call (using st.secrets["NIN_API_KEY"]) in production.
DEMO_NIN_RECORDS = {
    "11122233344": {
        "full_name": "Amina Usman",
        "status": "VERIFIED (DEMO)",
        "photo_url": "https://api.dicebear.com/9.x/initials/svg?seed=Amina%20Usman&backgroundColor=1e3a8a",
    },
    "55566677788": {
        "full_name": "Chinedu Okafor",
        "status": "VERIFIED (DEMO)",
        "photo_url": "https://api.dicebear.com/9.x/initials/svg?seed=Chinedu%20Okafor&backgroundColor=0f766e",
    },
}


# ---------------------------------------------------------------------------
# Data Loaders & Helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_geo_master() -> pd.DataFrame | None:
    """Load geo_master.csv if present in the working directory."""
    geo_path = Path("geo_master.csv")
    if geo_path.exists():
        try:
            return pd.read_csv(geo_path)
        except Exception:
            return None
    return None


def get_states_list(geo_df: pd.DataFrame | None) -> list[str]:
    """Return sorted list of states from geo_master.csv or fallback dictionary."""
    if geo_df is not None and not geo_df.empty:
        cols = {c.lower(): c for c in geo_df.columns}
        state_col = cols.get("state")
        if state_col:
            states = sorted(
                {
                    str(s).strip()
                    for s in geo_df[state_col].dropna().unique()
                    if str(s).strip()
                }
            )
            if states:
                return states
    return sorted(NIGERIA_STATE_CENTERS.keys())


def get_lgas_for_state(state_name: str, geo_df: pd.DataFrame | None) -> list[str]:
    """Return LGAs for a given state from geo_master.csv or fallback list."""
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
                {
                    str(x).strip()
                    for x in matches[lga_col].dropna().unique()
                    if str(x).strip()
                }
            )
            if lgas:
                return lgas
    return DEFAULT_LGAS.get(state_name, ["Central / Headquarters LGA"])


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in kilometers between two GPS points."""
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
    """Route incident to the appropriate Nigerian emergency/security agency."""
    text = f"{incident_type} {description}".lower()
    if any(k in text for k in ["fire", "burning", "blaze", "smoke", "explosion", "gas"]):
        return "Federal / State Fire Service & NEMA"
    if any(k in text for k in ["accident", "crash", "collision", "highway", "road block"]):
        return "Federal Road Safety Corps (FRSC) & Nigeria Police Force"
    if any(k in text for k in ["bandit", "kidnap", "robbery", "armed", "attack", "terror", "gun"]):
        return "Nigeria Police Force (NPF), DSS & Joint Task Force (JTF)"
    if any(k in text for k in ["flood", "collapse", "building", "disaster", "displacement"]):
        return "NEMA / SEMA Emergency Response Team"
    return "Nigeria Police Force (NPF) & Emergency Control Center"


# ---------------------------------------------------------------------------
# 1. NIN Verification + Identity Photo Preview
# ---------------------------------------------------------------------------
def verify_nin(nin_value: str, use_live_api: bool = False) -> dict:
    """Validate 11-digit NIN format and look up identity + photo."""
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

    # Live API hook (configure NIN_API_URL and NIN_API_KEY in .streamlit/secrets.toml)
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
            "message": f"Identity matched: {record['full_name']} ({record['status']})",
        }

    return {
        "nin": cleaned,
        "is_valid": True,
        "verified": False,
        "full_name": None,
        "photo_url": None,
        "message": "Unverified NIN: Not found in verified registry. Flagged for security review.",
    }


def render_nin_verification_section() -> dict:
    """Render NIN input, verification check, and identity photo preview."""
    st.subheader("National Identity Number (NIN) Verification")

    nin_input = st.text_input(
        "Enter 11-digit NIN",
        max_chars=11,
        placeholder="e.g., 11122233344",
        help="Try sample test NINs like 11122233344 or 55566677788 in demo mode.",
    )

    result = verify_nin(nin_input, use_live_api=False)

    if not nin_input.strip():
        st.info("Enter an 11-digit NIN to verify reporter identity.")
        return result

    if not result["is_valid"]:
        st.error(result["message"])
    elif result["verified"]:
        st.success(result["message"])
        col_img, col_info = st.columns([1, 3])
        with col_img:
            if result["photo_url"]:
                st.image(result["photo_url"], caption="Registered Profile Photo", width=120)
        with col_info:
            st.markdown(f"**Verified Name:** {result['full_name']}")
            st.markdown("**Verification Flag:** Passed")
    else:
        st.warning(result["message"])

    return result


# ---------------------------------------------------------------------------
# 2. GPS Capture & Location Mismatch Check
# ---------------------------------------------------------------------------
def render_gps_capture_section() -> tuple[float | None, float | None]:
    """Capture live GPS coordinates using streamlit_geolocation."""
    st.subheader("1. Automatic Device Location Capture")
    st.caption("Capture your current GPS location to cross-reference with your declared emergency location.")

    loc = streamlit_geolocation()
    lat = loc.get("latitude") if isinstance(loc, dict) else None
    lon = loc.get("longitude") if isinstance(loc, dict) else None

    if lat is not None and lon is not None:
        st.success(f"Device GPS Locked: Latitude: {float(lat):.4f}, Longitude: {float(lon):.4f}")
        return float(lat), float(lon)

    st.info("Click the location button above to lock your current device GPS position.")
    return None, None


def check_location_mismatch(
    gps_lat: float | None,
    gps_lon: float | None,
    selected_state: str,
    selected_lga: str | None,
    geo_df: pd.DataFrame | None = None,
    max_distance_km: float = 85.0,
) -> dict:
    """Compare locked device GPS against selected State/LGA."""
    if gps_lat is None or gps_lon is None:
        return {
            "status": "NO_GPS",
            "is_mismatch": False,
            "distance_km": None,
            "message": "GPS not locked yet—unable to cross-check physical location.",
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
                                f"Location Mismatch Flagged: GPS ({gps_lat:.4f}, {gps_lon:.4f}) is ~{dist} km "
                                f"from {selected_lga or selected_state} ({selected_state})."
                            ),
                        }
                    return {
                        "status": "MATCHED",
                        "is_mismatch": False,
                        "distance_km": dist,
                        "message": f"Location Verified: GPS aligns (~{dist} km) with {selected_lga or selected_state}.",
                    }

    # Fallback to built-in state center coordinates
    clean_state = (selected_state or "").strip()
    state_coords = None
    for s_name, coords in NIGERIA_STATE_CENTERS.items():
        if s_name.lower() == clean_state.lower():
            state_coords = coords
            break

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
                f"Location Mismatch Flagged: GPS ({gps_lat:.4f}, {gps_lon:.4f}) is ~{dist} km "
                f"from {selected_state}."
            ),
        }

    return {
        "status": "MATCHED",
        "is_mismatch": False,
        "distance_km": dist,
        "message": f"Location Verified: GPS aligns (~{dist} km) with {selected_lga or selected_state}, {selected_state}.",
    }


# ---------------------------------------------------------------------------
# 3. Dynamic Red Dot Map Across All 36 States + FCT
# ---------------------------------------------------------------------------
def get_target_coordinates(
    selected_state: str,
    selected_lga: str | None = None,
    geo_df: pd.DataFrame | None = None,
    incident_lat: float | None = None,
    incident_lon: float | None = None,
) -> tuple[float, float, str]:
    """Resolve (lat, lon, label) for the selected State/LGA or exact incident coordinates."""
    if incident_lat is not None and incident_lon is not None:
        return (
            float(incident_lat),
            float(incident_lon),
            f"Incident Spot ({selected_lga or selected_state}, {selected_state})",
        )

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
    incident_lat: float | None = None,
    incident_lon: float | None = None,
):
    """Render a map with a red dot positioned on the selected State/LGA or incident spot."""
    lat, lon, label = get_target_coordinates(
        selected_state=selected_state,
        selected_lga=selected_lga,
        geo_df=geo_df,
        incident_lat=incident_lat,
        incident_lon=incident_lon,
    )

    dot_df = pd.DataFrame([{"lat": lat, "lon": lon, "label": label}])

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=dot_df,
        get_position="[lon, lat]",
        get_color="[220, 38, 38, 240]",
        get_radius=18000,
        pickable=True,
    )

    view_state = pdk.ViewState(
        latitude=lat,
        longitude=lon,
        zoom=7.5 if (selected_lga or incident_lat is not None) else 6.5,
        pitch=0,
    )

    st.caption(f"Red Dot Target: **{label}** (`{lat:.4f}, {lon:.4f}`)")
    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=view_state,
            tooltip={"text": "{label}\nLat: {lat}, Lon: {lon}"},
        ),
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# 4. Live Camera Capture & Incident Description
# ---------------------------------------------------------------------------
def render_evidence_and_description_section() -> tuple[object, str]:
    """Capture live photo via device camera and collect incident details."""
    st.subheader("3. Live Incident Photo & Description")

    incident_photo = st.camera_input(
        "Snap live photo of the incident (only when safe to do so)",
        help="Captures real-time visual evidence such as fire, robbery/banditry, or road incident.",
    )

    incident_description = st.text_area(
        "Describe what is happening and exact landmarks",
        placeholder="e.g., Fire outbreak near main market junction, two shops affected, urgent fire service needed...",
        height=110,
    )

    return incident_photo, incident_description


# ---------------------------------------------------------------------------
# Main Application Layout
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>Nigeria National Emergency AI Dispatch Portal</h1>
        <p>Integrated Identity Check, GPS Cross-Verification, Live Visual Evidence & Multi-Agency Routing</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "dispatched_reports" not in st.session_state:
    st.session_state.dispatched_reports = []

geo_df = load_geo_master()
states_list = get_states_list(geo_df)

with st.sidebar:
    st.header("Reporter & Portal Controls")
    access_mode = st.radio(
        "Access Mode",
        ["Citizen Dispatch Portal", "Responder Command Feed"],
        index=0,
    )
    st.divider()
    nin_result = render_nin_verification_section()

if access_mode == "Citizen Dispatch Portal":
    gps_lat, gps_lon = render_gps_capture_section()

    st.divider()
    st.subheader("2. Emergency Incident Reporting Form")

    col_state, col_lga, col_type = st.columns(3)
    with col_state:
        default_state_idx = states_list.index("FCT") if "FCT" in states_list else 0
        selected_state = st.selectbox(
            "Declared Emergency State",
            options=states_list,
            index=default_state_idx,
        )

    lgas_list = get_lgas_for_state(selected_state, geo_df)
    with col_lga:
        selected_lga = st.selectbox("Declared LGA / Area", options=lgas_list)

    with col_type:
        incident_type = st.selectbox(
            "Emergency Category",
            [
                "Security / Robbery / Banditry",
                "Fire Outbreak",
                "Road Accident / Traffic Emergency",
                "Medical / Disaster / Flood",
                "Other Urgent Emergency",
            ],
        )

    # Dynamic Red Dot Map updates immediately when State or LGA changes
    render_dynamic_red_dot_map(
        selected_state=selected_state,
        selected_lga=selected_lga,
        geo_df=geo_df,
        incident_lat=gps_lat,
        incident_lon=gps_lon,
    )

    # Location Mismatch Audit Check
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

    st.divider()
    incident_photo, incident_description = render_evidence_and_description_section()

    routed_agency = route_security_agency(incident_type, incident_description)
    st.info(f"**Routed Security / Emergency Agency:** {routed_agency}")

    if st.button("Dispatch Emergency Report", type="primary", use_container_width=True):
        if not nin_result.get("is_valid"):
            st.error("Please enter a valid 11-digit NIN before dispatching.")
        elif not incident_description.strip():
            st.error("Please provide a brief description of what is happening.")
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
            st.success(f"Emergency report logged and routed to **{routed_agency}**.")

else:
    st.subheader("Responder Command Feed")
    reports = st.session_state.dispatched_reports
    if not reports:
        st.info("No incident reports dispatched in this session yet.")
    else:
        for idx, item in enumerate(reports, start=1):
            with st.container(border=True):
                st.markdown(f"### Report #{idx} — {item['incident_type']} ({item['timestamp']})")
                c1, c2 = st.columns([2, 1])
                with c1:
                    st.markdown(f"**Location:** {item['lga']}, {item['state']}")
                    st.markdown(f"**Routed Agency:** {item['routed_agency']}")
                    st.markdown(f"**Reporter:** {item['reporter_name']} (`{item['nin']}`)")
                    st.markdown(
                        f"**NIN Status:** {'Verified' if item['nin_verified'] else 'Flagged / Unverified'}"
                    )
                    st.markdown(f"**Location Audit:** {item['location_audit_msg']}")
                    st.markdown(f"**Description:** {item['description']}")
                with c2:
                    if item.get("photo_bytes"):
                        st.image(item["photo_bytes"], caption="Captured Incident Photo", use_container_width=True)
                    elif item.get("nin_photo_url"):
                        st.image(item["nin_photo_url"], caption="Reporter Profile", width=130)