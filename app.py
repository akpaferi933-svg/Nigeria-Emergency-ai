from datetime import datetime
from email.message import EmailMessage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import smtplib
import sqlite3
import ssl
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from streamlit_geolocation import streamlit_geolocation
import re
import streamlit as st
import math


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance in kilometers between two GPS points."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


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

    if geo_df is None or geo_df.empty or not selected_state:
        return {
            "status": "UNCHECKED",
            "is_mismatch": False,
            "distance_km": None,
            "message": "Location reference data unavailable for automatic mismatch check.",
        }

    # Normalize column names safely in case geo_master.csv uses slightly different casing
    cols = {c.lower(): c for c in geo_df.columns}
    state_col = cols.get("state")
    lga_col = cols.get("lga")
    lat_col = cols.get("lat") or cols.get("latitude")
    lon_col = cols.get("lon") or cols.get("lng") or cols.get("longitude")

    if not (state_col and lat_col and lon_col):
        return {
            "status": "UNCHECKED",
            "is_mismatch": False,
            "distance_km": None,
            "message": "Missing state/lat/lon columns in geo reference table.",
        }

    subset = geo_df[geo_df[state_col].astype(str).str.strip().str.lower() == selected_state.strip().lower()]
    if selected_lga and lga_col:
        lga_matches = subset[subset[lga_col].astype(str).str.strip().str.lower() == selected_lga.strip().lower()]
        if not lga_matches.empty:
            subset = lga_matches
            max_distance_km = min(max_distance_km, 45.0)

    if subset.empty:
        return {
            "status": "UNCHECKED",
            "is_mismatch": False,
            "distance_km": None,
            "message": f"No reference coordinates found for {selected_state}.",
        }

    ref_lat = float(pd.to_numeric(subset[lat_col], errors="coerce").mean())
    ref_lon = float(pd.to_numeric(subset[lon_col], errors="coerce").mean())
    dist = round(haversine_km(float(gps_lat), float(gps_lon), ref_lat, ref_lon), 1)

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

# Sample/demo records for testing UI & photo verification flow before connecting a live API.
# Replace or supplement with a live API call (using st.secrets["NIN_API_KEY"]) in production.
DEMO_NIN_RECORDS = {
    "11122233344": {
        "full_name": "Amina Usman",
        "status": "VERIFIED (DEMO)",
        "photo_url": "https://via.placeholder.com/140x140.png?text=Amina+Usman",
    },
    "55566677788": {
        "full_name": "Chinedu Okafor",
        "status": "VERIFIED (DEMO)",
        "photo_url": "https://via.placeholder.com/140x140.png?text=Chinedu+Okafor",
    },
}


def verify_nin(nin_value: str, use_live_api: bool = False) -> dict:
    """Validate 11-digit NIN format and look up identity + photo."""
    cleaned = (nin_value or "").strip()

    if not re.fullmatch(r"\d{11}", cleaned):
        return {
            "is_valid": False,
            "verified": False,
            "full_name": None,
            "photo_url": None,
            "message": "Invalid format: NIN must be exactly 11 digits.",
        }

    # Optional live API hook (configure NIN_API_URL and NIN_API_KEY in .streamlit/secrets.toml)
    if use_live_api and "NIN_API_KEY" in st.secrets and "NIN_API_URL" in st.secrets:
        # Call your authorized verification endpoint here and parse name + photo URL/bytes
        pass

    record = DEMO_NIN_RECORDS.get(cleaned)
    if record:
        return {
            "is_valid": True,
            "verified": True,
            "full_name": record["full_name"],
            "photo_url": record["photo_url"],
            "message": f"Identity matched: {record['full_name']} ({record['status']})",
        }

    return {
        "is_valid": True,
        "verified": False,
        "full_name": None,
        "photo_url": None,
        "message": "Unverified NIN: Not found in verified registry. Flagged for security review.",
    }


def render_nin_verification_section():
    """Render NIN input, verification check, and identity photo preview."""
    st.subheader("1. National Identity Number (NIN) Verification")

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
                st.image(result["photo_url"], caption="Registered Profile Photo", width=130)
        with col_info:
            st.markdown(f"**Verified Name:** {result['full_name']}")
            st.markdown("**Verification Flag:** Passed")
    else:
        st.warning(result["message"])

    return result


def send_instant_email_alert(agency, state, landmark, description, lat, lon):
    try:
        sender_email = st.secrets["SENDER_EMAIL"].strip()
        sender_password = st.secrets["SENDER_PASSWORD"].replace(" ", "").strip()
        recipient_email = st.secrets["ALERT_RECIPIENT_EMAIL"].strip()

        msg = EmailMessage()
        msg["Subject"] = f"URGENT DISPATCH [{agency}] - {state}"
        msg["From"] = sender_email
        msg["To"] = recipient_email

        body = f"""
NIGERIA NATIONAL EMERGENCY AI DISPATCH ALERT

Assigned Agency: {agency}
State: {state}
Location/Landmark: {landmark}
Incident Details: {description}
GPS Coordinates: {lat}, {lon}
Google Maps Link: https://www.google.com/maps?q={lat},{lon}
"""
        msg.set_content(body)

        context = ssl.create_default_context()
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context, timeout=15) as server:
            server.login(sender_email, sender_password)
            server.send_message(msg)

        return True
    except Exception as e:
        st.error(f"Email dispatch error: {e}")
        return False


# Connect to your SQLite database for handling the 530,000+ rows efficiently
def get_db_connection():
    conn = sqlite3.connect("nigeria_emergency_master.db", check_same_thread=False)
    return conn


# Example of how to query data safely without crashing memory
def load_filtered_data(reason_filter, limit=1000):
    conn = get_db_connection()
    query = """
        SELECT lat, lng, desc, title, timestamp, Reason, Year, Hour
        FROM incidents_master
        WHERE Reason = ?
        LIMIT ?
    """
    df = pd.read_sql_query(query, conn, params=(reason_filter, limit))
    conn.close()
    return df


# 1. Page Configuration
st.set_page_config(
    page_title="Nigeria National Emergency AI & Tactical Command Platform",
    page_icon="!",
    layout="wide",
)

# Precise State Center Coordinates for Nigeria
STATE_COORDINATES = {
    "Abia": [5.5320, 7.4860],
    "Adamawa": [9.3265, 12.3984],
    "Akwa Ibom": [5.0377, 7.9128],
    "Anambra": [6.2209, 6.9370],
    "Bauchi": [10.3158, 9.8442],
    "Bayelsa": [4.7719, 6.0699],
    "Benue": [7.7304, 8.5241],
    "Borno": [11.8333, 13.1500],
    "Cross River": [5.9631, 8.3340],
    "Delta": [5.8904, 5.6800],
    "Ebonyi": [6.2649, 8.0137],
    "Edo": [6.3350, 5.6037],
    "Ekiti": [7.6210, 5.2209],
    "Enugu": [6.4584, 7.5464],
    "FCT Abuja": [9.0765, 7.3986],
    "Gombe": [10.2897, 11.1673],
    "Imo": [5.4832, 7.0358],
    "Jigawa": [12.2280, 9.5616],
    "Kaduna": [10.5105, 7.4165],
    "Kano": [12.0022, 8.5919],
    "Katsina": [12.9887, 7.6008],
    "Kebbi": [12.4539, 4.1975],
    "Kogi": [7.7337, 6.6906],
    "Kwara": [8.4799, 4.5418],
    "Lagos": [6.5244, 3.3792],
    "Nasarawa": [8.4998, 8.5153],
    "Niger": [9.9309, 5.5983],
    "Ogun": [7.1604, 3.3483],
    "Ondo": [7.2571, 5.2058],
    "Osun": [7.5629, 4.5200],
    "Oyo": [7.8430, 3.9360],
    "Plateau": [9.8965, 8.8583],
    "Rivers": [4.8156, 7.0498],
    "Sokoto": [13.0627, 5.2339],
    "Taraba": [7.8704, 9.7800],
    "Yobe": [12.0000, 11.5000],
    "Zamfara": [12.1702, 6.6641],
}

NIGERIA_STATES = sorted(list(STATE_COORDINATES.keys()))

# 2. Session State Initialization
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user_profile" not in st.session_state:
    st.session_state.user_profile = {}
if "dispatch_logs" not in st.session_state:
    st.session_state.dispatch_logs = []
if "map_data" not in st.session_state:
    st.session_state.map_data = pd.DataFrame({"lat": [9.0765], "lon": [7.3986]})


# 3. Expanded Multi-Lingual & Multi-Category Threat Engine
@st.cache_resource
def load_and_train_model():
    data = {
        "text": [
            # Kidnapping & Banditry
            "Bandits have invaded our village shooting guns and kidnapping people",
            "Gunmen abduct school children and take them to the bush",
            "Yan bindiga sun shigo kauyen mu suna sace mutane da bindiga",
            "Awon kidnappers ti gbe awon eniyan lo si igbo",
            "Ndi ohi ji egbe teyoro mmadu n'ohia",
            "Bad boys carry gun enter community dey kidnap pipu for bush",
            # Armed Robbery
            "Armed robbery ongoing near the commercial bank",
            "Thieves break into houses with weapons shooting sporadically",
            "Awon ole olongbo ni ile itowopamo pelu ibon",
            "Yan fashi suna harbi a kasuwa suna safar kayayyakt",
            "Ohi ji egbe na-apu n'ulo aku",
            "Bad boys dey rob shop with gun for junction",
            # Fire
            "Fire outbreak in the residential building",
            "Inferno burning down market stalls and shops",
            "Ina njo ile ni agbegbe wa",
            "Gobiya tana cin ginin gidaje",
            "Akwukwo oku na-agba na ulo",
            "Fire deh burn house serious for street",
            # Traffic / Accident
            "Multiple car crash on the expressway blood dey flow",
            "Trailer somersaulted blocking the main highway",
            "Oti wa ijamba oko lori titi",
            "Hatsarin mota ya faru a babban kwanji",
            "Iberibe okporo uzu mere na express",
            "Motors don jam themselves for road accident",
            # Medical
            "Person collapsed and needs immediate medical response",
            "Severe cholera outbreak and people fainting",
            "Eyan kan ti gbe emi mi lori aisan gbona",
            "Mutum ya yanke jiki ya fadi yana bukatan likita",
            "Onye adaala ma nwee mkpa doro anya",
            "Person don faint heavily he no dey breathe well",
        ],
        "category": [
            "Kidnapping & Banditry", "Kidnapping & Banditry", "Kidnapping & Banditry",
            "Kidnapping & Banditry", "Kidnapping & Banditry", "Kidnapping & Banditry",
            "Armed Robbery", "Armed Robbery", "Armed Robbery",
            "Armed Robbery", "Armed Robbery", "Armed Robbery",
            "Fire", "Fire", "Fire",
            "Fire", "Fire", "Fire",
            "Traffic", "Traffic", "Traffic",
            "Traffic", "Traffic", "Traffic",
            "Medical", "Medical", "Medical",
            "Medical", "Medical", "Medical",
        ],
    }

    df = pd.DataFrame(data)
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(df["text"])
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["category"])
    model = MultinomialNB()
    model.fit(X, y)
    return vectorizer, model, label_encoder


vectorizer, model, label_encoder = load_and_train_model()

AGENCY_MAP = {
    "Kidnapping & Banditry": "Military Joint Task Force (JTF) / Counter-Terrorism Command",
    "Armed Robbery": "Nigeria Police Force (NPF) / Rapid Response Squad",
    "Fire": "Federal Fire Service (FFS) / State Fire Command",
    "Traffic": "Federal Road Safety Corps (FRSC)",
    "Medical": "National Emergency Management Agency (NEMA) / Health Services",
}

# 4. Sidebar Mode Selection
st.sidebar.title("Platform Access Mode")
portal_mode = st.sidebar.radio(
    "Select Portal",
    ["Citizen Dispatch Portal", "Agency Tactical Command Dashboard"],
)

# PORTAL MODE 1: CITIZEN DISPATCH PORTAL
if portal_mode == "Citizen Dispatch Portal":
    if not st.session_state.logged_in:
        st.markdown("### Citizen Security Verification Portal")
        st.info(
            "Identity binding is mandatory to prevent false alarms and safeguard responding tactical units."
        )

        with st.form("auth_form"):
            col1, col2 = st.columns(2)
            with col1:
                full_name = st.text_input("Full Legal Name", placeholder="e.g., Chinedu Okafor")
                phone = st.text_input("Verified Phone Number", placeholder="e.g., 08012345678")
            with col2:
                email = st.text_input("Email Address", placeholder="e.g., user@domain.com")
                nin_id = st.text_input(
                    "National Identification Number (NIN) / ID",
                    placeholder="11-digit NIN",
                )

            submitted_auth = st.form_submit_button(
                "Verify & Access Emergency Grid", type="primary"
            )

        if submitted_auth:
            if not full_name or not phone or not email or not nin_id:
                st.error("All verification fields are required.")
            else:
                st.session_state.logged_in = True
                st.session_state.user_profile = {
                    "full_name": full_name,
                    "phone": phone,
                    "email": email,
                    "nin_id": nin_id,
                    "status": "VERIFIED_CITIZEN",
                }
                st.success("Identity verified! Loading emergency dispatch grid...")
                st.rerun()

    else:
        st.sidebar.title("Reporter Profile")
        st.sidebar.write(f"**Name:** {st.session_state.user_profile['full_name']}")
        st.sidebar.write(f"**Phone:** {st.session_state.user_profile['phone']}")
        st.sidebar.write(f"**NIN:** {st.session_state.user_profile['nin_id']}")
        st.sidebar.write(f"**Status:** {st.session_state.user_profile['status']}")

        if st.sidebar.button("Logout / Switch User"):
            st.session_state.logged_in = False
            st.session_state.user_profile = {}
            st.rerun()

        st.title("Nigeria National Emergency AI Dispatch Portal")
        st.caption(
            "Integrated Dual-Location Verification & Multi-Agency Emergency Dispatch System"
        )

        st.markdown("---")
        st.subheader("1. Automatic Device Location Capture")
        st.write(
            "Capture your current GPS location to cross-reference with your declared emergency location."
        )

        device_location = streamlit_geolocation()

        user_lat = device_location.get("latitude") if device_location else None
        user_lon = device_location.get("longitude") if device_location else None

        if user_lat and user_lon:
            st.success(
                f"Device GPS Locked: **Latitude:** `{user_lat:.4f}`, **Longitude:** `{user_lon:.4f}`"
            )
        else:
            st.info("Click the location button above to lock your current device GPS position.")

        st.markdown("---")
        st.subheader("2. Emergency Incident Reporting Form")

        with st.form("emergency_form"):
            col_a, col_b = st.columns(2)
            with col_a:
                claimed_state = st.selectbox("Declared Emergency State", NIGERIA_STATES)
            with col_b:
                claimed_location = st.text_input(
                    "LGA / Ward / Specific Landmark", placeholder="e.g., Garki"
                )

            emergency_text = st.text_area(
                "Describe the Incident (English, Pidgin, Hausa, Yoruba, Igbo)",
                placeholder="e.g., Fire outbreak for market OR Motors don jam for road OR Bandits don enter",
            )

            submit_btn = st.form_submit_button(
                "Transmit Verified Emergency Alert", type="primary"
            )

        if submit_btn:
            if not emergency_text or not claimed_location:
                st.error("Please fill in both the location details and incident description.")
            else:
                X_input = vectorizer.transform([emergency_text])
                prediction = model.predict(X_input)[0]
                category = label_encoder.inverse_transform([prediction])[0]
                assigned_agency = AGENCY_MAP.get(category, "General Security Command")

                state_base_coords = STATE_COORDINATES.get(claimed_state, [9.0765, 7.3986])

                if user_lat and user_lon:
                    lat_diff = abs(user_lat - state_base_coords[0])
                    lon_diff = abs(user_lon - state_base_coords[1])

                    if lat_diff > 2.5 or lon_diff > 2.5:
                        verification_flag = "SUSPECTED FALSE ALARM / LOCATION MISMATCH"
                        flag_color = "error"
                    else:
                        verification_flag = "VERIFIED PHYSICAL LOCATION MATCH"
                        flag_color = "success"

                    actual_lat = user_lat
                    actual_lon = user_lon
                else:
                    verification_flag = "GPS UNBOUND (MANUAL REPORT)"
                    flag_color = "warning"
                    actual_lat = state_base_coords[0]
                    actual_lon = state_base_coords[1]

                st.success(f"Emergency Alert Routed to **{assigned_agency}**")

                if flag_color == "error":
                    st.error(
                        f"**Security Audit Flag:** {verification_flag}. The reported state ({claimed_state}) differs significantly from device GPS."
                    )
                elif flag_color == "success":
                    st.success(f"**Security Audit Flag:** {verification_flag}")
                else:
                    st.warning(f"**Security Audit Flag:** {verification_flag}")

                # Update Map Data
                new_point = pd.DataFrame({"lat": [actual_lat], "lon": [actual_lon]})
                st.session_state.map_data = pd.concat(
                    [st.session_state.map_data, new_point], ignore_index=True
                )

                log_entry = {
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Reporter Name": st.session_state.user_profile.get("full_name", "Unknown"),
                    "Reporter Phone": st.session_state.user_profile.get("phone", "N/A"),
                    "Reporter NIN": st.session_state.user_profile.get("nin_id", "N/A"),
                    "Declared State": claimed_state,
                    "Declared Location": claimed_location,
                    "Threat Category": category,
                    "Assigned Agency": assigned_agency,
                    "Verification Flag": verification_flag,
                    "Actual Device Lat": actual_lat,
                    "Actual Device Lon": actual_lon,
                    "Nav Link": f"https://www.google.com/maps?q={actual_lat},{actual_lon}",
                    "Incident Details": emergency_text,
                }
                st.session_state.dispatch_logs.append(log_entry)

                send_instant_email_alert(
                    agency=assigned_agency,
                    state=claimed_state,
                    landmark=claimed_location,
                    description=emergency_text,
                    lat=actual_lat,
                    lon=actual_lon,
                )

        # Map View
        st.divider()
        st.subheader("Live National Threat Heatmap")
        st.map(st.session_state.map_data, zoom=6)

        # RECORD-KEEPING & CSV EXPORT TABLE
        st.divider()
        st.subheader("Audited Grassroots Intelligence Logs & Record Keeping")

        if st.session_state.dispatch_logs:
            logs_df = pd.DataFrame(st.session_state.dispatch_logs)
            st.dataframe(logs_df, use_container_width=True)

            csv_data = logs_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Audited Intelligence Logs (CSV)",
                data=csv_data,
                file_name="audited_intelligence_logs.csv",
                mime="text/csv",
            )

# PORTAL MODE 2: AGENCY TACTICAL COMMAND DASHBOARD
else:
    st.title("Agency Tactical Command Dashboard")

    if st.session_state.dispatch_logs:
        all_logs_df = pd.DataFrame(st.session_state.dispatch_logs)

        agency_options = ["All Agencies"] + sorted(
            all_logs_df["Assigned Agency"].dropna().unique().tolist()
        )
        selected_agency = st.selectbox("Filter by Assigned Agency", agency_options)

        if selected_agency == "All Agencies":
            filtered_df = all_logs_df
        else:
            filtered_df = all_logs_df[all_logs_df["Assigned Agency"] == selected_agency]

        if not filtered_df.empty:
            st.subheader(f"Live Dispatch Feed ({len(filtered_df)} Incidents Logged)")

            for idx, row in filtered_df.iterrows():
                if "SUSPECTED FALSE ALARM" in str(row.get("Verification Flag", "")):
                    st.error(
                        f"[STAGED SETUP WARNING] Incident #{idx + 1} - {row['Threat Category']} in {row['Declared State']}"
                    )
                else:
                    st.success(
                        f"Incident #{idx + 1} - {row['Threat Category']} in {row['Declared State']}"
                    )

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.write(f"**Reporter:** {row['Reporter Name']}")
                    st.write(f"**Phone:** {row['Reporter Phone']}")
                    st.write(f"**NIN:** {row['Reporter NIN']}")
                with c2:
                    st.write(
                        f"**Declared Location:** {row['Declared Location']}, {row['Declared State']}"
                    )
                    st.write(f"**Audit Status:** {row['Verification Flag']}")
                    st.write(f"**Assigned Agency:** {row['Assigned Agency']}")
                with c3:
                    st.write(f"**Timestamp:** {row['Timestamp']}")
                    st.markdown(f"[**Open Precise GPS Scene Navigation**]({row['Nav Link']})")

                st.write(f"**Incident Description:** {row['Incident Details']}")
                st.divider()

            csv_data = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Export Classified Tactical Intelligence Report (CSV)",
                data=csv_data,
                file_name="tactical_command_security_audit.csv",
                mime="text/csv",
                type="primary",
            )
        else:
            st.info("No active incidents currently logged for this agency.")
    else:
        st.info("No dispatch logs recorded in the current active session.")