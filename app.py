"""
AquaGuard - AI-Powered Water Safety Platform (UN SDG 6)
Streamlit multi-page application.

Run with:
    streamlit run app.py
"""

from datetime import date
from pathlib import Path

import folium
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from src.advice import generate_advice
from src.chatbot import get_chatbot_response
from src.database import add_report, get_all_reports, init_db

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AquaGuard | AI Water Safety Platform",
    page_icon="💧",
    layout="wide",
)

# Subtle, consistent ocean-blue / teal styling across pages
st.markdown(
    """
    <style>
    .stMetric {
        background-color: rgba(14, 116, 144, 0.06);
        border: 1px solid rgba(14, 116, 144, 0.18);
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"

# Minimum model probability required to classify water as Safe
SAFE_PROBABILITY_THRESHOLD = 0.60

# BIS IS 10500 / WHO drinking water permissible limits
# Each tuple: (min_allowed, max_allowed, unit, guideline_label)
WATER_LIMITS = {
    "ph": (6.5, 8.5, "", "6.5 - 8.5 (BIS/WHO)"),
    "Hardness": (0.0, 600.0, "mg/L", "<= 600 mg/L (BIS permissible)"),
    "Solids": (0.0, 2000.0, "mg/L", "<= 2000 mg/L (BIS permissible)"),
    "Chloramines": (0.0, 5.0, "mg/L", "<= 5.0 mg/L (WHO/BIS permissible)"),
    "Sulfate": (0.0, 400.0, "mg/L", "<= 400 mg/L (BIS permissible)"),
    "Conductivity": (0.0, 1500.0, "uS/cm", "<= 1500 uS/cm (Guideline)"),
    "Organic_carbon": (0.0, 15.0, "mg/L", "<= 15.0 mg/L (Guideline)"),
    "Trihalomethanes": (0.0, 80.0, "ug/L", "<= 80 ug/L (WHO/EPA)"),
    "Turbidity": (0.0, 5.0, "NTU", "<= 5.0 NTU (BIS/WHO permissible)"),
}

# Preset samples based on data/water_potability.csv
# Safe sample: based on dataset row 2037 (Potability=1) with Solids set to 480.0 mg/L
# so it meets BIS permissible TDS <= 2000 mg/L (no raw CSV row has Solids <= 2000
# while also passing all other limits).
SAMPLE_LIKELY_SAFE = {
    "ph": 7.49,
    "Hardness": 216.38,
    "Solids": 480.0,
    "Chloramines": 4.95,
    "Sulfate": 341.46,
    "Conductivity": 501.35,
    "Organic_carbon": 11.25,
    "Trihalomethanes": 52.95,
    "Turbidity": 3.75,
}

# Unsafe sample: exact row 1136 from data/water_potability.csv (Potability=0)
SAMPLE_LIKELY_UNSAFE = {
    "ph": 3.88,
    "Hardness": 177.71,
    "Solids": 21937.47,
    "Chloramines": 7.37,
    "Sulfate": 299.24,
    "Conductivity": 447.30,
    "Organic_carbon": 12.45,
    "Trihalomethanes": 63.16,
    "Turbidity": 4.93,
}


@st.cache_resource
def load_model():
    """Load the trained scikit-learn pipeline from models/model.pkl."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


# Friendly display names for parameters
DISPLAY_NAMES = {
    "ph": "pH",
    "Hardness": "Hardness",
    "Solids": "Solids / TDS",
    "Chloramines": "Chloramines",
    "Sulfate": "Sulfate",
    "Conductivity": "Conductivity",
    "Organic_carbon": "Organic Carbon",
    "Trihalomethanes": "Trihalomethanes",
    "Turbidity": "Turbidity",
}


def check_who_bis_limits(sample: dict) -> list[str]:
    """
    Check each water parameter against WHO/BIS drinking water limits.
    Returns a list of human-readable violation strings.
    """
    violations = []
    for param, (low, high, unit, guideline) in WATER_LIMITS.items():
        value = sample[param]
        if value < low or value > high:
            unit_str = f" {unit}" if unit else ""
            label = DISPLAY_NAMES.get(param, param)
            violations.append(
                f"**{label}**: `{value:.2f}{unit_str}` is outside safe limit ({guideline})"
            )
    return violations


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
st.sidebar.title("💧 AquaGuard")
st.sidebar.caption("UN SDG 6: Clean Water & Sanitation")

page = st.sidebar.radio(
    "Navigate",
    ["Home", "Predict", "Report", "Dashboard", "Chatbot"],
)

st.sidebar.markdown("---")
st.sidebar.info(
    "AquaGuard combines Machine Learning, WHO/BIS safety guardrails, "
    "and community reporting to help detect unsafe drinking water early."
)


# ---------------------------------------------------------------------------
# Page: Home
# ---------------------------------------------------------------------------
def render_home():
    st.title("💧 AquaGuard: AI-Powered Water Safety Platform")
    st.subheader("Supporting UN Sustainable Development Goal 6 — Clean Water & Sanitation")

    st.markdown(
        """
        ### The Problem
        Across many communities in India, residents have no quick or accessible way to
        check whether their drinking water is safe. Contamination is often discovered
        only **after** people fall sick with preventable waterborne diseases such as
        **cholera, typhoid, and diarrhoea**.

        ### How AquaGuard Helps
        Use the sidebar to explore the platform:
        - **🧪 Predict**: Enter 9 water quality measurements to screen whether water is
          likely **Safe** or **Unsafe / Uncertain**, backed by a Random Forest model,
          BIS IS 10500 / WHO permissible limits, and plain-language advice.
        - **📝 Report**: Submit community reports on water colour, smell, taste, and
          location, stored in SQLite.
        - **🗺️ Dashboard**: View reported hotspots on an interactive map of India and
          explore risk trends.
        - **💬 Chatbot**: Ask plain-language questions about boiling water, contaminants,
          filters, and who to contact in India.
        """
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Target Goal", "UN SDG 6", "Clean Water")
    col2.metric("ML Model", "Random Forest", "9 Water Parameters")
    col3.metric("Safety Guardrail", "WHO / BIS", "Rule + ML Screening")


# ---------------------------------------------------------------------------
# Page: Predict
# ---------------------------------------------------------------------------
def init_predict_session_state():
    """Initialize session state keys for the Predict page inputs."""
    defaults = {
        "ph": 7.2,
        "Hardness": 150.0,
        "Solids": 350.0,
        "Chloramines": 2.5,
        "Sulfate": 180.0,
        "Conductivity": 380.0,
        "Organic_carbon": 6.0,
        "Trihalomethanes": 45.0,
        "Turbidity": 2.0,
    }
    for key, val in defaults.items():
        state_key = f"input_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = val


def apply_sample_to_state(sample: dict):
    """Populate Predict page input fields with a preset sample."""
    for key, val in sample.items():
        st.session_state[f"input_{key}"] = float(val)


def render_predict():
    st.title("🧪 Water Safety Predictor")
    st.write(
        "Enter the measured water quality parameters below to run an AI + "
        "BIS IS 10500 / WHO permissible limit screening check."
    )

    model = load_model()
    if model is None:
        st.error(
            f"Trained model not found at `{MODEL_PATH}`. "
            "Please run `python src/train_model.py` first."
        )
        return

    init_predict_session_state()

    with st.expander("View BIS IS 10500 / WHO Permissible Limits"):
        limits_rows = [
            {
                "Parameter": DISPLAY_NAMES.get(param, param),
                "Permissible Limit": guideline,
            }
            for param, (_, _, _, guideline) in WATER_LIMITS.items()
        ]
        st.table(pd.DataFrame(limits_rows))

    btn_col1, btn_col2, _ = st.columns([1, 1, 2])
    if btn_col1.button("Load sample: likely safe"):
        apply_sample_to_state(SAMPLE_LIKELY_SAFE)
    if btn_col2.button("Load sample: likely unsafe"):
        apply_sample_to_state(SAMPLE_LIKELY_UNSAFE)

    with st.form("water_predict_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            ph = st.number_input(
                "pH (0 - 14)",
                min_value=0.0,
                max_value=14.0,
                step=0.1,
                key="input_ph",
                help="Safe drinking water pH is 6.5 - 8.5.",
            )
            hardness = st.number_input(
                "Hardness (mg/L)",
                min_value=0.0,
                max_value=1000.0,
                step=5.0,
                key="input_Hardness",
                help="BIS IS 10500 permissible limit <= 600 mg/L.",
            )
            solids = st.number_input(
                "Solids / TDS (mg/L)",
                min_value=0.0,
                max_value=60000.0,
                step=10.0,
                key="input_Solids",
                help="Total Dissolved Solids. BIS IS 10500 permissible limit <= 2000 mg/L.",
            )

        with col2:
            chloramines = st.number_input(
                "Chloramines (mg/L)",
                min_value=0.0,
                max_value=20.0,
                step=0.1,
                key="input_Chloramines",
                help="Disinfectant level. Permissible limit <= 5.0 mg/L.",
            )
            sulfate = st.number_input(
                "Sulfate (mg/L)",
                min_value=0.0,
                max_value=1000.0,
                step=5.0,
                key="input_Sulfate",
                help="BIS IS 10500 permissible limit <= 400 mg/L.",
            )
            conductivity = st.number_input(
                "Conductivity (uS/cm)",
                min_value=0.0,
                max_value=2000.0,
                step=10.0,
                key="input_Conductivity",
                help="Electrical conductivity. Guideline <= 1500 uS/cm.",
            )

        with col3:
            organic_carbon = st.number_input(
                "Organic Carbon (mg/L)",
                min_value=0.0,
                max_value=50.0,
                step=0.5,
                key="input_Organic_carbon",
                help="Total organic carbon. Guideline <= 15.0 mg/L.",
            )
            trihalomethanes = st.number_input(
                "Trihalomethanes (ug/L)",
                min_value=0.0,
                max_value=200.0,
                step=1.0,
                key="input_Trihalomethanes",
                help="Disinfection byproduct. WHO/EPA limit <= 80 ug/L.",
            )
            turbidity = st.number_input(
                "Turbidity (NTU)",
                min_value=0.0,
                max_value=20.0,
                step=0.1,
                key="input_Turbidity",
                help="Water cloudiness. BIS/WHO permissible limit <= 5.0 NTU.",
            )

        submitted = st.form_submit_button("Predict Water Safety", type="primary")

    if submitted:
        sample = {
            "ph": ph,
            "Hardness": hardness,
            "Solids": solids,
            "Chloramines": chloramines,
            "Sulfate": sulfate,
            "Conductivity": conductivity,
            "Organic_carbon": organic_carbon,
            "Trihalomethanes": trihalomethanes,
            "Turbidity": turbidity,
        }

        try:
            input_df = pd.DataFrame([sample])
            probabilities = model.predict_proba(input_df)[0]
            unsafe_prob = float(probabilities[0])
            safe_prob = float(probabilities[1])
        except Exception as exc:
            st.error(f"Could not run prediction: {exc}")
            return

        # Check WHO/BIS guideline limits
        violations = check_who_bis_limits(sample)

        # Apply strict safety rules:
        # Must have Safe probability >= 0.60 AND zero WHO/BIS violations
        is_safe = (safe_prob >= SAFE_PROBABILITY_THRESHOLD) and (len(violations) == 0)

        st.markdown("---")
        st.subheader("Screening Result")

        res_col1, res_col2 = st.columns(2)
        res_col1.metric("Safe Probability", f"{safe_prob * 100:.1f}%")
        res_col2.metric("Unsafe Probability", f"{unsafe_prob * 100:.1f}%")

        st.progress(safe_prob, text=f"Model Safe Confidence: {safe_prob * 100:.1f}%")

        if is_safe:
            st.success(
                "✅ **Safe** — Model confidence is >= 60% and all entered parameters "
                "are within WHO/BIS drinking water guidelines."
            )
        else:
            st.error(
                "⚠️ **Unsafe / Uncertain - get it lab tested**"
            )
            if safe_prob < SAFE_PROBABILITY_THRESHOLD:
                st.warning(
                    f"Model Safe probability ({safe_prob * 100:.1f}%) is below the "
                    f"required {SAFE_PROBABILITY_THRESHOLD * 100:.0f}% safety threshold."
                )
            if violations:
                st.warning("**Parameters outside WHO/BIS drinking water limits:**")
                for item in violations:
                    st.markdown(f"- {item}")

        # Show plain-language AI or rule-based advice
        advice_text, advice_source = generate_advice(
            sample, is_safe, safe_prob, violations
        )
        st.markdown("### 💡 Actionable Water Safety Advice")
        st.caption(f"Source: {advice_source}")
        st.info(advice_text)

    st.markdown("---")
    st.caption(
        "**Disclaimer:** AquaGuard is an AI screening tool for educational and "
        "community awareness purposes only. It is **not** a replacement for certified "
        "laboratory water testing."
    )


# ---------------------------------------------------------------------------
# Page: Report
# ---------------------------------------------------------------------------
def render_report():
    st.title("📝 Community Water Report")
    st.write(
        "Report local water quality issues (colour, smell, taste, or other concerns) "
        "to help alert nearby communities and authorities."
    )

    init_db()

    with st.form("community_report_form", clear_on_submit=True):
        col1, col2 = st.columns(2)

        with col1:
            location_name = st.text_input(
                "Location Name",
                placeholder="e.g., Indiranagar, Bengaluru",
            )
            latitude = st.number_input(
                "Latitude",
                min_value=-90.0,
                max_value=90.0,
                value=28.6139,
                format="%.4f",
                help="Approximate latitude (e.g., Delhi: 28.6139, Mumbai: 19.0760).",
            )
            longitude = st.number_input(
                "Longitude",
                min_value=-180.0,
                max_value=180.0,
                value=77.2090,
                format="%.4f",
                help="Approximate longitude (e.g., Delhi: 77.2090, Mumbai: 72.8777).",
            )

        with col2:
            issue_type = st.selectbox(
                "Issue Type",
                ["Colour", "Smell", "Taste", "Other"],
            )
            risk_level = st.selectbox(
                "Perceived Risk Level",
                ["High", "Medium", "Low"],
                index=1,
            )
            report_date = st.date_input(
                "Date Observed",
                value=date.today(),
            )

        description = st.text_area(
            "Description",
            placeholder="Describe what you observed (e.g., muddy brown water, chlorine smell, metallic taste)...",
        )

        submitted = st.form_submit_button("Submit Report", type="primary")

    if submitted:
        if not location_name.strip():
            st.error("Please enter a Location Name before submitting.")
        else:
            try:
                add_report(
                    location_name=location_name,
                    latitude=latitude,
                    longitude=longitude,
                    issue_type=issue_type,
                    description=description,
                    report_date=report_date.isoformat(),
                    risk_level=risk_level,
                )
                st.success(
                    f"✅ Report saved for **{location_name.strip()}** ({issue_type}, {report_date})."
                )
            except Exception as exc:
                st.error(f"Failed to save report to database: {exc}")

    st.markdown("---")
    st.subheader("Recent Community Reports")
    try:
        reports_df = get_all_reports()
        st.dataframe(reports_df, width="stretch", hide_index=True)
    except Exception as exc:
        st.error(f"Could not load community reports: {exc}")


# ---------------------------------------------------------------------------
# Page: Dashboard
# ---------------------------------------------------------------------------
RISK_COLORS = {
    "High": "red",
    "Medium": "orange",
    "Low": "green",
}


def render_dashboard():
    st.title("🗺️ Water Risk Map & Dashboard")
    st.write(
        "Explore community-reported water quality issues across India, filter by "
        "issue type or risk level, and spot emerging contamination hotspots."
    )

    try:
        reports_df = get_all_reports()
    except Exception as exc:
        st.error(f"Could not load reports from database: {exc}")
        return

    if reports_df.empty:
        st.info("No community reports found yet. Submit a report on the Report page.")
        return

    # Top filters
    all_issues = sorted(reports_df["issue_type"].dropna().unique().tolist())
    all_risks = [r for r in ["High", "Medium", "Low"] if r in reports_df["risk_level"].values]

    filter_col1, filter_col2 = st.columns(2)
    selected_issues = filter_col1.multiselect(
        "Filter by Issue Type",
        options=all_issues,
        default=all_issues,
    )
    selected_risks = filter_col2.multiselect(
        "Filter by Risk Level",
        options=all_risks,
        default=all_risks,
    )

    filtered_df = reports_df[
        reports_df["issue_type"].isin(selected_issues)
        & reports_df["risk_level"].isin(selected_risks)
    ].copy()

    if filtered_df.empty:
        st.warning("No reports match the selected filters. Adjust your filter selection above.")
        return

    # 1. Summary metric cards
    total_reports = len(filtered_df)
    high_risk_count = int((filtered_df["risk_level"] == "High").sum())
    most_common_issue = filtered_df["issue_type"].mode().iloc[0]
    unique_locations = int(filtered_df["location_name"].nunique())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Reports", total_reports)
    m2.metric("High-Risk Reports", high_risk_count)
    m3.metric("Most Common Issue", most_common_issue)
    m4.metric("Locations Reported", unique_locations)

    st.markdown("---")

    # 2. Interactive Folium map of India
    st.subheader("📍 Community Risk Map")
    india_map = folium.Map(location=[22.5, 79.0], zoom_start=5, tiles="OpenStreetMap")

    for _, row in filtered_df.iterrows():
        risk = row["risk_level"]
        marker_color = RISK_COLORS.get(risk, "blue")
        popup_html = (
            f"<b>{row['location_name']}</b><br>"
            f"<b>Issue:</b> {row['issue_type']} ({risk} Risk)<br>"
            f"<b>Date:</b> {row['report_date']}<br>"
            f"<b>Details:</b> {row['description'] or 'N/A'}"
        )
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=8,
            color=marker_color,
            fill=True,
            fill_color=marker_color,
            fill_opacity=0.8,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{row['location_name']} ({risk})",
        ).add_to(india_map)

    st_folium(india_map, width="stretch", height=430, returned_objects=[])

    st.markdown("---")

    # 3. Charts: by issue type, by risk level, and over time
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        issue_counts = (
            filtered_df["issue_type"]
            .value_counts()
            .reset_index()
        )
        issue_counts.columns = ["Issue Type", "Reports"]
        fig_issue = px.bar(
            issue_counts,
            x="Issue Type",
            y="Reports",
            title="Reports by Issue Type",
            color="Issue Type",
        )
        fig_issue.update_layout(showlegend=False)
        st.plotly_chart(fig_issue, width="stretch")

    with chart_col2:
        risk_counts = (
            filtered_df["risk_level"]
            .value_counts()
            .reset_index()
        )
        risk_counts.columns = ["Risk Level", "Reports"]
        fig_risk = px.bar(
            risk_counts,
            x="Risk Level",
            y="Reports",
            title="Reports by Risk Level",
            color="Risk Level",
            color_discrete_map={"High": "#e74c3c", "Medium": "#f39c12", "Low": "#27ae60"},
        )
        fig_risk.update_layout(showlegend=False)
        st.plotly_chart(fig_risk, width="stretch")

    time_counts = (
        filtered_df.groupby("report_date")
        .size()
        .reset_index(name="Reports")
        .sort_values("report_date")
    )
    fig_time = px.line(
        time_counts,
        x="report_date",
        y="Reports",
        markers=True,
        title="Reports Over Time",
        labels={"report_date": "Date", "Reports": "Number of Reports"},
    )
    st.plotly_chart(fig_time, width="stretch")

    # 4. Latest reports table
    st.subheader("📋 Latest Reports")
    st.dataframe(filtered_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page: Chatbot
# ---------------------------------------------------------------------------
def render_chatbot():
    st.title("💬 Water Safety Chatbot")
    st.write(
        "Ask plain-language questions about boiling water, contaminants, filters, "
        "or who to contact in India for water testing."
    )

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I'm the **AquaGuard Water Safety Assistant**. Ask me about "
                    "boiling water, common contaminants (pH, TDS, turbidity, chloramines), "
                    "water filters, or who to contact in India for lab testing."
                ),
                "source": None,
            }
        ]

    # Display chat history
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("source"):
                st.caption(f"Source: {msg['source']}")

    # Chat input
    user_prompt = st.chat_input("Ask a water safety question...")
    if user_prompt:
        st.session_state.chat_messages.append(
            {"role": "user", "content": user_prompt, "source": None}
        )
        with st.chat_message("user"):
            st.markdown(user_prompt)

        reply_text, reply_source = get_chatbot_response(user_prompt)
        st.session_state.chat_messages.append(
            {"role": "assistant", "content": reply_text, "source": reply_source}
        )
        with st.chat_message("assistant"):
            st.markdown(reply_text)
            st.caption(f"Source: {reply_source}")

    st.markdown("---")
    st.caption(
        "**Medical Disclaimer:** This chatbot provides general water-safety information "
        "for educational purposes only and is **not** a substitute for professional medical "
        "advice or certified laboratory water testing. If anyone has severe diarrhoea, "
        "vomiting, or fever, seek medical care immediately."
    )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if page == "Home":
    render_home()
elif page == "Predict":
    render_predict()
elif page == "Report":
    render_report()
elif page == "Dashboard":
    render_dashboard()
elif page == "Chatbot":
    render_chatbot()
