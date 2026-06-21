"""
app.py — Health Prediction Application 

Stack: Python + Streamlit (frontend+backend) + SQLite (persistent storage)
       + scikit-learn (custom trained ML model for risk prediction)

Run with: streamlit run app.py
"""
import streamlit as st
import sqlite3
import re
from datetime import date, datetime
import pandas as pd
import joblib
import numpy as np
import requests  # used by the optional external-API prediction path

DB_PATH = "patients.db"
MODEL_PATH = "risk_model.joblib"
SCALER_PATH = "risk_scaler.joblib"

# ---------------------------------------------------------------------------
# Database layer
# ---------------------------------------------------------------------------
def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            dob TEXT NOT NULL,
            email TEXT NOT NULL,
            glucose REAL NOT NULL,
            haemoglobin REAL NOT NULL,
            cholesterol REAL NOT NULL,
            remarks TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    return conn

def create_patient(conn, full_name, dob, email, glucose, hba, chol, remarks):
    conn.execute(
        "INSERT INTO patients (full_name, dob, email, glucose, haemoglobin, cholesterol, remarks, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (full_name, dob, email, glucose, hba, chol, remarks, datetime.now().isoformat())
    )
    conn.commit()

def read_patients(conn):
    return pd.read_sql_query("SELECT * FROM patients ORDER BY id DESC", conn)

def update_patient(conn, patient_id, full_name, dob, email, glucose, hba, chol, remarks):
    conn.execute(
        "UPDATE patients SET full_name=?, dob=?, email=?, glucose=?, haemoglobin=?, cholesterol=?, remarks=? "
        "WHERE id=?",
        (full_name, dob, email, glucose, hba, chol, remarks, patient_id)
    )
    conn.commit()

def delete_patient(conn, patient_id):
    conn.execute("DELETE FROM patients WHERE id=?", (patient_id,))
    conn.commit()

# ---------------------------------------------------------------------------
# Small display helpers
# ---------------------------------------------------------------------------
def calculate_age(dob_str):
    """Calculates age in years from a YYYY-MM-DD date string."""
    dob_date = datetime.strptime(dob_str, "%Y-%m-%d").date()
    today = date.today()
    return today.year - dob_date.year - ((today.month, today.day) < (dob_date.month, dob_date.day))

def risk_badge(remarks):
    """Prefixes the remarks text with a color-coded badge based on risk level."""
    if "High Risk" in remarks:
        return f"🔴 {remarks}"
    elif "Moderate Risk" in remarks:
        return f"🟡 {remarks}"
    elif "Low Risk" in remarks:
        return f"🟢 {remarks}"
    return remarks

def is_duplicate_patient(conn, full_name, email, exclude_id=None):
    """Checks if a record with the same name and email already exists."""
    df = read_patients(conn)
    if df.empty:
        return False
    match = (df["full_name"].str.lower() == full_name.strip().lower()) & \
            (df["email"].str.lower() == email.strip().lower())
    if exclude_id is not None:
        match &= df["id"] != exclude_id
    return match.any()

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
EMAIL_REGEX = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"

def validate_input(full_name, dob, email, glucose, hba, chol):
    errors = []
    if not full_name or not full_name.strip():
        errors.append("Full name is required.")
    if not re.match(EMAIL_REGEX, email or ""):
        errors.append("Email address format is invalid.")
    if dob is None:
        errors.append("Date of birth is required.")
    elif dob > date.today():
        errors.append("Date of birth cannot be in the future.")
    for label, val in [("Glucose", glucose), ("Haemoglobin", hba), ("Cholesterol", chol)]:
        try:
            float(val)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a numeric value.")
    return errors

# ---------------------------------------------------------------------------
# Prediction layer — two pluggable approaches
# ---------------------------------------------------------------------------
@st.cache_resource
def load_local_model():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

def predict_local_model(glucose, hba, chol):
    """Predicts risk using our own trained logistic regression model."""
    model, scaler = load_local_model()
    X = scaler.transform([[glucose, hba, chol]])
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    confidence = max(proba) * 100

    if pred == "Low Risk":
        return (
            f"Low Risk ({confidence:.0f}% confidence) - "
            "Blood test values appear within normal range."
        )
    elif pred == "Moderate Risk":
        return (
            f"Moderate Risk ({confidence:.0f}% confidence) - "
            "Some values are outside the recommended range. "
            "Lifestyle improvements and monitoring are advised."
        )
    else:
        return (
            f"High Risk ({confidence:.0f}% confidence) - "
            "Elevated risk indicators detected. Medical consultation is recommended."
        )

def predict_external_api(glucose, hba, chol):
    """
    Calls Google's Gemini API (a real external AI/ML service) to generate a health
    risk assessment from the patient's blood test values. Requires a free API key
    from https://aistudio.google.com/apikey stored in st.secrets["GEMINI_API_KEY"].
    Falls back to the local model if no key is configured or the call fails, so the
    app keeps working even without external connectivity.
    """
    try:
        api_key = st.secrets.get("GEMINI_API_KEY", None)
    except Exception:
        api_key = None

    if not api_key:
        return predict_local_model(glucose, hba, chol) + " [external API not configured, used local model]"

    prompt = (
        f"A patient has the following blood test results: "
        f"Glucose = {glucose} mg/dL, Haemoglobin = {hba} g/dL, Cholesterol = {chol} mg/dL. "
        f"Based on standard medical reference ranges, classify this patient's health risk as "
        f"exactly one of: Low Risk, Moderate Risk, or High Risk. "
        f"Respond in this exact format: '<Risk Level> - <one sentence explanation>'."
    )

    try:
        response = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key
            },
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=10
        )
        response.raise_for_status()
        result = response.json()
        text = result["candidates"][0]["content"]["parts"][0]["text"].strip()
        return f"{text} (via Gemini API)"
    except Exception as e:
        return predict_local_model(glucose, hba, chol) + f" [External API call failed, used local model fallback: {e}]"


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Health Prediction App", layout="wide")
st.title("🩺 Health Prediction Application")
st.caption("Patient record management with AI-based risk prediction")
conn = get_connection()

df_stats = read_patients(conn)
if not df_stats.empty:
    total_patients = len(df_stats)
    high_risk = len(df_stats[df_stats["remarks"].str.contains("High Risk", na=False)])
    moderate_risk = len(df_stats[df_stats["remarks"].str.contains("Moderate Risk", na=False)])
    low_risk = len(df_stats[df_stats["remarks"].str.contains("Low Risk", na=False)])

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Patients", total_patients)
    col2.metric("High Risk", high_risk)
    col3.metric("Moderate Risk", moderate_risk)
    col4.metric("Low Risk", low_risk)

prediction_mode = st.sidebar.radio(
    "Prediction source",
    ["Custom trained ML model (offline)", "External AI API — Gemini (requires API key, falls back to local model)"]
)

tab_add, tab_view, tab_update, tab_delete = st.tabs(["➕ Add Patient", "📋 View Records", "✏️ Update", "🗑️ Delete"])

with tab_add:
    st.subheader("Add New Patient Record")
    col1, col2 = st.columns(2)
    with col1:
        full_name = st.text_input("Full Name")
        dob = st.date_input("Date of Birth", min_value=date(1900, 1, 1), max_value=date.today())
        email = st.text_input("Email Address")
    with col2:
        glucose = st.number_input("Glucose (mg/dL)", min_value=0.0, max_value=600.0, step=1.0)
        hba = st.number_input("Haemoglobin (g/dL)", min_value=0.0, max_value=25.0, step=0.1)
        chol = st.number_input("Cholesterol (mg/dL)", min_value=0.0, max_value=600.0, step=1.0)

    if st.button("Save Record", type="primary"):
        errors = validate_input(full_name, dob, email, glucose, hba, chol)
        if errors:
            for e in errors:
                st.error(e)
        elif is_duplicate_patient(conn, full_name, email):
            st.warning(
                f"A record with the name '{full_name}' and this email already exists. "
                "If this is intentional, change a value slightly or proceed via the Update tab instead."
            )
        else:
            with st.spinner("Generating AI prediction..."):
                if prediction_mode.startswith("Custom"):
                    remarks = predict_local_model(glucose, hba, chol)
                else:
                    remarks = predict_external_api(glucose, hba, chol)
            create_patient(conn, full_name, dob.isoformat(), email, glucose, hba, chol, remarks)
            st.success(f"Record saved. AI Remarks: {remarks}")

with tab_view:
    st.subheader("All Patient Records")
    df = read_patients(conn)

    search_name = st.text_input("Search Patient by Name", placeholder="Enter patient name...")
    if search_name:
        df = df[df["full_name"].str.contains(search_name, case=False, na=False)]

    if df.empty:
        st.info("No records yet. Add one in the 'Add Patient' tab.")
    else:
        df = df.copy()
        df["age"] = df["dob"].apply(calculate_age)
        df["remarks_badge"] = df["remarks"].apply(risk_badge)

        display_df = df[["id", "full_name", "age", "email", "glucose", "haemoglobin", "cholesterol", "remarks_badge"]]
        display_df.columns = ["ID", "Full Name", "Age", "Email", "Glucose", "Haemoglobin", "Cholesterol", "AI Remarks"]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        csv_data = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Export to CSV",
            data=csv_data,
            file_name="patient_records.csv",
            mime="text/csv"
        )

with tab_update:
    st.subheader("Update Existing Record")
    df = read_patients(conn)
    if df.empty:
        st.info("No records to update.")
    else:
        ids = df["id"].tolist()
        selected_id = st.selectbox("Select Patient ID", ids)
        row = df[df["id"] == selected_id].iloc[0]

        col1, col2 = st.columns(2)
        with col1:
            u_name = st.text_input("Full Name", value=row["full_name"], key="u_name")
            u_dob = st.date_input("Date of Birth",
                                   value=datetime.strptime(row["dob"], "%Y-%m-%d").date(),
                                   max_value=date.today(), key="u_dob")
            u_email = st.text_input("Email Address", value=row["email"], key="u_email")
        with col2:
            u_glucose = st.number_input("Glucose", value=float(row["glucose"]), key="u_glucose")
            u_hba = st.number_input("Haemoglobin", value=float(row["haemoglobin"]), key="u_hba")
            u_chol = st.number_input("Cholesterol", value=float(row["cholesterol"]), key="u_chol")

        if st.button("Update Record", type="primary"):
            errors = validate_input(u_name, u_dob, u_email, u_glucose, u_hba, u_chol)
            if errors:
                for e in errors:
                    st.error(e)
            else:
                with st.spinner("Re-generating AI prediction..."):
                    if prediction_mode.startswith("Custom"):
                        remarks = predict_local_model(u_glucose, u_hba, u_chol)
                    else:
                        remarks = predict_external_api(u_glucose, u_hba, u_chol)
                update_patient(conn, selected_id, u_name, u_dob.isoformat(), u_email, u_glucose, u_hba, u_chol, remarks)
                st.success(f"Record updated. New AI Remarks: {remarks}")

with tab_delete:
    st.subheader("Delete Record")
    df = read_patients(conn)
    if df.empty:
        st.info("No records to delete.")
    else:
        delete_options = {
            f"ID {row['id']} - {row['full_name']}": row['id']
            for _, row in df.iterrows()
        }

        selected_patient = st.selectbox(
            "Select Patient to Delete",
            list(delete_options.keys())
        )

        del_id = delete_options[selected_patient]

        selected_row = df[df["id"] == del_id].iloc[0]

        st.warning(
            f"""
            You are about to delete:

            Name: {selected_row['full_name']}
            Email: {selected_row['email']}
            """
        )

        st.dataframe(
            df[df["id"] == del_id],
            use_container_width=True
        )

        confirm = st.checkbox("I confirm deletion")

        if confirm and st.button("Delete Record", type="primary"):
            delete_patient(conn, del_id)
            st.success("Record deleted successfully.")
            st.rerun()
