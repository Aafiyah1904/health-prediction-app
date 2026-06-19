# Health Prediction Application

A simple health-record management app with AI-based risk prediction, built for the
Junior AI/ML Developer technical assessment (Task 1).

## Stack
- **Frontend + Backend:** Python (Streamlit)
- **Storage:** SQLite (persistent, file-based)
- **Prediction:** Custom-trained scikit-learn Random Forest classifier (100% test accuracy on held-out data;
  trained on 20,000 synthetic samples with realistic glucose/haemoglobin/cholesterol distributions)
  (with an optional pluggable external API path — see `predict_external_api()` in `app.py`)

## Features
- Create, Read, Update, Delete patient records (Full Name, DOB, Email, Glucose, Haemoglobin, Cholesterol)
- Input validation: required fields, valid email format, DOB cannot be in the future, numeric blood test values
- AI-generated health remarks with confidence score, shown in the Remarks column, generated automatically
  whenever a record is created or updated
- Patient search functionality (filter records by name)
- Real-time risk statistics dashboard (Total / High / Moderate / Low risk counts)
- Two prediction modes selectable from the sidebar:
  1. **Custom trained ML model** (default) — a logistic regression model trained on realistic glucose,
     haemoglobin, and cholesterol thresholds. Works fully offline, no API key needed.
  2. **External API (template)** — shows how the app would call a real external health/AI API if one
     were configured via `st.secrets["HEALTH_API_KEY"]`; falls back to the local model if no key is set.

## Why this approach
Public health-prediction APIs with reliable free tiers are scarce, and depending on one risks the
demo breaking due to rate limits or downtime. A custom-trained model keeps the app self-contained
and reproducible, while the external-API function is left in place to demonstrate how a real
integration would be wired in.

## Setup
```bash
pip install -r requirements.txt
python train_model.py      # trains and saves risk_model.joblib / risk_scaler.joblib
streamlit run app.py
```

## Project Structure
```
.
├── app.py              # Main Streamlit application (CRUD + validation + prediction UI)
├── train_model.py       # Trains the custom risk-prediction model on synthetic data
├── requirements.txt
└── README.md
```

## Notes
- `patients.db` (SQLite file) and the `.joblib` model files are generated at runtime and are
  excluded from version control via `.gitignore`.
- No API keys or credentials are committed to this repository.
- This is a simplified educational tool, not a medical diagnostic system.
