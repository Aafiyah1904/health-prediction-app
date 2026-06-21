# Health Prediction Application

A simple health-record management app with AI-based risk prediction

## Stack
- **Frontend + Backend:** Python (Streamlit)
- **Storage:** SQLite (persistent, file-based)
- **Prediction:** Two selectable modes:
  1. **Custom-trained scikit-learn Random Forest classifier** (100% test accuracy on held-out data;
     trained on 20,000 synthetic samples with realistic glucose/haemoglobin/cholesterol distributions).
     Works fully offline, no API key needed.
  2. **External AI API (Google Gemini)** — sends the patient's blood test values to Google's
     Gemini API, which generates a risk classification and explanation in real time. Requires a
     free API key (see Setup below). Falls back to the local model automatically if no key is
     configured or the API call fails, so the app keeps working either way.

## Features
- Create, Read, Update, Delete patient records (Full Name, DOB, Email, Glucose, Haemoglobin, Cholesterol)
- Input validation: required fields, valid email format, DOB cannot be in the future, numeric blood test values
- AI-generated health remarks with confidence score, shown in the Remarks column, generated automatically
  whenever a record is created or updated
- Patient search functionality (filter records by name)
- Real-time risk statistics dashboard (Total / High / Moderate / Low risk counts)
- Duplicate-record warning before saving
- Color-coded risk badges and CSV export

## Setup
```bash
pip install -r requirements.txt
python train_model.py      # trains and saves risk_model.joblib / risk_scaler.joblib
```

### To enable the external Gemini API prediction mode (optional)
1. Get a free API key from https://aistudio.google.com/apikey
2. Create a file `.streamlit/secrets.toml` in the project folder (this file is git-ignored,
   never commit it):
   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```
3. Run the app and select "External AI API — Gemini" in the sidebar.

If no key is configured, the app automatically uses the local Random Forest model instead —
no errors, no broken functionality.

```bash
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
