# 💧 AquaGuard — AI-Powered Water Safety Platform (UN SDG 6)

AquaGuard is a Streamlit web application built for **UN Sustainable Development Goal 6 (Clean Water and Sanitation)**. It combines a **Random Forest** water-potability screening model, **BIS IS 10500 / WHO** permissible drinking-water guardrails, **plain-language AI/rule-based advice**, **SQLite community reporting**, an **interactive India risk map & dashboard**, and a **water-safety chatbot**.

---

## 🎯 Problem Statement

Many communities in India lack an accessible, quick way to screen or report unsafe drinking water. As a result, contamination is often detected only **after** outbreaks of preventable waterborne diseases such as **cholera, typhoid, and diarrhoea**.

---

## ✨ Features

1. **🏠 Home**: Overview of the water-safety problem, UN SDG 6 alignment, and platform navigation.
2. **🧪 Water Safety Predictor (`Predict`)**:
   - Accepts 9 water quality parameters (`pH`, `Hardness`, `Solids / TDS`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic Carbon`, `Trihalomethanes`, `Turbidity`).
   - Includes **"Load sample: likely safe"** and **"Load sample: likely unsafe"** buttons for quick testing.
   - Applies strict safety rules: only displays **Safe** if the Random Forest Safe probability is `>= 60%` **and** all parameters pass BIS IS 10500 / WHO permissible limits; otherwise displays **Unsafe / Uncertain - get it lab tested** and lists out-of-range parameters.
   - Generates tailored, plain-language advice (using Gemini/OpenAI if an API key is in `.env`, or a built-in rule-based fallback offline).
3. **📝 Community Report Form (`Report`)**:
   - Lets residents report local water issues (`Colour`, `Smell`, `Taste`, `Other`), risk level, coordinates, date, and description.
   - Persists reports in SQLite (`data/aquaguard.db`) and seeds 9 realistic Indian city sample reports on first run.
4. **🗺️ Risk Map & Dashboard (`Dashboard`)**:
   - Interactive Folium map of India with risk-coded markers (`High` = red, `Medium` = orange, `Low` = green) and detail popups.
   - Summary metric cards, Plotly charts (by issue type, by risk level, and over time), and top filters.
5. **💬 Water Safety Chatbot (`Chatbot`)**:
   - Interactive chat interface (`st.chat_message`) answering questions on boiling water, common contaminants, filters, and Indian water authorities (Municipal Jal Board, Gram Panchayat, PHED labs) with a medical disclaimer.

---

## 📁 Project Structure

```text
AquaGuard/
├── data/
│   ├── water_potability.csv      # Training dataset (3,276 rows, 10 columns)
│   └── aquaguard.db              # Auto-created SQLite database (gitignored)
├── models/
│   ├── model.pkl                 # Trained Random Forest + median imputer pipeline
│   └── confusion_matrix.png      # Test set confusion matrix plot
├── src/
│   ├── __init__.py
│   ├── train_model.py            # Trains and evaluates the Random Forest model
│   ├── advice.py                 # LLM + rule-based water safety advice generator
│   ├── database.py               # SQLite CRUD + one-time sample report seeding
│   └── chatbot.py                # LLM + keyword-based water safety chatbot
├── app.py                        # Multi-page Streamlit application
├── requirements.txt              # Python dependencies
├── .env.example                  # Optional API key template (no real keys)
├── .gitignore
└── README.md
```

---

## 🚀 Setup & Usage

### 1. Clone and Create a Virtual Environment

```bash
git clone <your-repo-url>
cd AquaGuard
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) Configure LLM API Key

AquaGuard works **100% offline without any API key** using its rule-based and keyword fallbacks.
If you want LLM-powered advice and chatbot responses, copy `.env.example` to `.env` and add either a `GEMINI_API_KEY` or `OPENAI_API_KEY`:

```bash
cp .env.example .env
```

### 4. (Optional) Re-train the Model

`models/model.pkl` is already included, or you can re-train it anytime:

```bash
python src/train_model.py
```

**Latest Test Set Metrics (80/20 stratified split, `class_weight="balanced"`):**
- Accuracy: `0.6463`
- Precision: `0.5594`
- Recall: `0.4414`
- F1 Score: `0.4934`

### 5. Run the Streamlit App

```bash
streamlit run app.py
```

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **ML & Data:** `pandas`, `scikit-learn` (Random Forest + `SimpleImputer`), `joblib`, `matplotlib`
- **Web App & Visualization:** `streamlit`, `plotly`, `folium`, `streamlit-folium`
- **Database:** SQLite (`sqlite3`)
- **Configuration & Optional AI:** `python-dotenv`, `requests` (Gemini / OpenAI REST APIs)

---

## ⚠️ Disclaimer

AquaGuard is an educational AI screening and community-awareness tool. It is **not** a replacement for certified laboratory water testing or professional medical advice.

---

## 🔮 Future Scope

- Integration with IoT water-quality sensors (pH, TDS, turbidity) for real-time monitoring.
- Multilingual support (Hindi, Tamil, Bengali, Marathi, etc.) for wider community accessibility.
- Automated SMS/WhatsApp alerts to local Gram Panchayats and municipal water boards when cluster reports exceed a threshold.
