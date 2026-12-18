# Airline Passenger Satisfaction Prediction

End-to-end Machine Learning & Full-Stack Web Application that predicts whether an airline passenger is **Satisfied** or **Neutral/Dissatisfied** using the Kaggle Airline Passenger Satisfaction dataset (`129,880` rows, `24` columns). The winning **XGBoost** classifier (`96.55%` test accuracy, `0.9955` ROC-AUC) is served via a local **FastAPI** backend and consumed by an interactive **React + Vite** web interface.

---

## Project Structure

```text
airline-satisfaction-project/
├── data/
│   └── airline_passenger_satisfaction.csv   # Raw Kaggle CSV (129,880 rows x 24 columns)
├── notebooks/
│   └── ml_pipeline.py                       # All 11 ML pipeline steps (script/notebook cells)
├── eda_charts/
│   ├── 01_target_distribution.png
│   ├── 02_satisfaction_by_categoricals.png
│   ├── 03_age_distance_distributions.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_satisfaction_vs_service_ratings.png
│   ├── 06_model_comparison.png
│   ├── 06b_roc_curves.png
│   └── 07_feature_importance.png
├── models/
│   ├── best_model.joblib                    # Trained XGBClassifier
│   ├── scaler.joblib                        # StandardScaler fitted on X_train only
│   ├── encoders.joblib                      # LabelEncoders + Class categories + N/A config
│   ├── feature_columns.joblib               # Exact ordered list of 30 engineered features
│   └── model_metadata.joblib                # Model name, median imputation, metrics summary
├── backend/
│   ├── main.py                              # FastAPI server (/health and /predict)
│   └── requirements.txt                     # Backend Python dependencies
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx                          # Interactive sliders, dropdowns & prediction UI
│       ├── index.css
│       └── main.jsx
├── requirements.txt                         # Full Python dependencies (ML + Backend)
└── README.md
```

---

## Installation (Windows / Local)

### 1. Python Environment (ML Pipeline & FastAPI Backend)

```powershell
cd D:\airline_website\airline-satisfaction-project

# Create and activate a virtual environment (or use your existing Python 3.10+ env)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install all ML and backend dependencies
pip install -r requirements.txt
```

### 2. Re-run the ML Pipeline (Optional — Artifacts Already Saved)

```powershell
python notebooks\ml_pipeline.py
```

This runs Steps 1–11 end to end, regenerates all charts in `eda_charts/`, and saves all serialized artifacts in `models/`.

---

## Running the Application

Open **two terminals**:

### Terminal 1 — Start the FastAPI Backend (`http://localhost:8000`)

```powershell
cd D:\airline_website\airline-satisfaction-project\backend
..\.venv\Scripts\uvicorn main:app --reload --port 8000
```

- Health check: `GET http://localhost:8000/health` → `{"status":"ok","model":"XGBoost"}`
- Interactive API docs: `http://localhost:8000/docs`

### Terminal 2 — Start the React Frontend (`http://localhost:5173`)

```powershell
cd D:\airline_website\airline-satisfaction-project\frontend
npm install && npm run dev
```

> **Windows PowerShell note:** If PowerShell blocks `npm.ps1` due to execution policy, use `npm.cmd install; npm.cmd run dev` (or run in Command Prompt `cmd.exe`).

Open `http://localhost:5173` in your browser, adjust the sliders and dropdowns, and click **Predict Satisfaction**.

---

## Model Comparison (Test Set — 25,976 Stratified Samples)

All four models were trained on the same `80/20` stratified split (`103,904` train / `25,976` test) with `RANDOM_STATE = 42` and `StandardScaler` fitted strictly on `X_train`. Regularization hyperparameters keep every model's train–test accuracy gap under `0.02`, confirming no overfitting or underfitting.

| Model | Train Accuracy | Test Accuracy | Overfit Gap | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Winner)** | **0.9722** | **0.9655** | **+0.0067** | **0.9746** | **0.9452** | **0.9597** | **0.9955** |
| Random Forest | 0.9785 | 0.9613 | +0.0172 | 0.9682 | 0.9418 | 0.9548 | 0.9940 |
| Decision Tree | 0.9608 | 0.9547 | +0.0061 | 0.9652 | 0.9293 | 0.9469 | 0.9885 |
| Logistic Regression | 0.9025 | 0.9051 | -0.0026 | 0.8901 | 0.8916 | 0.8909 | 0.9660 |

---

## Top Satisfaction Drivers (Step 11 Findings)

Passenger satisfaction is overwhelmingly driven by digital boarding and connectivity alongside travel context. **Online Boarding** is the #1 predictor in both XGBoost (`0.2540`) and Random Forest (`0.1662`), where ratings of `4–5` correspond to `62%–87%` satisfaction versus `11%–14%` for ratings `1–3`. **In-flight Wifi Service** (and its `is_NA` indicator for `0` = Not Applicable) is the next strongest service lever (`0.1019` + `0.0770` in XGBoost; `0.1441` in Random Forest), capturing the sharp contrast between `0` (`99.7%` satisfied) or `5` (`99.0%` satisfied) and poor `1–3` ratings (`25%–33%`). **Class (`Business`)** and **Type of Travel (`Business` vs `Personal`)** are the dominant non-service factors, with Business Class (`69.44%`) and Business travel (`58.37%`) far outscoring Economy (`18.77%`) and Personal travel (`10.13%`). Loyalty (`Customer Type`: Returning vs First-time) and cabin comfort features (`In-flight Entertainment`, `Seat Comfort`, `Leg Room Service`, `Check-in Service`) provide secondary reinforcement, while delays and demographics (`Age`, `Gender`) have smaller marginal impact once cabin class and service scores are known.
