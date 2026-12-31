# Machine Learning-Based Tourist Arrival Prediction System for Sri Lanka

**Module:** CM4371 – Machine Learning & Pattern Recognition (Individual Continuous Assessment)  
**Author:** Charuka Vithana  

A complete, leak-free machine learning pipeline and local **Streamlit** web application that predicts monthly international tourist arrivals to Sri Lanka by country using official **Sri Lanka Tourism Development Authority (SLTDA)** statistics (January 2023 – November 2026).

---

## Links & Dataset

- **GitHub Repository:** https://github.com/CharukaVithana/sri-lanka-tourist-arrival-predictor
- **Published Cleaned Dataset (Kaggle):** [Sri Lanka Monthly Tourist Arrivals (2023–2026)](https://www.kaggle.com/datasets/charukavithana1/sri-lanka-monthly-tourist-arrivals-2023-2026)
- **Original Data Source:** [SLTDA – Tourist Arrivals from All Countries](https://sltda.gov.lk/index.php/en/tourist-arrivals-from-all-countries)
- **Deployment:** Local Streamlit application (see setup instructions below)

---

## Dataset Summary

- **Records:** `9,070` country-month rows (`200` standardized countries × `47` months: Jan 2023 – Nov 2026)
- **Columns:** `date`, `year`, `month`, `month_name`, `country`, `arrivals`
- **Total Arrivals Covered:** `7,986,132` (exact match with SLTDA official Excel totals for every year and month)
- **Data Quality:** `0` missing values, `0` duplicates, `0` negative values after cleaning
- **Key Limitation:** **December 2026 is not yet published** in the source report; `13` countries appear in fewer than 4 years (documented in [data_card.md](data/processed/data_card.md)).

---

## Modeling & Key Results

### Validation Strategy (Zero Data Leakage)
- **Tuning Split:** Train on `2024` (2,256 rows) → Validate on `2025` (2,268 rows)
- **Final Holdout Test Split:** Train on `2024–2025` (4,524 rows) → Evaluate once on untouched **`Jan–Nov 2026`** (2,123 rows)
- **Target Formulation Insight:** Predicting **year-over-year change (`arrivals - lag_12`)** and adding it back to `lag_12` prevents tree models from capping growing markets at training maximums (e.g., India rising past 60,000 arrivals/month) and dramatically reduces overfitting.

### Untouched Holdout Test Performance (Jan–Nov 2026, n = 2,123)

| Model | MAE | RMSE | R² | Top-10 Countries RMSE | Top-10 Countries R² |
|---|---:|---:|---:|---:|---:|
| Seasonal Naive (`lag_12`) | 231.76 | 1,009.86 | 0.9478 | 4,192.99 | 0.9145 |
| Decision Tree (Raw Baseline) | 273.84 | 1,188.77 | 0.9277 | 4,947.93 | 0.8810 |
| Decision Tree (YoY Diff) | 248.02 | 900.03 | 0.9586 | 3,619.40 | 0.9363 |
| CatBoost (Untuned Raw) | 249.08 | 1,090.03 | 0.9392 | — | — |
| **CatBoost (Tuned YoY Diff) ★** | **251.56** | **892.40** | **0.9593** | **3,567.29** | **0.9381** |

- **Selected CatBoost Hyperparameters (tuned on 2024 → 2025):** `iterations=80`, `depth=4`, `learning_rate=0.05`, `l2_leaf_reg=5`, `loss_function='RMSE'`, `random_seed=42`.
- **Overfitting Check (Tuned CatBoost):** Train R² = `0.9760` vs Test R² = `0.9593` (much healthier than raw untuned CatBoost: Train `0.9962` vs Test `0.9374`).

![Model Comparison Metrics](outputs/figures/07_model_comparison_metrics.png)

---

## Project Structure

```text
Tourist_Arrival_Predictor/
├── data/
│   ├── raw/                     # Original SLTDA Excel files (2023–2026)
│   └── processed/
│       ├── cleaned_tourist_arrivals.csv
│       └── data_card.md         # Full dataset description & limitations
├── src/
│   ├── clean_data.py            # Cleans, standardizes, validates & merges Excel files
│   ├── eda.py                   # Exploratory data analysis & 6 charts
│   ├── features.py              # Leak-free lag, rolling & cyclical calendar features
│   ├── train_models.py          # Chronological tuning, baseline vs CatBoost training
│   └── evaluate.py              # Comparison metrics & 5 evaluation charts
├── models/
│   ├── catboost_model.cbm       # Final tuned CatBoost model
│   ├── decision_tree_baseline.pkl
│   ├── decision_tree_yoy_diff.pkl
│   ├── model_metadata.json      # Params, splits & verified metrics
│   ├── catboost_feature_importance.csv
│   └── test_predictions_2026.csv
├── outputs/figures/             # 11 PNG charts (EDA + model evaluation)
├── app.py                       # Interactive Streamlit prediction app
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup & Local Run Instructions (Windows PowerShell)

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/CharukaVithana/sri-lanka-tourist-arrival-predictor.git
   cd sri-lanka-tourist-arrival-predictor
   ```
2. **Create and activate a Python 3.12 virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
4. **Run the pipeline (optional — cleaned data and trained models are already included):**
   ```powershell
   python src\clean_data.py
   python src\eda.py
   python src\train_models.py
   python src\evaluate.py
   ```
5. **Run the Streamlit web application locally:**
   ```powershell
   streamlit run app.py
   ```
   Open the local URL shown in the terminal (usually `http://localhost:8501`).

---

## Libraries & References
- **SLTDA** — Tourist Arrivals Statistical Reports (2023–Nov 2026): https://sltda.gov.lk/index.php/en/tourist-arrivals-from-all-countries
- **Python Libraries:** `pandas`, `numpy`, `openpyxl`, `scikit-learn`, `catboost`, `joblib`, `matplotlib`, `seaborn`, `plotly`, `streamlit`
- **CatBoost Documentation:** https://catboost.ai/docs/
- **Streamlit Documentation:** https://docs.streamlit.io/
- **scikit-learn Documentation:** https://scikit-learn.org/stable/
