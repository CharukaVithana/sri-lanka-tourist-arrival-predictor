# Machine Learning-Based Tourist Arrival Prediction System for Sri Lanka

CM4371 – Machine Learning & Pattern Recognition Continuous Assessment (Individual Project).

## Project Goal
Predict the expected monthly number of tourist arrivals to Sri Lanka by country using historical Sri Lankan Tourism Development Authority (SLTDA) arrival statistics (January 2023 – November 2026).

## Data Source
- **Source:** Sri Lanka Tourism Development Authority (SLTDA) — [Tourist Arrivals from All Countries](https://sltda.gov.lk/index.php/en/tourist-arrivals-from-all-countries)
- **Public Dataset Link:** *(To be added after publishing to Kaggle / Hugging Face in Step 4)*

## Project Structure
```text
Tourist_Arrival_Predictor/
├── data/
│   ├── raw/            # Original SLTDA Excel files (2023-2026)
│   └── processed/      # Cleaned CSV dataset and data card
├── src/                # Data cleaning, EDA, feature engineering, training & evaluation scripts
├── models/             # Trained baseline and CatBoost models
├── outputs/figures/    # EDA and evaluation charts
├── app.py              # Streamlit web application
├── requirements.txt    # Python dependencies
└── README.md
```

## Setup & Run Instructions
*(Updated progressively as each component is completed.)*

1. Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
