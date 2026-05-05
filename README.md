# GAC Motor GCC Import Forecasting — netML

A professional demand forecasting pipeline for **GAC Motor** exports to the **GCC region** (Saudi Arabia, UAE, Kuwait, Qatar, Oman, Bahrain).

## 📊 Data Sources
| Source | Usage |
|--------|-------|
| **CAAM** (China Association of Automobile Manufacturers) | Annual GAC Group global export totals (2019–2024) |
| **Jato Dynamics** | GCC country-level market share splits |
| **GAC Official Press Releases** | Q1-2025 Middle East growth (+282% YoY) |
| **GASTAT** (Saudi Arabia General Authority for Statistics) | Chinese brand import proportion |

## 🚀 Setup & Run

```bash
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows PowerShell

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python forecast.py
```

## 📈 Output Charts

| File | Description |
|------|-------------|
| `outputs/1_historical_data.png` | Monthly trend + annual bar chart |
| `outputs/2_country_breakdown.png` | GCC country-level split (pie + bar) |
| `outputs/3_forecast.png` | 12-month FBProphet forecast with confidence bands |
| `outputs/4_rmse_heatmap.png` | Hyperparameter grid-search RMSE surface |
| `outputs/5_forecast_table.png` | Forecast table with 80% CI |
| `outputs/forecast_12months.csv` | Exportable 12-month forecast data |

## 🏆 RMSE Minimisation

FBProphet is tuned via grid search over **40 hyperparameter combinations**:
- `changepoint_prior_scale`: [0.01, 0.05, 0.1, 0.3, 0.5]
- `seasonality_prior_scale`: [0.5, 1.0, 5.0, 10.0]
- `seasonality_mode`: [additive, multiplicative]
- Custom **quarterly seasonality** for GCC automotive cycles

## 📁 Project Structure

```
netML/
├── data_sources.py       # Historical data with source labeling
├── forecast.py           # Main forecasting pipeline
├── requirements.txt      # Python dependencies
├── README.md
└── outputs/              # Generated charts and CSV (auto-created)
```

## 🌍 Annual Import Anchors (GCC Region)

| Year | Units | Source |
|------|-------|--------|
| 2019 | ~1,200 | CAAM / Estimated |
| 2020 | ~980 | CAAM / COVID impact |
| 2021 | ~2,100 | CAAM / Recovery |
| 2022 | ~5,800 | CAAM / GAC Official |
| 2023 | ~9,500 | GAC Official (Middle East Action) |
| 2024 | ~18,200 | GAC Official (+67.6% global growth) |
| 2025 Q1 | ~14,600 | GAC Official (+282% YoY ME) |
