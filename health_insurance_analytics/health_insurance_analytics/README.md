# Health Insurance Analytics System

A simple base project for analysing health-insurance policyholders and claims.

## Features
- Synthetic data generator (policyholders + claims) stored in SQLite and CSV
- KPIs: loss ratio, rejection rate, average claim
- Breakdowns by age group, region, plan, claim type; monthly trend
- Suspicious-claim detection (z-score outliers per claim type)
- Ridge regression model predicting annual claim cost per policyholder
- CLI report with chart + interactive Streamlit dashboard

## Setup
```bash
pip install -r requirements.txt
python main.py generate --n 1000
```

## Usage
```bash
python main.py report                       # console report + reports/summary.png
python main.py predict --age 45 --bmi 31 --smoker 1 --gender M --region North --plan Standard
streamlit run app.py                        # dashboard
pytest                                      # tests
```

## Structure
```
main.py            CLI
app.py             Streamlit dashboard
src/data_generator.py  synthetic data
src/database.py        SQLite load/save
src/analytics.py       KPIs, breakdowns, fraud flags
src/models.py          cost prediction model
tests/                 unit tests
```

## Extending
Swap the generator for real data by loading your CSVs into the `policyholders`
and `claims` tables (same column names) via `src/database.py`.
