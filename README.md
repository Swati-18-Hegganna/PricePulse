# PricePulse — Adaptive Dynamic Pricing & Revenue Optimization

A complete educational ML application that estimates a suggested retail price from product category, season, base price, competitor price, inventory, demand and discount rate.

## Requirements/features checklist
- Product information input: category, season, base/competitor price, inventory, demand and discount.
- Demand and inventory analysis: dashboard summaries and category charts.
- Machine-learning price prediction: Random Forest and XGBoost model comparison (with a gradient-boosting fallback if XGBoost is unavailable).
- Recommended price display: suggested price and percentage change from base price.
- Revenue comparison: current-price revenue vs recommended-price revenue, difference and chart.
- Pricing analytics dashboard: model metrics, model comparison and feature importance.
- Dataset, training script, automated data test, setup guide and project documentation.

## Project structure
```text
PricePulse/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/retail_pricing_data.csv
├── src/model.py
├── tests/test_data.py
└── reports/README.md
```

## Run on Windows PowerShell
1. Extract the ZIP and open the `PricePulse` folder in VS Code.
2. Open Terminal > New Terminal.
3. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If activation is blocked, use Command Prompt and run `.venv\Scripts\activate.bat`.
4. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
5. Run the dashboard:
   ```bash
   streamlit run app.py
   ```
6. Run model training/evaluation in the terminal:
   ```bash
   python train_model.py
   ```
7. Run the data validation test:
   ```bash
   pytest -q
   ```

## How it works
1. A CSV dataset is loaded using Pandas.
2. Categorical values are one-hot encoded.
3. Random Forest and XGBoost are trained and evaluated on a held-out test split.
4. The model with the lowest test MAE is selected.
5. The dashboard predicts a recommended price and compares estimated revenue at current and recommended prices.

## Revenue calculation assumption
Estimated revenue = price × sellable units, where sellable units = min(estimated demand, available inventory). The comparison holds the unit count constant. It is a transparent baseline comparison, not a demand-elasticity model or a guarantee of revenue improvement.

## Important dataset limitation
The included 1,500 records are **synthetic demonstration data**, not real retailer, competitor or market records. Model scores demonstrate the workflow only. Do not use the predictions for real pricing decisions until the model is trained and validated on authorized real business data.

## Future enhancements
- Import verified sales history and competitor feeds through permitted APIs.
- Model price elasticity and demand response.
- Add date-based validation, product IDs and experiment tracking.
- Add downloadable PDF/CSV reports and user authentication.

## Live Demo
https://pricepulse-ghjsjgncti3kxdd8kdtddf.streamlit.app/
