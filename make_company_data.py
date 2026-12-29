import numpy as np
import pandas as pd

# SIMULATED data for a fictional car dealership (not a real company)
MARKET_SHARE = 0.001   # assumption: 0.1% of industry sales
VARIATION = 0.05       # assumption: up to 5% higher or lower each month

df = pd.read_csv("clean_data.csv")
rng = np.random.default_rng(42)   # same result every run
noise = rng.uniform(-VARIATION, VARIATION, len(df))

company = df[["date", "year", "month"]].copy()
company["company_sales"] = (df["sales"] * MARKET_SHARE * (1 + noise)).round(3)

company.to_csv("company_sales.csv", index=False)
print(company.tail())
print("Rows:", len(company))