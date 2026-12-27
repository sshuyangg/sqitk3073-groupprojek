# Import required libraries
from contextlib import closing
from pathlib import Path
import sqlite3
import pandas as pd
from sklearn.linear_model import LinearRegression

#Define database file path
FOLDER = Path(__file__).resolve().parent
DATABASE = FOLDER / "sales_database.db"

#Read the monthly sales
def read_sales(db_path=DATABASE):
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError("Run database_sqlite.py in the project folder first.")
    query = """
        SELECT date, sales
        FROM sales_data
        WHERE series = 'abs' AND division = 45
        ORDER BY date
    """
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        return pd.read_sql_query(query, conn)

#Data retrieve and filter
def forecast_sales(df=None):
    if df is None:
        df = read_sales()
    elif {"series", "division"}.issubset(df.columns):
        df = df[(df["series"] == "abs") & (pd.to_numeric(df["division"]) == 45)]

#Data preparation and formatting
    h = df[["date", "sales"]].copy()
    h["date"] = pd.to_datetime(h["date"], errors="coerce")
    h["sales"] = pd.to_numeric(h["sales"], errors="coerce")
    h = h.sort_values("date").reset_index(drop=True)
#Data validation
    valid_sales = h["sales"].between(0, float("inf"), inclusive="neither")
    if len(h) < 4 or h.isna().any().any() or not valid_sales.all():
        raise ValueError("Provide at least four valid months with positive, finite sales.")
#Check for missing or duplicate months
    expected = pd.date_range(h["date"].iloc[0], periods=len(h), freq="MS")
    if not (h["date"] == expected).all():
        raise ValueError("Check for missing or duplicate months. Use one row per month, dated on day 1.")

    #January 2018 is month 0. The forecast month is index 106.
    h["month_index"] = range(len(h))
    X = h[["month_index"]]
    y = h["sales"]

#Calculation
    h["test_forecast"] = float("nan")
    for i in range(3, len(h)):
        trial = LinearRegression().fit(X.iloc[:i], y.iloc[:i])
        h.loc[i, "test_forecast"] = trial.predict(X.iloc[[i]])[0]
    h["absolute_error"] = (y - h["test_forecast"]).abs()
    h["previous_month"] = y.shift(1).where(h["test_forecast"].notna())
    h["baseline_error"] = (y - h["previous_month"]).abs()
    tests = h.iloc[3:]

    #Linear regression and next month forecast
    model = LinearRegression().fit(X, y)
    h["fitted_sales"] = model.predict(X)
    next_X = pd.DataFrame({"month_index": [len(h)]})
    next_date = h["date"].iloc[-1] + pd.offsets.MonthBegin(1)
    forecast = float(model.predict(next_X)[0])

#Return results and accuracy measures
    return {
        "next_month": next_date.strftime("%Y-%m"),
        "forecast": forecast,
        "intercept": float(model.intercept_),
        "slope": float(model.coef_[0]),
        "r2": model.score(X, y) if y.nunique() > 1 else None,
        "test_months": len(tests),
        "mae": tests["absolute_error"].mean(),
        "baseline_mae": tests["baseline_error"].mean(),
        "recent_mae": tests["absolute_error"].tail(12).mean(),
        "recent_baseline_mae": tests["baseline_error"].tail(12).mean(),
        "history": h,
    }

#print result
def main():
    r = forecast_sales()
    h = r["history"]
    print("Division 45 | Motor vehicles and motorcycles | RM million")
    print(f"{len(h)} monthly records from {h.date.iloc[0]:%Y-%m} to {h.date.iloc[-1]:%Y-%m}")
    print(f"Trend = {r['intercept']:.8f} {r['slope']:+.8f} x month_index")
    print(f"Forecast for {r['next_month']} = RM {r['forecast']:,.3f} million")
    if r["r2"] is not None:
        print(f"Historical R-squared = {r['r2']:.6f}")
    print("Test period             Regression MAE    Previous-month MAE")
    print(f"All {r['test_months']:3} test months      {r['mae']:13,.3f}     {r['baseline_mae']:17,.3f}")
    if r["test_months"] >= 12:
        print(f"Latest 12 test months    {r['recent_mae']:13,.3f}     {r['recent_baseline_mae']:17,.3f}")

#Export results to CSV file
    output = FOLDER / "results"
    output.mkdir(exist_ok=True)
    h.to_csv(output / "monthly_calculations.csv", index=False, float_format="%.8f")
    summary = {key: value for key, value in r.items() if key != "history"}
    summary["unit"] = "RM million"
    pd.DataFrame([summary]).to_csv(output / "forecast_summary.csv", index=False, float_format="%.8f")
    print("Saved both CSV files in the results folder.")

#Execute the function
if __name__ == "__main__":
    main()
