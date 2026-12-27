from pathlib import Path
import pandas as pd

# --- Paths (relative to this script's folder) ---
BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "raw_data.csv"  # adjust to BASE_DIR / "data" / "raw_data.csv" if placed in a subfolder
CLEAN_PATH = BASE_DIR / "clean_data.csv"


def main() -> None:
    # 1. Data retrieval
    df = pd.read_csv(RAW_PATH)
    rows_raw = len(df)
    missing_raw = df.isna().sum().to_dict()

    # 2. Standardize column names (snake_case for SQLite3 compatibility)
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[^\w\s]", "", regex=True)
        .str.replace(r"\s+", "_", regex=True)
    )

    # Trim extra whitespace in text columns (preserve NaNs)
    text_cols = df.select_dtypes(include=["object", "str"]).columns
    for col in text_cols:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip())

    df = df[(df["series"] == "abs") & (pd.to_numeric(df["division"], errors="coerce") == 45)].copy()
    # 3. Remove completely empty rows & exact duplicates
    df = df.dropna(how="all")
    rows_after_empty = len(df)

    df = df.drop_duplicates()
    rows_after_dupes = len(df)

    # 4. Parse dates explicitly as M/D/YYYY -> convert later to ISO YYYY-MM-DD
    # NOTE: raw_data.csv uses month-first dates (e.g., 2/1/2018 = Feb 1, 2018).
    # Do NOT use dayfirst=True on this file or dates will flip to Jan 2, 2018!
    iso = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    mdy = pd.to_datetime(df["date"], format="%m/%d/%Y", errors="coerce")
    df["date"] = iso.fillna(mdy)

    # 5. Enforce numeric types and check missing/invalid records
    numeric_cols = ["division", "sales", "volume", "volume_sa"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["date", "sales", "volume", "volume_sa"])
    df = df[(df["sales"] > 0) & (df["volume"] > 0) & (df["volume_sa"] > 0)].copy()

    # Deduplicate by date+series+division (if updated file ever contains repeats)
    df = df.drop_duplicates(subset=["series", "division", "date"], keep="last")

    # Sort chronologically before computing time-series metrics
    df = df.sort_values(["series", "division", "date"]).reset_index(drop=True)
    df["division"] = df["division"].astype(int)

    # Check continuous monthly timeline
    expected_months = pd.date_range(df["date"].min(), df["date"].max(), freq="MS")
    missing_months = expected_months.difference(pd.Index(df["date"]))

    # 6. Feature engineering & data quality flags
    # Time breakdown columns (useful for SQLite3 GROUP BY and dashboard filters)
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter

    # Growth & smoothing metrics (no profit/cost columns exist in this dataset)
    grp = df.groupby(["series", "division"])
    df["mom_sales_pct"] = (grp["sales"].pct_change(1) * 100).round(2)
    df["yoy_sales_pct"] = (grp["sales"].pct_change(12) * 100).round(2)
    df["rolling_3m_sales"] = grp["sales"].transform(lambda s: s.rolling(3).mean()).round(3)

    # Implied sales-to-volume index ratio (tracks nominal value per volume index point)
    df["sales_per_vol_idx"] = (df["sales"] / df["volume"]).round(2)

    # Flag whether volume_sa actually differs from raw volume (0 for all rows from Jan 2025 onward)
    df["is_sa_adjusted"] = (df["volume_sa"].round(6) != df["volume"].round(6)).astype(int)

    # Flag IQR outliers WITHOUT dropping them (preserves real pandemic-era drops)
    q1 = df["sales"].quantile(0.25)
    q3 = df["sales"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    df["is_shock_outlier"] = ((df["sales"] < lower_bound) | (df["sales"] > upper_bound)).astype(int)

    # Format date as ISO YYYY-MM-DD for SQLite3 sorting & Python forecasting
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")

    # Reorder columns cleanly
    final_cols = [
        "date", "year", "month", "quarter",
        "series", "division",
        "sales", "volume", "volume_sa",
        "mom_sales_pct", "yoy_sales_pct", "rolling_3m_sales",
        "sales_per_vol_idx", "is_sa_adjusted", "is_shock_outlier",
    ]
    df = df[final_cols]

    # 7. Save clean CSV
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)

    # 8. Cleaning log & Pandas analysis summary (share with Person 6)
    print("=== Data Cleaning Summary ===")
    print(f"Raw rows:               {rows_raw}")
    print(f"Raw missing values:     {missing_raw}")
    print(f"After empty removal:    {rows_after_empty}")
    print(f"After deduplication:    {rows_after_dupes}")
    print(f"Final clean rows:       {len(df)}")
    print(f"Rows removed total:     {rows_raw - len(df)}")
    print(f"Date range:             {df['date'].min()} to {df['date'].max()}")
    print(f"Missing months in span: {len(missing_months)}")
    print(f"Unique series/division: {df['series'].unique().tolist()} / {df['division'].unique().tolist()}")
    print(f"Rows with SA != volume: {int(df['is_sa_adjusted'].sum())} (0 from Jan 2025 onward)")
    print(f"IQR bounds (sales):     [{lower_bound:,.2f}, {upper_bound:,.2f}]")
    print(f"Flagged shock outliers: {df.loc[df['is_shock_outlier'] == 1, 'date'].tolist()}")
    print(f"Cumulative sales sum:   {df['sales'].sum():,.3f}")
    print(f"Monthly mean / median:  {df['sales'].mean():,.3f} / {df['sales'].median():,.3f}")
    print(f"Saved clean dataset ->  {CLEAN_PATH}")

    print("\n=== Yearly Summary (for SQL/Dashboard verification) ===")
    yearly = df.groupby("year").agg(
        months=("sales", "count"),
        total_sales=("sales", "sum"),
        avg_monthly_sales=("sales", "mean"),
        avg_volume=("volume", "mean"),
        avg_volume_sa=("volume_sa", "mean"),
    ).round(3)
    print(yearly.to_string())


if __name__ == "__main__":
    main()