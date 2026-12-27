import sqlite3
import pandas as pd
from pathlib import Path
from model import forecast_sales
from dash import Dash, html, dcc
import plotly.express as px
import plotly.graph_objects as go
from dash import dash_table
from dash import Input, Output
# Set file paths
BASE_DIR = Path(__file__).resolve().parent
DATABASE = BASE_DIR / "sales_database.db"

# Read company sales data
company_df = pd.read_csv(BASE_DIR / "company_sales.csv")

# Connect to SQLite database
conn = sqlite3.connect(DATABASE)

# Store company data in a new table
company_df.to_sql("company_sales", conn,
                  if_exists="replace", index=False)

# Retrieve industry and company data
industry_df = pd.read_sql_query(
    "SELECT * FROM sales_data ORDER BY date", conn
)

company_df = pd.read_sql_query(
    "SELECT * FROM company_sales ORDER BY date", conn
)

conn.close()

# Convert dates
industry_df["date"] = pd.to_datetime(industry_df["date"])
company_df["date"] = pd.to_datetime(company_df["date"])

# Calculate company monthly and yearly growth
company_df["mom_sales_pct"] = company_df["company_sales"].pct_change() * 100
company_df["yoy_sales_pct"] = company_df["company_sales"].pct_change(12) * 100

# Forecast industry sales
industry_result = forecast_sales(industry_df)

# Reuse the model to forecast company sales
company_model_data = company_df[["date", "company_sales"]].rename(
    columns={"company_sales": "sales"}
)

company_result = forecast_sales(company_model_data)

# Check results
print("Industry records:", len(industry_df))
print("Company records:", len(company_df))
print("Industry forecast:", industry_result["forecast"])
print("Company forecast:", company_result["forecast"])


# Initialize Dash application
app = Dash(__name__)
app.title = "Vehicle Dealership Sales Dashboard"

# Get latest company sales data
latest = company_df.iloc[-1]

# Create company sales trend chart
sales_chart = px.line(
    company_df,
    x="date",
    y="company_sales",
    title="Company Monthly Sales Trend",
    labels={"date": "Date", "company_sales": "Sales (RM Million)"}
)

# Create KPI card
def kpi_card(title, value):
    return html.Div([
        html.H4(title),
        html.H2(value)
    ], style={
        "backgroundColor": "white",
        "padding": "20px",
        "borderRadius": "10px",
        "flex": "1",
        "textAlign": "center"
    })

# Compare company and industry monthly growth
growth_df = pd.merge(
    company_df[["date", "mom_sales_pct"]],
    industry_df[["date", "mom_sales_pct"]],
    on="date",
    suffixes=("_company", "_industry")
)

growth_df = growth_df.rename(columns={
    "mom_sales_pct_company": "Company",
    "mom_sales_pct_industry": "Industry"
})

growth_chart = px.line(
    growth_df.tail(24),
    x="date",
    y=["Company", "Industry"],
    title="Company vs Industry Monthly Growth",
    labels={
        "date": "Date",
        "value": "Growth (%)",
        "variable": "Series"
    }
)


history = company_result["history"].tail(24)

forecast_chart = go.Figure()

# Actual sales
forecast_chart.add_trace(go.Scatter(
    x=history["date"],
    y=history["sales"],
    mode="lines",
    name="Historical Sales"
))

# Linear regression trend
forecast_chart.add_trace(go.Scatter(
    x=history["date"],
    y=history["fitted_sales"],
    mode="lines",
    name="Regression Trend",
    line=dict(dash="dash")
))

# Forecast for the next month
forecast_chart.add_trace(go.Scatter(
    x=[pd.to_datetime(company_result["next_month"])],
    y=[company_result["forecast"]],
    mode="markers",
    name="Next Month Forecast",
    marker=dict(size=12, color="orange")
))

forecast_chart.update_layout(
    title="Company Sales Forecast",
    xaxis_title="Date",
    yaxis_title="Sales (RM Million)"
)


# Prepare model evaluation results
evaluation_df = pd.DataFrame({
    "Metric": [
        "Historical R-squared",
        "Overall Regression MAE",
        "Overall Baseline MAE",
        "Latest 12 Months Regression MAE",
        "Latest 12 Months Baseline MAE",
        "Next Month Forecast"
    ],
    "Company": [
        round(company_result["r2"], 3),
        round(company_result["mae"], 3),
        round(company_result["baseline_mae"], 3),
        round(company_result["recent_mae"], 3),
        round(company_result["recent_baseline_mae"], 3),
        round(company_result["forecast"], 3)
    ],
    "Industry": [
        round(industry_result["r2"], 3),
        round(industry_result["mae"], 3),
        round(industry_result["baseline_mae"], 3),
        round(industry_result["recent_mae"], 3),
        round(industry_result["recent_baseline_mae"], 3),
        round(industry_result["forecast"], 3)
    ]
})

# Create model evaluation table
evaluation_table = dash_table.DataTable(
    data=evaluation_df.to_dict("records"),
    columns=[
        {"name": col, "id": col}
        for col in evaluation_df.columns
    ],
    style_cell={
        "padding": "12px",
        "textAlign": "left",
        "fontFamily": "Arial"
    },
    style_header={
        "backgroundColor": "#1e3a5f",
        "color": "white",
        "fontWeight": "bold"
    },
    style_table={"overflowX": "auto"}
)

# Calculate business insights
latest_growth = growth_df.iloc[-1]

growth_gap = latest_growth["Company"] - latest_growth["Industry"]

forecast_change = (
    (company_result["forecast"] / latest["company_sales"]) - 1
) * 100

# Evaluate company forecasting performance
if company_result["mae"] < company_result["baseline_mae"]:
    model_insight = "Linear regression performs better than the previous-month baseline over the full test period."
else:
    model_insight = "Linear regression does not outperform the previous-month baseline over the full test period."

# Business insights section
business_insights = html.Div([
    html.H2("Business Insights and Recommendations"),

    html.Ul([
        html.Li(
            f"Company monthly growth: {latest_growth['Company']:.2f}%."
        ),
        html.Li(
            f"Industry monthly growth: {latest_growth['Industry']:.2f}%."
        ),
        html.Li(
            f"Company-industry growth gap: {growth_gap:+.2f} percentage points."
        ),
        html.Li(
            f"Forecasted company sales for {company_result['next_month']}: "
            f"RM {company_result['forecast']:.3f} million."
        ),
        html.Li(
            f"Forecasted change from the latest month: {forecast_change:+.2f}%."
        ),
        html.Li(model_insight),
        html.Li(
            "The sales department can use the forecast as a reference "
            "for sales targets, promotional planning and inventory budgeting."
        )
    ], style={"lineHeight": "2"}),

    html.P(
        "Limitation: Company sales are simulated from industry data. "
        "The results should not be treated as verified real-company performance.",
        style={"color": "#64748b", "fontStyle": "italic"}
    )

], style={
    "backgroundColor": "white",
    "padding": "25px",
    "borderRadius": "10px",
    "marginTop": "20px"
})

# Dashboard layout
app.layout = html.Div([
    html.H1("Vehicle Dealership Sales Dashboard"),
    html.P("Simulated Company Data | DOSM Industry Benchmark"),

    # KPI cards
    html.Div([
        kpi_card(
            "Latest Company Sales",
            f"RM {latest['company_sales']:.3f} M"
        ),
        kpi_card(
            "Monthly Growth",
            f"{latest['mom_sales_pct']:.2f}%"
        ),
        kpi_card(
            "Yearly Growth",
            f"{latest['yoy_sales_pct']:.2f}%"
        ),
        kpi_card(
            "Next Month Forecast",
            f"RM {company_result['forecast']:.3f} M"
        )
    ], style={
        "display": "flex",
        "gap": "15px"
    }),

    # Sales chart
    # Dashboard charts
    # Interactive time filter
    html.H3("Select Analysis Period"),

    dcc.Dropdown(
        id="period-filter",
        options=[
            {"label": "All Historical Data", "value": 0},
            {"label": "Last 12 Months", "value": 12},
            {"label": "Last 24 Months", "value": 24},
            {"label": "Last 36 Months", "value": 36}
        ],
        value=24,
        clearable=False,
        style={"width": "300px", "marginBottom": "20px"}
    ),

    # Interactive charts
    dcc.Graph(id="sales-graph"),
    dcc.Graph(id="growth-graph"),

    # Forecast chart

    dcc.Graph(figure=forecast_chart),

    # Model evaluation section
    html.H2("Model Evaluation"),

    html.P(
        "MAE and forecast values are in RM million. "
        "Lower MAE indicates lower average prediction error."
    ),

    evaluation_table,

    # Business insights section
    business_insights

], style={
    "backgroundColor": "#f1f5f9",
    "padding": "25px",
    "fontFamily": "Arial"
})

# Update charts when the analysis period changes
@app.callback(
    Output("sales-graph", "figure"),
    Output("growth-graph", "figure"),
    Input("period-filter", "value")
)
def update_charts(period):

    # Filter data based on selected period
    if period == 0:
        filtered_sales = company_df
        filtered_growth = growth_df
    else:
        filtered_sales = company_df.tail(period)
        filtered_growth = growth_df.tail(period)

    # Update sales chart
    sales_fig = px.line(
        filtered_sales,
        x="date",
        y="company_sales",
        title="Company Monthly Sales Trend",
        labels={
            "date": "Date",
            "company_sales": "Sales (RM Million)"
        },
        template="plotly_white"
    )

    # Update growth chart
    growth_fig = px.line(
        filtered_growth,
        x="date",
        y=["Company", "Industry"],
        title="Company vs Industry Monthly Growth",
        labels={
            "date": "Date",
            "value": "Growth (%)",
            "variable": "Series"
        },
        template="plotly_white"
    )

    return sales_fig, growth_fig

# Run dashboard
if __name__ == "__main__":
    app.run(debug=False)
