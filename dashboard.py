"""
SALES DASHBOARD (Streamlit)
Run with:  python -m streamlit run dashboard.py

This dashboard uses the same dataset as main.py.
It shows KPI cards, filters in the sidebar and 6 charts.
"""

import os

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# PAGE SETTINGS
# ----------------------------------------------------------------------
st.set_page_config(page_title="Sales Dashboard", page_icon="📊", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "Sample - Superstore.csv")

REQUIRED_COLUMNS = [
    "Order ID", "Order Date", "Customer ID", "Segment", "State", "Region",
    "Category", "Sub-Category", "Product Name", "Sales", "Profit",
]


def money(value):
    """Format a number as dollars, e.g. 1234.5 -> $1,234.50"""
    return f"${value:,.2f}"


# ----------------------------------------------------------------------
# STEP 1: LOAD AND CLEAN THE DATA
# @st.cache_data makes the app fast: the file is read only once.
# ----------------------------------------------------------------------
@st.cache_data
def load_data():
    df = None
    for encoding in ["utf-8", "cp1252", "latin-1"]:
        try:
            df = pd.read_csv(DATA_FILE, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise ValueError("Could not read the file with any supported encoding.")

    # Convert the date text into real dates (try each common format).
    for date_format in ["%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d"]:
        dates = pd.to_datetime(df["Order Date"], format=date_format, errors="coerce")
        if dates.isnull().sum() == df["Order Date"].isnull().sum():
            break
    else:
        dates = pd.to_datetime(df["Order Date"], errors="coerce")
    df["Order Date"] = dates

    df = df.drop_duplicates()
    df = df.dropna(subset=["Order Date", "Sales", "Profit"])
    df["Year"] = df["Order Date"].dt.year
    return df


if not os.path.exists(DATA_FILE):
    st.error(f"Dataset not found. Put 'Sample - Superstore.csv' in this folder:\n{DATA_FILE}")
    st.stop()

try:
    df = load_data()
except Exception as error:
    st.error(f"Could not load the data: {error}")
    st.stop()

missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
if missing:
    st.error(f"These required columns are missing from your file: {missing}")
    st.stop()

# ----------------------------------------------------------------------
# STEP 2: SIDEBAR FILTERS
# ----------------------------------------------------------------------
st.sidebar.header("Filters")

years = sorted(df["Year"].unique())
regions = sorted(df["Region"].unique())
categories = sorted(df["Category"].unique())
segments = sorted(df["Segment"].unique())

selected_years = st.sidebar.multiselect("Year", years, default=years)
selected_regions = st.sidebar.multiselect("Region", regions, default=regions)
selected_categories = st.sidebar.multiselect("Category", categories, default=categories)
selected_segments = st.sidebar.multiselect("Segment", segments, default=segments)

filtered = df[
    df["Year"].isin(selected_years)
    & df["Region"].isin(selected_regions)
    & df["Category"].isin(selected_categories)
    & df["Segment"].isin(selected_segments)
]

if filtered.empty:
    st.warning("No data for the selected filters. Please select at least one option in each filter.")
    st.stop()

# ----------------------------------------------------------------------
# STEP 3: TITLE AND KPI CARDS
# ----------------------------------------------------------------------
st.title("📊 Sales Data Analysis Dashboard")
st.caption("Dataset: Sample - Superstore | Use the filters on the left to explore")

total_sales = filtered["Sales"].sum()
total_profit = filtered["Profit"].sum()
margin = total_profit / total_sales * 100 if total_sales else 0

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Sales", money(total_sales))
col2.metric("Total Profit", money(total_profit))
col3.metric("Profit Margin", f"{margin:.2f}%")
col4.metric("Total Orders", f"{filtered['Order ID'].nunique():,}")
col5.metric("Customers", f"{filtered['Customer ID'].nunique():,}")

st.divider()

# ----------------------------------------------------------------------
# STEP 4: CHARTS (two per row)
# ----------------------------------------------------------------------
left, right = st.columns(2)

# Chart 1 - Category-wise Sales
with left:
    st.subheader("Category-wise Sales")
    category_sales = filtered.groupby("Category")["Sales"].sum().sort_values(ascending=False)
    st.bar_chart(category_sales)

# Chart 2 - Regional Sales (pie)
with right:
    st.subheader("Regional Sales Share")
    region_sales = filtered.groupby("Region")["Sales"].sum()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.pie(region_sales, labels=region_sales.index, autopct="%1.1f%%", startangle=90,
           wedgeprops={"edgecolor": "white"})
    ax.axis("equal")
    st.pyplot(fig)
    plt.close(fig)

left, right = st.columns(2)

# Chart 3 - Monthly Sales Trend
with left:
    st.subheader("Monthly Sales Trend")
    monthly = filtered.groupby(filtered["Order Date"].dt.to_period("M"))["Sales"].sum()
    monthly.index = monthly.index.to_timestamp()
    st.line_chart(monthly)

# Chart 4 - Profit by Category
with right:
    st.subheader("Profit by Category")
    category_profit = filtered.groupby("Category")["Profit"].sum().sort_values(ascending=False)
    st.bar_chart(category_profit)

left, right = st.columns(2)

# Chart 5 - Customer Segments
with left:
    st.subheader("Customer Segments (order lines)")
    st.bar_chart(filtered["Segment"].value_counts())

# Chart 6 - Top 10 Products by Sales
with right:
    st.subheader("Top 10 Products by Sales")
    top_products = (filtered.groupby("Product Name")["Sales"].sum()
                    .sort_values(ascending=False).head(10).sort_values())
    short_names = [n if len(n) <= 35 else n[:32] + "..." for n in top_products.index]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(short_names, top_products.values, color="steelblue")
    ax.set_xlabel("Total Sales ($)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.divider()

# ----------------------------------------------------------------------
# STEP 5: TABLES
# ----------------------------------------------------------------------
left, right = st.columns(2)

with left:
    st.subheader("Top 10 States by Sales")
    state_table = filtered.groupby("State")[["Sales", "Profit"]].sum()
    st.dataframe(state_table.sort_values("Sales", ascending=False).head(10).round(2))

with right:
    st.subheader("Sub-Category Sales and Profit")
    subcat_table = filtered.groupby("Sub-Category")[["Sales", "Profit"]].sum()
    st.dataframe(subcat_table.sort_values("Sales", ascending=False).round(2))

with st.expander("Show filtered raw data"):
    st.dataframe(filtered)
