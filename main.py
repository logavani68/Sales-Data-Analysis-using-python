"""
SALES DATA ANALYSIS AND VISUALIZATION USING PYTHON
Dataset : Sample - Superstore.csv
Run     : python main.py   (from the project folder)

The script runs in 6 parts:
  1. Data Collection      4. Data Visualization
  2. Data Preprocessing   5. Business Insights
  3. EDA                  6. Output / Summary / Conclusion
"""

import calendar
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------------------
# SETTINGS  (paths are built from the location of this file, so the
# project works on any computer)
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "Sample - Superstore.csv")
CHART_DIR = os.path.join(BASE_DIR, "charts")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
SHOW_CHARTS = False  # True = also pop up each chart window while running

os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

pd.set_option("display.max_columns", None)   # show all columns when printing
pd.set_option("display.width", 200)
pd.options.display.float_format = "{:,.2f}".format
sns.set_theme(style="whitegrid")

report_lines = []  # everything we print is also stored here for summary.txt


def show(text=""):
    """Print a line and remember it for the saved summary file."""
    print(text)
    report_lines.append(str(text))


def section(title):
    """Print a clear heading for each part of the project."""
    show("\n" + "=" * 70)
    show(title)
    show("=" * 70)


def money(value):
    """Format a number as dollars, e.g. 1234.5 -> $1,234.50"""
    return f"${value:,.2f}"


def save_chart(file_name):
    """Save the current chart into the charts folder, then close it."""
    path = os.path.join(CHART_DIR, file_name)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    if SHOW_CHARTS:
        plt.show()
    plt.close()
    show(f"  Chart saved: charts/{file_name}")


# ======================================================================
# PART 1: DATA COLLECTION
# ======================================================================
section("PART 1: DATA COLLECTION")

# Step 1.1 - Load the CSV file.
# Superstore files often contain special characters, so if the normal
# UTF-8 encoding fails we try other common encodings.
if not os.path.exists(DATA_FILE):
    print(f"ERROR: Dataset not found at:\n  {DATA_FILE}")
    print("Put 'Sample - Superstore.csv' inside the 'data' folder and run again.")
    sys.exit(1)

df = None
for encoding in ["utf-8", "cp1252", "latin-1"]:
    try:
        df = pd.read_csv(DATA_FILE, encoding=encoding)
        show(f"File loaded successfully (encoding: {encoding}).")
        break
    except UnicodeDecodeError:
        continue
    except Exception as error:
        print(f"ERROR while reading the file: {error}")
        sys.exit(1)

if df is None:
    print("ERROR: Could not read the file with any supported encoding.")
    sys.exit(1)

# Step 1.2 - First 5 and last 5 records.
show("\nFirst 5 records:")
show(df.head().to_string())
show("\nLast 5 records:")
show(df.tail().to_string())

# Step 1.3 - Shape = (number of rows, number of columns).
rows, cols = df.shape
show(f"\nTotal rows    : {rows:,}")
show(f"Total columns : {cols}")

# Step 1.4 - Column names (we read the REAL names from the file).
show("\nColumn names:")
for number, name in enumerate(df.columns, start=1):
    show(f"  {number:2d}. {name}")

# Step 1.5 - Data types.
show("\nData types:")
show(df.dtypes.to_string())

# Step 1.6 - Make sure the columns this project needs really exist.
# If one is missing we stop and show the real names instead of guessing.
required_columns = [
    "Order ID", "Order Date", "Customer ID", "Segment", "State", "Region",
    "Category", "Sub-Category", "Product Name", "Sales", "Profit",
]
missing_required = [c for c in required_columns if c not in df.columns]
if missing_required:
    print(f"\nERROR: These needed columns were not found: {missing_required}")
    print("Columns in your file are:", list(df.columns))
    print("Edit 'required_columns' and the column names in this script to match.")
    sys.exit(1)

# ======================================================================
# PART 2: DATA PREPROCESSING
# ======================================================================
section("PART 2: DATA PREPROCESSING")

# Step 2.1 - Missing values.
missing = df.isnull().sum()
show("Missing values per column:")
show(missing.to_string())
show(f"Total missing values: {int(missing.sum())}")

# Step 2.2 - Duplicate records (rows that are exactly the same).
duplicate_count = int(df.duplicated().sum())
show(f"\nDuplicate rows: {duplicate_count}")

# Step 2.3 - Identify incorrect data types.
# Date columns are stored as plain text, and ID-like numbers
# (Postal Code, Row ID) are not used for maths so they are better as text.
show("\nChecking data types:")
date_columns = [c for c in ["Order Date", "Ship Date"] if c in df.columns]
for column in date_columns:
    show(f"  '{column}' is '{df[column].dtype}' -> should be datetime")
id_like_columns = [c for c in ["Postal Code", "Row ID"] if c in df.columns]
for column in id_like_columns:
    show(f"  '{column}' is '{df[column].dtype}' -> is a code, better as text")

# Step 2.4 - Clean the data.
# a) Remove exact duplicate rows only (nothing else is deleted).
if duplicate_count > 0:
    df = df.drop_duplicates()
    show(f"\nRemoved {duplicate_count} duplicate rows.")
else:
    show("\nNo duplicates found, nothing removed.")


# b) Convert dates. Different Superstore files use different formats
#    (month/day/year, day/month/year or year-month-day), so we try each
#    one and keep the first format that reads EVERY date correctly.
def convert_dates(series):
    for date_format in ["%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d"]:
        converted = pd.to_datetime(series, format=date_format, errors="coerce")
        if converted.isnull().sum() == series.isnull().sum():
            return converted, date_format
    return pd.to_datetime(series, errors="coerce"), "automatic detection"


for column in date_columns:
    df[column], used_format = convert_dates(df[column])
    show(f"Converted '{column}' to datetime (format: {used_format}).")

# c) Convert code-like numbers to text.
for column in id_like_columns:
    df[column] = df[column].astype(str)
    show(f"Converted '{column}' to text.")

# d) Only drop a row if a key value is missing (we keep everything else).
key_columns = ["Order Date", "Sales", "Profit"]
before = len(df)
df = df.dropna(subset=key_columns)
show(f"Rows dropped because a key value was missing: {before - len(df)}")

# e) Create helper columns for time analysis.
df["Year"] = df["Order Date"].dt.year
df["Month"] = df["Order Date"].dt.month
df["Year-Month"] = df["Order Date"].dt.to_period("M")

show("\nData types after cleaning:")
show(df.dtypes.to_string())
show(f"\nClean dataset size: {df.shape[0]:,} rows x {df.shape[1]} columns")

# ======================================================================
# PART 3: EXPLORATORY DATA ANALYSIS (EDA)
# ======================================================================
section("PART 3: EXPLORATORY DATA ANALYSIS")

# 3.1 - Totals
total_sales = df["Sales"].sum()
total_profit = df["Profit"].sum()
profit_margin = total_profit / total_sales * 100
total_orders = df["Order ID"].nunique()
total_customers = df["Customer ID"].nunique()

show(f"Total Sales        : {money(total_sales)}")
show(f"Total Profit       : {money(total_profit)}")
show(f"Overall Margin     : {profit_margin:.2f}%")
show(f"Total Orders       : {total_orders:,}  (unique Order ID)")
show(f"Total Customers    : {total_customers:,}  (unique Customer ID)")
show(f"Average Order Value: {money(total_sales / total_orders)}")

# 3.2 - Category-wise sales and profit
category_summary = df.groupby("Category")[["Sales", "Profit"]].sum()
category_summary["Margin %"] = category_summary["Profit"] / category_summary["Sales"] * 100
category_summary = category_summary.sort_values("Sales", ascending=False)
show("\nCategory-wise Sales and Profit:")
show(category_summary.to_string())

# 3.3 - Sub-category-wise sales (profit added because it is useful)
subcat_summary = df.groupby("Sub-Category")[["Sales", "Profit"]].sum()
subcat_summary = subcat_summary.sort_values("Sales", ascending=False)
show("\nSub-Category-wise Sales (with Profit):")
show(subcat_summary.to_string())

# 3.4 - Region-wise sales and profit
region_summary = df.groupby("Region")[["Sales", "Profit"]].sum()
region_summary["Margin %"] = region_summary["Profit"] / region_summary["Sales"] * 100
region_summary = region_summary.sort_values("Sales", ascending=False)
show("\nRegion-wise Sales and Profit:")
show(region_summary.to_string())

# 3.5 - State-wise sales performance
state_summary = df.groupby("State")[["Sales", "Profit"]].sum()
state_summary = state_summary.sort_values("Sales", ascending=False)
show("\nTop 10 States by Sales:")
show(state_summary.head(10).to_string())
show("\nBottom 5 States by Sales:")
show(state_summary.tail(5).to_string())

# 3.6 - Customer segment analysis
segment_summary = df.groupby("Segment").agg(
    Sales=("Sales", "sum"),
    Profit=("Profit", "sum"),
    Orders=("Order ID", "nunique"),
    Customers=("Customer ID", "nunique"),
)
segment_summary["Sales per Customer"] = segment_summary["Sales"] / segment_summary["Customers"]
segment_summary = segment_summary.sort_values("Sales", ascending=False)
show("\nCustomer Segment Analysis:")
show(segment_summary.to_string())

# 3.7 - Yearly and monthly trends
yearly = df.groupby("Year")[["Sales", "Profit"]].sum()
yearly["Sales Growth %"] = yearly["Sales"].pct_change() * 100
show("\nYearly Sales and Profit:")
show(yearly.to_string())

monthly = df.groupby("Year-Month")["Sales"].sum()
show("\nMonthly Sales (all months):")
show(monthly.to_string())

# Which calendar month sells the most when we add all years together?
month_of_year = df.groupby("Month")["Sales"].sum()
month_of_year.index = [calendar.month_name[m] for m in month_of_year.index]
show("\nSales by calendar month (all years combined):")
show(month_of_year.to_string())

# 3.8 - Most profitable products and categories
product_profit = df.groupby("Product Name")["Profit"].sum().sort_values(ascending=False)
show("\nTop 10 Most Profitable Products:")
show(product_profit.head(10).to_string())
show("\n10 Least Profitable (loss-making) Products:")
show(product_profit.tail(10).to_string())

top_products_sales = df.groupby("Product Name")["Sales"].sum().sort_values(ascending=False).head(10)
show("\nTop 10 Products by Sales:")
show(top_products_sales.to_string())

# ======================================================================
# PART 4: DATA VISUALIZATION
# ======================================================================
section("PART 4: DATA VISUALIZATION")

# Chart 1 - Bar chart: Category-wise Sales
plt.figure(figsize=(8, 5))
ax = sns.barplot(x=category_summary.index, y=category_summary["Sales"],
                 hue=category_summary.index, palette="Blues_d", legend=False)
for bar in ax.patches:
    ax.annotate(f"${bar.get_height():,.0f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center", va="bottom", fontsize=9)
plt.title("Category-wise Sales", fontsize=14, fontweight="bold")
plt.xlabel("Category")
plt.ylabel("Total Sales ($)")
save_chart("01_category_sales_bar.png")

# Chart 2 - Pie chart: Regional Sales
plt.figure(figsize=(7, 7))
plt.pie(region_summary["Sales"], labels=region_summary.index, autopct="%1.1f%%",
        startangle=90, colors=sns.color_palette("pastel"),
        wedgeprops={"edgecolor": "white"})
plt.title("Regional Sales Share", fontsize=14, fontweight="bold")
save_chart("02_region_sales_pie.png")

# Chart 3 - Line chart: Monthly Sales Trend
plt.figure(figsize=(12, 5))
plt.plot(monthly.index.to_timestamp(), monthly.values, marker="o", color="teal", linewidth=2)
plt.title("Monthly Sales Trend", fontsize=14, fontweight="bold")
plt.xlabel("Month")
plt.ylabel("Total Sales ($)")
plt.grid(True, alpha=0.3)
save_chart("03_monthly_sales_line.png")

# Chart 4 - Bar chart: Profit by Category
plt.figure(figsize=(8, 5))
profit_by_category = category_summary["Profit"].sort_values(ascending=False)
ax = sns.barplot(x=profit_by_category.index, y=profit_by_category.values,
                 hue=profit_by_category.index, palette="Greens_d", legend=False)
for bar in ax.patches:
    ax.annotate(f"${bar.get_height():,.0f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center", va="bottom", fontsize=9)
plt.title("Profit by Category", fontsize=14, fontweight="bold")
plt.xlabel("Category")
plt.ylabel("Total Profit ($)")
save_chart("04_category_profit_bar.png")

# Chart 5 - Count plot: Customer Segments
plt.figure(figsize=(8, 5))
segment_order = df["Segment"].value_counts().index
ax = sns.countplot(data=df, x="Segment", order=segment_order,
                   hue="Segment", palette="Set2", legend=False)
for bar in ax.patches:
    ax.annotate(f"{int(bar.get_height()):,}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center", va="bottom", fontsize=9)
plt.title("Customer Segments (number of order lines)", fontsize=14, fontweight="bold")
plt.xlabel("Segment")
plt.ylabel("Count")
save_chart("05_customer_segment_countplot.png")

# Chart 6 - Bar chart: Top 10 Products by Sales (horizontal so names fit)
plt.figure(figsize=(11, 6))
short_names = [name if len(name) <= 40 else name[:37] + "..." for name in top_products_sales.index]
ax = sns.barplot(x=top_products_sales.values, y=short_names,
                 hue=short_names, palette="viridis", legend=False)
plt.title("Top 10 Products by Sales", fontsize=14, fontweight="bold")
plt.xlabel("Total Sales ($)")
plt.ylabel("Product")
save_chart("06_top10_products_bar.png")

# ======================================================================
# PART 5: BUSINESS INSIGHTS (every number below is calculated from data)
# ======================================================================
section("PART 5: BUSINESS INSIGHTS")

best_region = region_summary["Sales"].idxmax()
best_region_share = region_summary.loc[best_region, "Sales"] / total_sales * 100
best_profit_region = region_summary["Profit"].idxmax()
best_category = category_summary["Profit"].idxmax()
best_category_margin = category_summary.loc[best_category, "Margin %"]
best_margin_category = category_summary["Margin %"].idxmax()
top_state = state_summary["Sales"].idxmax()
top_state_share = state_summary.loc[top_state, "Sales"] / total_sales * 100
best_year = yearly["Sales"].idxmax()
peak_month = month_of_year.idxmax()
top_segment = segment_summary["Sales"].idxmax()
top_segment_share = segment_summary.loc[top_segment, "Sales"] / total_sales * 100
loss_subcats = subcat_summary[subcat_summary["Profit"] < 0]
loss_states = state_summary[state_summary["Profit"] < 0]
best_segment_per_customer = segment_summary["Sales per Customer"].idxmax()

insights = []
insights.append(
    f"Highest-performing region by sales is {best_region} with "
    f"{money(region_summary.loc[best_region, 'Sales'])} ({best_region_share:.1f}% of all sales). "
    f"The region with the highest profit is {best_profit_region}."
)
insights.append(
    f"Most profitable category is {best_category} "
    f"({money(category_summary.loc[best_category, 'Profit'])} profit, "
    f"{best_category_margin:.1f}% margin). "
    f"The category with the best margin is {best_margin_category}."
)

if len(yearly) > 1:
    first_year, last_year = yearly.index.min(), yearly.index.max()
    change = (yearly.loc[last_year, "Sales"] / yearly.loc[first_year, "Sales"] - 1) * 100
    insights.append(
        f"Sales moved from {money(yearly.loc[first_year, 'Sales'])} in {first_year} to "
        f"{money(yearly.loc[last_year, 'Sales'])} in {last_year} ({change:+.1f}%). "
        f"{best_year} was the best sales year. Across all years, {peak_month} "
        f"is the strongest calendar month."
    )
else:
    insights.append(f"Only one year of data exists. {peak_month} is the strongest month.")

insights.append(
    f"The {top_segment} segment brings the most sales ({top_segment_share:.1f}% of total). "
    f"{best_segment_per_customer} customers spend the most per customer "
    f"({money(segment_summary.loc[best_segment_per_customer, 'Sales per Customer'])})."
)
insights.append(
    f"{top_state} is the top state with {money(state_summary.loc[top_state, 'Sales'])} "
    f"({top_state_share:.1f}% of total sales)."
)

if len(loss_subcats) > 0:
    names = ", ".join(loss_subcats.index.tolist())
    insights.append(
        f"Sub-categories making a loss: {names}. "
        f"Combined loss: {money(loss_subcats['Profit'].sum())}. "
        f"These need a review of pricing or costs."
    )
else:
    insights.append("No sub-category is making a loss.")

if len(loss_states) > 0:
    insights.append(
        f"{len(loss_states)} states have negative total profit, the worst being "
        f"{loss_states['Profit'].idxmin()} ({money(loss_states['Profit'].min())})."
    )

# Discount insight only if the column exists in your file.
if "Discount" in df.columns:
    correlation = df["Discount"].corr(df["Profit"])
    high = df[df["Discount"] >= 0.3]["Profit"].sum()
    insights.append(
        f"Discount and profit have a correlation of {correlation:.2f}. "
        f"Orders with discounts of 30% or more have a total profit of {money(high)}."
    )

for number, text in enumerate(insights, start=1):
    show(f"\nInsight {number}: {text}")

# ======================================================================
# PART 6: OUTPUT - FINAL SUMMARY AND CONCLUSION
# ======================================================================
section("PART 6: FINAL PROJECT SUMMARY")

show(f"Dataset analysed   : Sample - Superstore.csv ({df.shape[0]:,} rows)")
show(f"Period covered     : {df['Order Date'].min().date()} to {df['Order Date'].max().date()}")
show(f"Total Sales        : {money(total_sales)}")
show(f"Total Profit       : {money(total_profit)} ({profit_margin:.2f}% margin)")
show(f"Orders / Customers : {total_orders:,} / {total_customers:,}")
show(f"Top region         : {best_region}")
show(f"Top category       : {best_category} (by profit)")
show(f"Top segment        : {top_segment}")
show(f"Charts created     : {len(os.listdir(CHART_DIR))} (folder: charts/)")

section("CONCLUSION")
conclusion = (
    f"The business made {money(total_sales)} in sales and {money(total_profit)} in profit "
    f"({profit_margin:.1f}% margin). {best_region} leads in sales and {best_category} "
    f"earns the most profit. The {top_segment} segment is the largest customer group. "
)
if len(loss_subcats) > 0:
    conclusion += (
        f"However, {len(loss_subcats)} sub-categories lose money, so reviewing their "
        f"discounts and costs is the best opportunity to raise profit."
    )
else:
    conclusion += "No sub-category loses money, so growth should focus on the best regions and segments."
show(conclusion)

# Save everything printed so far into a text file.
summary_path = os.path.join(OUTPUT_DIR, "analysis_summary.txt")
try:
    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("\n".join(report_lines))
    print(f"\nFull report saved to: outputs/analysis_summary.txt")
except OSError as error:
    print(f"Could not save the summary file: {error}")
