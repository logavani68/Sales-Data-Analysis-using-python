# Sales Data Analysis and Visualization Using Python

Analysis of the Sample - Superstore dataset to find which regions, categories, segments and products drive sales and profit.

**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, VS Code

## Project Structure

```
sales-data-analysis/
├── data/
│   └── Sample - Superstore.csv     <- you add this file
├── charts/                         <- created automatically (6 PNG charts)
├── outputs/
│   └── analysis_summary.txt        <- created automatically
├── main.py                         <- the complete analysis script
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

1. Install libraries: `pip install -r requirements.txt`
2. Place `Sample - Superstore.csv` inside the `data` folder.
3. Run: `python main.py`

## What the Script Does

1. **Data Collection** - loads the CSV, shows first/last 5 rows, shape, all column names, data types.
2. **Preprocessing** - checks missing values and duplicates, converts date columns to datetime, converts code columns (Postal Code, Row ID) to text.
3. **EDA** - totals, category / sub-category / region / state / segment analysis, yearly and monthly trends, top products.
4. **Visualization** - 6 charts saved in `charts/`.
5. **Business Insights** - generated from the real calculated results.
6. **Output** - final summary and conclusion printed and saved to `outputs/analysis_summary.txt`.

## Charts

| File | Chart |
|---|---|
| 01_category_sales_bar.png | Category-wise sales |
| 02_region_sales_pie.png | Regional sales share |
| 03_monthly_sales_line.png | Monthly sales trend |
| 04_category_profit_bar.png | Profit by category |
| 05_customer_segment_countplot.png | Customer segments |
| 06_top10_products_bar.png | Top 10 products by sales |

## Key Findings

Run the script and paste your own results here (see the "Business Insights" section of the output).
