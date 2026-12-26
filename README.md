# General Exploratory Data Analysis

A Python script that gives a quick first look at the numeric columns of a dataset.

## What it does

- **Missing values:** the count and percentage missing in each column
- **Unique values:** the count and percentage of distinct values in each column
- **Correlation:** a Pearson correlation heatmap
- **Distributions:** compares the data with gamma, exponential, Cauchy, normal and uniform distributions, using `fitter`

## Running it

The input data is not included. Change the path in `pd.read_csv()` in `general_eda.py` to your own CSV file, then run the script.

## Status

This is a working script, not a package:

- The functions read the dataset loaded in the script rather than the one passed to them, so they can't be imported and reused as they are.
- The distribution step fits all the numeric columns together, not one at a time.
- `pyproject.toml` lists only some of the required libraries. The script also imports `escape` and `Markup` from `jinja2`, which needs a version older than 3.1.

**Stack:** Python, pandas, seaborn, fitter
