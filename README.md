# California Housing Price Analysis & ML Preprocessing Pipeline

A complete end-to-end data science project demonstrating exploratory data analysis, data visualization, feature engineering, and machine learning preprocessing on the California Housing dataset.

> Inspired by *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* by Aurélien Géron.

---

## Project Overview

This project walks through the full data preparation pipeline required before training a machine learning model — from raw data exploration to a clean, encoded, and split dataset ready for model training. It demonstrates practical skills in **data wrangling**, **statistical analysis**, **data visualization**, and **scikit-learn preprocessing**.

---

## Skills Demonstrated

- **Exploratory Data Analysis (EDA)** — understanding data shape, types, distributions, and missing values
- **Data Visualization** — histograms, scatter plots, geographic maps with population and price overlays
- **Stratified Sampling** — preventing sampling bias using income-based stratification
- **Feature Engineering** — creating income categories for stratified splitting
- **Missing Value Imputation** — median-based imputation with `SimpleImputer`
- **Categorical Encoding** — one-hot encoding with `OneHotEncoder`
- **Train/Test Split** — both random and stratified approaches using scikit-learn

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | ML preprocessing (imputation, encoding, splitting) |
| Jupyter Notebook | Interactive development environment |

---

## Dataset

**Source:** California Housing Dataset (`housing.csv`)  
**Size:** 20,640 records × 10 features

| Feature | Type | Description |
|---|---|---|
| `longitude` / `latitude` | float64 | Geographic coordinates |
| `housing_median_age` | float64 | Median age of houses in the block |
| `total_rooms` / `total_bedrooms` | float64 | Room counts per block |
| `population` / `households` | float64 | Demographic counts per block |
| `median_income` | float64 | Median income (tens of thousands USD) |
| `median_house_value` | float64 | **Target variable** — Median house value (USD) |
| `ocean_proximity` | object | Categorical: distance to ocean |

**Data Quality Note:** `total_bedrooms` contains 207 missing values (~1%) — handled via median imputation.

---

## Project Structure

```
.
├── housing.csv                          # Raw dataset
├── Analyzingthedata.ipynb               # EDA — distributions, statistics, null checks
├── CreatingaTestSet.ipynb               # Stratified + random train/test split
├── Creating-a-Test-Set.ipynb            # Random split exploration
├── Visualizingthedata-Copy1.ipynb       # Geographic & correlation visualizations
├── further_processing.ipynb            # Feature/label separation
└── HandlingCategoricalAttributes.ipynb  # Imputation + One-Hot Encoding
```

---

## Workflow

### Step 1 — Exploratory Data Analysis
- Loaded and inspected the dataset using `df.info()`, `df.describe()`, and `value_counts()`
- Identified data types, null counts, and feature distributions
- Plotted histograms for all 9 numerical features to understand skewness and outliers

### Step 2 — Train/Test Splitting
- Implemented a **custom random shuffle-and-split** function (80/20 split, `seed=42`)
- Identified `median_income` as the most important feature for stratification
- Created income categories using `pd.cut()` and applied **`StratifiedShuffleSplit`** to ensure representative splits
- Validated that income distribution in the test set mirrors the full dataset

### Step 3 — Geographic Visualization
- Plotted latitude vs. longitude to visualize California's housing geography
- Used `alpha=0.2` to reveal population density clusters
- Created a bubble chart with **bubble size = population** and **color = house value** using the `jet` colormap — clearly revealing the coastal price premium

### Step 4 — Feature & Label Separation
- Separated features (`X`) from the target label (`y = median_house_value`)
- Training set: **16,512 samples × 9 features**

### Step 5 — Preprocessing Pipeline
- **Missing Value Imputation:** Applied `SimpleImputer(strategy="median")` to fill 207 missing `total_bedrooms` values
- **Categorical Encoding:** Applied `OneHotEncoder` to `ocean_proximity`, producing 5 binary columns
- Final preprocessed output: **16,512 rows × 5 one-hot encoded columns**

---

## Key Findings

- **Coastal premium is real:** Properties near the ocean (`<1H OCEAN`, `NEAR BAY`, `NEAR OCEAN`) command significantly higher prices
- **Income is the strongest predictor:** `median_income` shows the highest correlation with `median_house_value`
- **Right-skewed features:** `total_rooms`, `total_bedrooms`, `population`, and `households` are heavily skewed — log transformation would be beneficial before modeling
- **Price ceiling effect:** `median_house_value` is capped at $500,001, creating a visible spike in the histogram — a potential issue for regression models
- **Stratified sampling matters:** Random splitting alone can misrepresent income groups; stratified splitting ensures unbiased evaluation

---

## How to Run

### Prerequisites
```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

### Steps
1. Clone or download this repository
2. Place `housing.csv` in the project root directory
3. Launch Jupyter: `jupyter notebook`
4. Run notebooks in the following order:

```
1. Analyzingthedata.ipynb
2. CreatingaTestSet.ipynb
3. Visualizingthedata-Copy1.ipynb
4. further_processing.ipynb
5. HandlingCategoricalAttributes.ipynb
```

---

## What's Next (Future Work)

- Build and evaluate regression models (Linear Regression, Random Forest, XGBoost)
- Apply feature scaling (StandardScaler / MinMaxScaler)
- Engineer new features (e.g., `rooms_per_household`, `bedrooms_per_room`)
- Build a full `Pipeline` using scikit-learn's `Pipeline` and `ColumnTransformer`
- Hyperparameter tuning with `GridSearchCV` / `RandomizedSearchCV`
- Model evaluation using RMSE, MAE, and cross-validation

---

## Author

**Prajwal**  
Aspiring Data Scientist | Passionate about turning raw data into actionable insights  

> *"Data is the new oil — but only if you know how to refine it."*
