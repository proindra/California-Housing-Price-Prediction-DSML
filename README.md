# Predicting California district house values

Given a district's location, income, housing stock, and proximity to the ocean, how closely can we predict its median house value? This project compares three regression models on 20,640 California districts.

**The tuned Random Forest performed best.** Across 4,128 districts set aside for the final test, its predictions differed from the recorded district medians by **$30,812 on average**.

[Explore the executed notebook](ModelTraining.ipynb) · [Follow the data flow](#data-flow-and-model-architecture) · [Compare the models](#model-results) · [Run it locally](#run-it-locally)

## Data flow and model architecture

First, group districts into five median-income bands. Sample about 80% of each band for training and reserve the remaining 20% for the final test. The band determines which rows enter each group and is then discarded.

```mermaid
flowchart TD
    csv["housing.csv · 20,640 districts"] --> split["Split by median-income band"]
    split --> train["80% training · 16,512 districts"]
    split --> test["20% held out · 4,128 districts"]

    train --> compare["Compare three pipelines on the same five folds"]
    compare --> select["Select by mean validation RMSE"]
    select --> tune["Tune Random Forest with GridSearchCV"]
    tune --> fit["Refit the winning pipeline on all training districts"]

    fit --> predict["Predict district median values in USD"]
    test -->|Nine predictors| predict
    predict --> evaluate["Calculate R², MAE, MSE, and RMSE"]
    test -->|Recorded median house values| evaluate
```

**Inside each model pipeline**, the nine raw predictors take two paths through a `ColumnTransformer`. The district's `median_house_value` supplies the training label. Each fold learns its medians, scaling parameters, and category list from that fold's training rows.

```mermaid
flowchart TD
    X["Nine district predictors"] --> num["Eight numerical columns"]
    X --> cat["ocean_proximity"]
    num --> impute["Fill missing values with column medians"]
    impute --> scale["StandardScaler"]
    cat --> encode["OneHotEncoder"]
    scale --> matrix["Combined numerical feature matrix"]
    encode --> matrix
    matrix --> linear["Linear Regression"]
    matrix --> tree["Decision Tree"]
    matrix --> forest["Random Forest"]
```

The final model uses 13 inputs per district, comprising eight scaled values and five ocean-proximity indicators. The feature-importance plot uses those same 13 column names.

## Model results

Each model used the same five training folds. In each round, four folds trained the pipeline and the fifth scored its predictions. The table shows the average across rounds. Higher R² indicates a better fit. Lower error is better on the other three measures.

| Model | R² | MAE (USD) | MSE (billion USD²) | RMSE (USD) |
|---|---:|---:|---:|---:|
| Linear Regression | 0.6417 | 49,980.45 | 4.795776 | 69,240.62 |
| Decision Tree | 0.6431 | 43,321.59 | 4.774667 | 69,084.70 |
| Random Forest | 0.8122 | 32,517.06 | 2.514065 | 50,125.91 |
| **Tuned Random Forest** | **0.8169** | **32,328.06** | **2.450165** | **49,487.53** |

**Why the forest won.** The 100-tree Random Forest had the lowest baseline root mean squared error (RMSE), a measure in dollars that gives larger misses more weight. GridSearchCV tested four combinations of feature sampling and minimum leaf size. The best settings (`max_features=0.7`, `min_samples_leaf=2`) reduced validation RMSE by another $638.38. The split, shuffled folds, and randomized models used seed 42.

**Final test.** After refitting on all 16,512 training districts, the tuned forest scored **0.8335 R²**, **$30,812.13 mean absolute error (MAE)**, **2.170247 billion USD² mean squared error (MSE)**, and **$46,585.91 RMSE** on the reserved districts.

## Dataset

The included [housing.csv](housing.csv) contains 20,640 districts with nine predictors and one target.

| Columns | Description |
|---|---|
| `longitude`, `latitude` | District coordinates |
| `housing_median_age` | Median age of housing in the district |
| `total_rooms`, `total_bedrooms` | District room and bedroom counts |
| `population`, `households` | District population and household counts |
| `median_income` | Median income in tens of thousands of dollars |
| `ocean_proximity` | One of five ocean proximity categories |
| `median_house_value` | Target, the district median house value in USD |

Only `total_bedrooms` has missing data (207 rows). Recorded median house values reach a ceiling of $500,001, so the actual-versus-predicted plot has a vertical band at the upper end.

## Run it locally

From a terminal with Git and Python installed, clone the repository and open its directory.

```bash
git clone https://github.com/proindra/California-Housing-Price-Prediction-DSML.git
cd California-Housing-Price-Prediction-DSML
```

In an active Python environment, install the versions used for the saved run (Python 3.14.6) and launch the training notebook.

```bash
python -m pip install numpy==2.4.6 pandas==3.0.3 matplotlib==3.11.0 scikit-learn==1.9.0 notebook==7.5.7
python -m notebook ModelTraining.ipynb
```

Choose **Run All Cells**. The notebook reads the included CSV and runs independently of the earlier notebooks. Its four plots show how the models compare, how predictions track actual values, where the final model overpredicts or underpredicts, and which inputs the forest uses most.

## Notebook guide

| Notebook | Contents |
|---|---|
| [Analyzingthedata.ipynb](Analyzingthedata.ipynb) | Summary statistics, missing values, and distributions |
| [Creating-a-Test-Set.ipynb](Creating-a-Test-Set.ipynb) | Introductory random split example |
| [CreatingaTestSet.ipynb](CreatingaTestSet.ipynb) | Random splitting and income-based stratification |
| [Visualizingthedata-Copy1.ipynb](Visualizingthedata-Copy1.ipynb) | Geographic scatter plots and feature correlations |
| [further_processing.ipynb](further_processing.ipynb) | Separation of training features and labels |
| [HandlingCategoricalAttributes.ipynb](HandlingCategoricalAttributes.ipynb) | Median imputation and one-hot encoding examples |
| [ModelTraining.ipynb](ModelTraining.ipynb) | Standalone regression workflow, evaluation tables, and four diagnostic plots |

## Author

**Prajwal**  
Aspiring Data Scientist | Passionate about turning raw data into actionable insights

> *"Data is the new oil — but only if you know how to refine it."*

Inspired by *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* by Aurélien Géron.
