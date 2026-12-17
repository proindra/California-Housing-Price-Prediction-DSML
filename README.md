# California Housing Price Analysis and Regression

Predict the median house value of a California district from its location, housing stock, demographics, and proximity to the ocean. The project follows the data from exploratory analysis through model selection and a final held-out evaluation.

Inspired by *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* by Aurélien Géron.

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

## Training and evaluation

1. Reproduce the original 80/20 split with `StratifiedShuffleSplit`. The five income bands use boundaries at 1.5, 3.0, 4.5, and 6.0. They determine the split and are excluded from the features. This leaves 16,512 training districts and 4,128 test districts.
2. Combine median imputation and `StandardScaler` for the eight numerical predictors with `OneHotEncoder(handle_unknown="ignore")` for ocean proximity in a `ColumnTransformer`. Each regressor has its own scikit-learn pipeline, so each validation fold uses preprocessing fitted only on its training rows.
3. Compare ordinary Linear Regression, a Decision Tree, and a 100-tree Random Forest on the same five shuffled training folds. Select the lowest mean validation RMSE. All randomized splits and estimators use seed 42.
4. Tune the winning model with `GridSearchCV` using the same folds, including the baseline settings among the candidates. Refit the best configuration on all training rows and predict the held-out rows once.

## Results

Scores below are means across the five validation folds. MAE and RMSE are in dollars. MSE is in squared dollars, shown in billions. RMSE is averaged per fold, so its square can differ from the mean MSE.

| Model | R² | MAE (USD) | MSE (billion USD²) | RMSE (USD) |
|---|---:|---:|---:|---:|
| Linear Regression | 0.6417 | 49,980.45 | 4.795776 | 69,240.62 |
| Decision Tree | 0.6431 | 43,321.59 | 4.774667 | 69,084.70 |
| Random Forest | 0.8122 | 32,517.06 | 2.514065 | 50,125.91 |
| **Tuned Random Forest** | **0.8169** | **32,328.06** | **2.450165** | **49,487.53** |

The Random Forest won the baseline comparison. The grid tested `max_features` of 1.0 and 0.7 and `min_samples_leaf` of 1 and 2. Using `max_features=0.7` and `min_samples_leaf=2` reduced mean validation RMSE by $638.38 (1.27%).

**Final held-out test.** On 4,128 districts, the tuned forest achieved R² **0.8335**, MAE **$30,812.13**, MSE **2.170247 billion USD²**, and RMSE **$46,585.91**. The MAE means the predicted district median was about $30,812 away from the recorded median on average.

## Installation and execution

From the repository root, with Python and a virtual environment active, install the package versions used for the recorded run (Python 3.14.6).

```bash
python -m pip install numpy==2.4.6 pandas==3.0.3 matplotlib==3.11.0 scikit-learn==1.9.0 notebook==7.5.7
python -m notebook
```

Open **ModelTraining.ipynb** and choose **Run All Cells**. It reads the included CSV directly and can run independently of the exploratory notebooks. The saved outputs include the CV comparison, actual versus predicted prices, residuals against predicted prices, and impurity-based importance for each Random Forest input.

## Author

**Prajwal**  
Aspiring Data Scientist | Passionate about turning raw data into actionable insights

> *"Data is the new oil — but only if you know how to refine it."*
