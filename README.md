# Titanic Survival Prediction

A machine learning classification project that predicts passenger survival on the Titanic using passenger information and demographic features.

## Project Overview

The goal of this project is to build and evaluate machine learning classification models to predict whether a passenger survived the Titanic disaster.

The project covers the complete machine learning workflow, including data inspection, cleaning, exploratory data analysis, feature engineering, model training, evaluation, and prediction.

## Dataset

- **Source:** [Titanic Dataset](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv)
- **Records:** 891 passengers
- **Original Features:** 12
- **Target Variable:** `Survived`
  - `0`: Did not survive
  - `1`: Survived

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib

## Project Structure

```text
titanic-survival-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── titanic_logistic_regression.joblib
│
├── outputs/
│   ├── figures/
│   └── reports/
│
├── src/
│   ├── inspect_data.py
│   ├── clean_data.py
│   ├── eda.py
│   ├── train_model.py
│   ├── compare_models.py
│   ├── analyze_model.py
│   ├── cross_validation.py
│   ├── save_model.py
│   └── predict.py
│
├── .gitignore
└── README.md
```

## Data Analysis

The initial dataset contains 891 passenger records and 12 columns.

Important data quality findings:

- 177 missing values in `Age`
- 687 missing values in `Cabin`
- 2 missing values in `Embarked`
- No duplicate records

### Exploratory Data Analysis

#### Survival by Sex

![Survival by Sex](outputs/figures/survival_by_sex.png)

#### Survival by Passenger Class

![Survival by Class](outputs/figures/survival_by_class.png)

#### Age Distribution

![Age Distribution](outputs/figures/age_distribution.png)

#### Survival by Family Size

![Survival by Family Size](outputs/figures/survival_by_family_size.png)

## Feature Engineering

The following features were created:

| Feature | Description |
|---|---|
| `Title` | Extracted passenger title from name |
| `Deck` | Extracted deck letter from cabin |
| `FamilySize` | Total family members aboard |
| `IsAlone` | Whether the passenger traveled alone |

Irrelevant identifier and text columns were removed before model training.

Missing values were handled using `SimpleImputer` inside the preprocessing pipeline.

## Model Training and Comparison

Three classification algorithms were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest

All models used the same stratified train-test split (80% training, 20% testing).

### Model Comparison Results

| Model | Train Accuracy | Test Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 83.99% | **83.80%** | 81.25% | **75.36%** | **78.20%** |
| Decision Tree | 85.53% | 78.77% | 81.63% | 57.97% | 67.80% |
| Random Forest | 85.11% | 82.12% | 79.37% | 72.46% | 75.76% |

Logistic Regression achieved the best overall test performance among the evaluated models.

### Confusion Matrix

![Confusion Matrix](outputs/figures/confusion_matrix.png)

## Cross-Validation

Stratified 5-Fold Cross-Validation was used to evaluate the stability of Logistic Regression.

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Accuracy | 82.38% | 1.46% |
| Precision | 77.77% | 0.94% |
| Recall | 75.70% | 5.08% |
| F1 Score | 76.64% | 2.79% |

The cross-validation results indicate relatively stable model performance across different data splits.

## Feature Analysis

Logistic Regression coefficients were analyzed to understand how encoded features influence model predictions.

![Feature Coefficients](outputs/figures/feature_coefficients.png)

Positive coefficients shift the model prediction toward survival, while negative coefficients shift it toward non-survival. These coefficients describe learned associations, not causal relationships.

The complete coefficient report is available at:

`outputs/reports/feature_coefficients.csv`

## Prediction

The final Logistic Regression pipeline was trained on the full dataset and saved using Joblib.

Model location:

`models/titanic_logistic_regression.joblib`

A prediction script is included:

```bash
python3 src/predict.py
```

The script loads the saved model, processes a sample passenger record, and returns a predicted class and class probabilities.

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/titanic-survival-prediction.git
cd titanic-survival-prediction
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib scikit-learn joblib
```

### 4. Run the project

```bash
python3 src/inspect_data.py
python3 src/clean_data.py
python3 src/eda.py
python3 src/train_model.py
python3 src/compare_models.py
python3 src/cross_validation.py
python3 src/predict.py
```

## Limitations

- The dataset is relatively small.
- Model performance depends on the selected features and train-test split.
- Rare categorical values may produce unstable coefficient estimates.
- Cross-validation was used to assess model stability, but extensive hyperparameter optimization was not performed.

## Author

**AmirNick**

Machine Learning Portfolio Project