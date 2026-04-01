# Titanic Survival Prediction - Supervised Learning Workflow

This repository contains a supervised machine-learning project built around the Titanic dataset. The goal is to predict whether a passenger survived based on structured passenger attributes, while following a clear and reproducible ML workflow from exploratory analysis through model selection and final evaluation.

The project is implemented in a Jupyter notebook and focuses on:
- understanding the dataset,
- selecting informative features,
- tuning a classification model systematically,
- and evaluating performance on a held-out test set.

## Project Goal

The learning problem in this project is a **binary classification** task:
- `1` = passenger survived
- `0` = passenger did not survive

Rather than choosing a model and hyperparameters manually, the project uses a structured supervised-learning flow to compare alternatives and select the best-performing configuration based on cross-validated F1 score.

## Dataset

The project uses two CSV files:
- `titanic_train.csv`
- `titanic_test.csv`

The data is already numerically encoded and includes the following fields:
- `Pclass`
- `Sex`
- `Age`
- `SibSp`
- `Parch`
- `Fare`
- `Embarked`
- `Survived`

`Survived` is the target label. The remaining columns are candidate predictors.

## Repository Structure

```text
ML2/
├── Assignment_supervised_learning_flow.ipynb
├── titanic_train.csv
├── titanic_test.csv
├── requirements.txt
└── README.md
```

## Technology Stack

- `Python`
- `Jupyter Notebook`
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`

Main scikit-learn components used:
- `Pipeline`
- `StandardScaler`
- `GridSearchCV`
- `KNeighborsClassifier`
- `classification_report`
- `confusion_matrix`
- `f1_score`
- `accuracy_score`

## Workflow

The notebook follows a full supervised-learning pipeline:

1. Load the training and test datasets with `pandas`
2. Inspect the data using `head()`, `info()`, and `describe()`
3. Perform exploratory analysis on key features such as `Fare` and `Age`
4. Select a focused set of predictive features
5. Build a `Pipeline` for preprocessing and classification
6. Tune the model with `GridSearchCV`
7. Retrain the best configuration on the full training set
8. Evaluate the final model on the test set

## Exploratory Data Analysis

The project includes a lightweight EDA phase to understand which features are likely to influence survival.

Examples explored in the notebook:
- correlation between `Fare` and survival
- distribution of `Fare` by survival outcome using a boxplot
- relationship between `Age` and survival
- age distribution by survival using `seaborn` histograms

Based on that analysis, the final feature set used for training is:

```python
['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']
```

## Model Selection

The project uses **K-Nearest Neighbors (KNN)** for classification and wraps it in a `Pipeline` so preprocessing and model hyperparameters can be optimized together.

The grid search compares:
- preprocessing:
  - `StandardScaler()`
  - `'passthrough'`
- number of neighbors:
  - `3, 5, 7, 9, 11, 13, 15`
- distance metric:
  - `euclidean`
  - `manhattan`
  - `chebyshev`

Grid search settings:
- `cv=5`
- `scoring='f1'`
- `n_jobs=-1`

This results in:
- `42` parameter combinations
- `210` total model fits

## Best Model

The best cross-validated configuration found in the notebook is:

- preprocessing: `StandardScaler`
- classifier: `KNeighborsClassifier`
- `n_neighbors = 11`
- `metric = 'manhattan'`

Best cross-validation score:

- `F1 Score = 0.7440`

This is important because it shows that scaling improved KNN performance significantly compared with unscaled input.

## Final Test Results

After retraining the best model on the full training set, the notebook evaluates it on the held-out test set.

Reported results:

- `F1 Score: 0.7934`
- `Accuracy: 0.8603`

Classification report:

```text
              precision    recall  f1-score   support

           0       0.89      0.90      0.89       118
           1       0.80      0.79      0.79        61

    accuracy                           0.86       179
   macro avg       0.85      0.84      0.84       179
weighted avg       0.86      0.86      0.86       179
```

The notebook also includes:
- a confusion matrix visualization
- a comparison of predicted vs. actual values
- a manual review of the first 100 predictions, where `90/100` were correct

## Why This Project Matters

This project demonstrates more than basic model training. It shows a structured ML process:
- data inspection before modeling,
- feature selection based on analysis,
- reproducible preprocessing through pipelines,
- metric-driven hyperparameter tuning,
- and final evaluation on unseen test data.

It also improves over a manual trial-and-error approach by using `GridSearchCV` to compare configurations systematically instead of choosing KNN settings by intuition alone.

## How To Run

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Launch Jupyter:

```bash
jupyter notebook
```

4. Open:

```text
Assignment_supervised_learning_flow.ipynb
```

## Files

- `Assignment_supervised_learning_flow.ipynb`
  - full notebook with EDA, model selection, training, and evaluation
- `titanic_train.csv`
  - training data
- `titanic_test.csv`
  - test data
- `requirements.txt`
  - Python dependencies for reproducing the notebook environment
