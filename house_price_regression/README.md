
# House Price Prediction Using Machine Learning

## Project Overview

This project develops a machine learning regression model to predict house prices using the Kaggle House Prices dataset.

The project compares a Random Forest Regression model against a baseline model that always predicts the mean house price.

## Dataset

**Source:** Kaggle - House Prices: Advanced Regression Techniques

**Dataset Link:** [Download from Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)

**Target Variable:** `SalePrice`

The dataset contains 79 explanatory features describing residential houses.

## Project Structure

```text
house_price_regression/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── data_description.txt
│   └── sample_submission.csv
│
├── outputs/
│
├── main.py
├── requirements.txt
└── README.md
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Machine Learning Models

### 1. Baseline Model

Dummy Regressor with mean strategy.

It predicts the average house price from the training dataset for every test sample.

### 2. Random Forest Regressor

An ensemble machine learning algorithm that combines multiple decision trees to predict house prices.

## Data Preprocessing

- Missing numerical values are filled using the median.
- Missing categorical values are filled using the most frequent value.
- Categorical features are converted using One-Hot Encoding.
- Dataset is split into 80% training and 20% testing.

## Evaluation Metrics

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted prices.

### Root Mean Squared Error (RMSE)

Measures prediction error while giving larger errors more importance.

### R-squared (R2)

Measures how well the model explains variations in house prices.

## Model Comparison

Both models are evaluated using:

- MAE
- RMSE
- R-squared score

The Random Forest model is compared against the mean baseline to evaluate its predictive performance.

## Visualizations

1. Actual vs Predicted House Prices
2. Top 15 Important Features

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python main.py
```

## Output Files

The project generates:

```text
outputs/
│
├── model_comparison.csv
├── predictions.csv
├── actual_vs_predicted.png
└── feature_importance.png
```

## Conclusion

This project demonstrates a complete regression workflow, including data preprocessing, model training, baseline comparison, model evaluation, and visualization.
