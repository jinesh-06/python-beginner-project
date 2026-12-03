# Titanic Dataset – Exploratory Data Analysis (EDA)

## Project Overview

This project performs Exploratory Data Analysis (EDA) on the real-world Titanic dataset obtained from Kaggle.

The main objective is to understand passenger information, identify patterns related to survival, analyze relationships between different features, and select important features that can be used to predict passenger survival.

## Dataset

**Source:** [Kaggle – Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/data)

The dataset contains information about passengers aboard the Titanic.

| Dataset               | Records | Description                                   |
| --------------------- | ------: | --------------------------------------------- |
| train.csv             |     891 | Passenger information with survival labels    |
| test.csv              |     418 | Passenger information without survival labels |
| gender_submission.csv |     418 | Sample prediction file                        |

### Important Features

| Feature     | Description                       |
| ----------- | --------------------------------- |
| PassengerId | Unique passenger identifier       |
| Survived    | Survival status (0 = No, 1 = Yes) |
| Pclass      | Passenger ticket class            |
| Name        | Passenger name                    |
| Sex         | Passenger gender                  |
| Age         | Passenger age                     |
| SibSp       | Number of siblings/spouses aboard |
| Parch       | Number of parents/children aboard |
| Ticket      | Ticket number                     |
| Fare        | Passenger ticket fare             |
| Cabin       | Cabin number                      |
| Embarked    | Port of embarkation               |

## Technologies Used

- Python
- Pandas – Data manipulation and analysis
- NumPy – Numerical operations
- Matplotlib – Data visualization
- Seaborn – Statistical data visualization

## Project Structure

```text
EDA Titanic/
│
├── .venv/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
│
├── main.py
├── pyproject.toml
├── uv.lock
└── README.md
```

## Exploratory Data Analysis

The project covers the following analysis:

### 1. Dataset Understanding

- Dataset shape and dimensions
- Column names
- Data types
- First and last five records
- Statistical summary
- Survival distribution

### 2. Data Quality Analysis

- Missing value detection
- Duplicate record detection
- Data type inspection

### 3. Data Visualization

Six visualizations are generated to understand passenger information and survival patterns.

| Chart                       | Purpose                                          |
| --------------------------- | ------------------------------------------------ |
| Survival Distribution       | Compares survived and non-survived passengers    |
| Survival by Gender          | Analyzes survival patterns by gender             |
| Age Distribution            | Studies passenger age distribution               |
| Survival by Passenger Class | Compares survival rates across passenger classes |
| Fare Distribution           | Analyzes ticket fares across passenger classes   |
| Family Size Analysis        | Studies survival rates based on family size      |

Each visualization is followed by a short insight based on the dataset.

### 4. Correlation Analysis

- Generates a Pearson correlation table.
- Creates a correlation heatmap.
- Examines relationships between numerical features.
- Identifies numerical features associated with survival.

### 5. Feature Selection

The following features are selected as potential inputs for a future prediction model:

- Pclass
- Sex
- Age
- SibSp
- Parch
- Fare
- Embarked

Additional engineered features:

- FamilySize
- IsAlone

**Target Variable:** `Survived`

## Expected Outcomes

After completing the analysis, the project provides:

- Understanding of the Titanic dataset.
- Identification of missing values and duplicate records.
- Six data visualizations with insights.
- Correlation table and heatmap.
- Identification of potential prediction features.
- Initial feature engineering for future machine learning.

## Future Improvements

- Handle missing values using suitable imputation techniques.
- Encode categorical variables.
- Perform feature engineering.
- Train classification models such as Logistic Regression and Decision Tree.
- Evaluate model performance using accuracy, precision, recall, and F1-score.
- Generate predictions for the Kaggle test dataset.
