# Titanic Survival Prediction API

## Project Overview

This project uses Machine Learning to predict whether a passenger survived the Titanic disaster based on passenger information.

Three classification algorithms are trained and evaluated. The best-performing model is selected based on its F1-score and saved using Joblib.

The trained model is deployed using FastAPI, allowing users to make predictions through a REST API.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- FastAPI
- Pydantic
- Joblib
- Uvicorn

## Dataset

The project uses the Titanic Survival Prediction dataset.

### Dataset Files

- `train.csv` - Training dataset.
- `test.csv` - Test dataset.
- `gender_submission.csv` - Sample prediction submission.

### Features Used

| Feature | Description |
| --- | --- |
| Pclass | Passenger ticket class |
| Sex | Passenger gender |
| Age | Passenger age |
| SibSp | Number of siblings/spouses aboard |
| Parch | Number of parents/children aboard |
| Fare | Passenger ticket fare |
| Embarked | Port of embarkation |

**Target Variable:** `Survived`

- `0` - Did not survive.
- `1` - Survived.

## Machine Learning Models

Three classification algorithms are compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest

### Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score

The model with the highest F1-score is selected automatically.

## Machine Learning Pipeline

The project uses a Scikit-learn Pipeline with the following preprocessing steps:

1. Missing numerical values are filled using median imputation.
2. Numerical features are standardized using StandardScaler.
3. Missing categorical values are filled using the most frequent value.
4. Categorical features are encoded using OneHotEncoder.
5. The selected classification model makes predictions.

The complete trained pipeline is saved as `model.joblib`.

## Project Structure

```text
ml_model_api_deployment/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
│
├── train.py
├── main.py
├── model.joblib
├── requirements.txt
├── README.md
│
├── pyproject.toml
└── uv.lock
```

## Installation

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the Project Directory

```bash
cd ml_model_api_deployment
```

### 3. Install Dependencies

Using uv:

```bash
uv sync
```

Alternatively, using pip:

```bash
pip install -r requirements.txt
```

## Train the Model

Run the following command:

```bash
uv run python train.py
```

The training script performs the following operations:

- Loads the Titanic dataset.
- Preprocesses numerical and categorical features.
- Splits the dataset into training and testing sets.
- Trains three classification models.
- Evaluates model performance.
- Compares the F1-scores.
- Selects the best-performing model.
- Saves the complete Pipeline as `model.joblib`.

## Run the FastAPI Application

Start the API server using:

```bash
uv run uvicorn main:app --reload --port 8000
```

The API will be available at:

```text
http://127.0.0.1:8000
```

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | Check API status |
| POST | `/predict` | Predict passenger survival |

## Swagger UI Documentation

FastAPI provides interactive API documentation through Swagger UI.

Open the following URL in your browser:

```text
http://127.0.0.1:8000/docs
```

You can use Swagger UI to test the prediction endpoint without writing additional client code.

## Prediction Example

### Request

**Method:** POST

**Endpoint:** `/predict`

Example JSON input:

```json
{
    "Pclass": 1,
    "Sex": "female",
    "Age": 25,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 80.0,
    "Embarked": "S"
}
```

### Response

Example JSON output:

```json
{
    "prediction": "Survived",
    "confidence": 0.95
}
```

The confidence value above is illustrative. Actual results depend on the trained model.

## Input Validation

Pydantic is used to validate incoming passenger information.

The API checks:

- Passenger class must be between 1 and 3.
- Gender must be `male` or `female`.
- Age must be a valid positive number or null.
- SibSp and Parch must be non-negative integers.
- Fare must be non-negative.
- Embarked must be `C`, `Q`, `S`, or null.

Invalid input returns an HTTP `422 Unprocessable Entity` response.

## Model Deployment

The trained Scikit-learn Pipeline is serialized using Joblib and saved as `model.joblib`.

FastAPI loads this model when the application starts.

When a prediction request is received:

1. The API validates the passenger information.
2. The input is converted into a Pandas DataFrame.
3. The trained Pipeline preprocesses the input.
4. The classification model predicts passenger survival.
5. Prediction confidence is calculated using prediction probabilities.
6. The API returns the result as JSON.

## Future Improvements

- Develop a frontend interface for passenger predictions.
- Deploy the API to a cloud platform.
- Add model performance visualizations.
- Improve model performance using hyperparameter tuning.
- Add automated API testing using Pytest.
- Implement model monitoring.

## Author

Jinesh R

Python Programmer | AI & ML Enthusiast | Generative AI Developer

## Project Summary

This project demonstrates the complete Machine Learning workflow, including data preprocessing, model training, model comparison, Pipeline creation, model serialization, and REST API deployment using FastAPI.
