# Python Beginner Practice

A collection of beginner-friendly Python projects covering core programming, command-line applications, chatbots, data analysis, visualization, machine learning, and API development.

## Projects

| Project | Topics | Description |
| --- | --- | --- |
| [Greet_bot](Greet_bot/) | Input, strings, `time` | Greets the user and welcomes them to Python. |
| [Calculator](Calculator/) | Functions, loops, file I/O | Performs arithmetic operations and saves calculation history. |
| [Console_chatbot](Console_chatbot/) | Lists, dictionaries, keyword matching | Answers simple questions and summarizes student marks. |
| [Chat_bot](Chat_bot/) | Classes, JSON, CSV, environment variables | A persistent chatbot with saved history and student analysis. |
| [pandas_Practice](pandas_Practice/) | pandas, cleaning, grouping | Cleans student-performance data and creates summaries. |
| [EDA Titanic](EDA%20%20Titanic/) | pandas, NumPy, seaborn, matplotlib | Performs exploratory analysis and visualizes Titanic survival patterns. |
| [classification_comparison](classification_comparison/) | Classification, pipelines, model comparison | Compares logistic regression, decision tree, and random forest classifiers. |
| [house_price_regression](house_price_regression/) | Regression, pipelines, model comparison | Compares a mean baseline with random forest house-price prediction. |
| [ml_model_api_deployment](ml_model_api_deployment/) | Machine learning, Scikit-learn Pipeline, FastAPI, Joblib | Compares classification models, saves the best pipeline, and deploys Titanic survival predictions through a REST API. |
| [text_classifier_api](text_classifier_api/) | NLP, TF-IDF, Naive Bayes, FastAPI | Trains an SMS spam classifier and serves Ham/Spam predictions through a REST API. |

## General Requirements

- Python 3.14 or newer for the newer data and machine-learning projects.
- pandas
- NumPy
- matplotlib
- seaborn
- scikit-learn
- python-dotenv
- FastAPI
- Uvicorn
- Joblib

The beginner console projects require only the Python standard library unless they use `python-dotenv`.

Install shared packages with:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn python-dotenv
```

The API deployment project additionally requires FastAPI, Uvicorn, and Joblib.

Install its dependencies from its own directory:

```bash
cd ml_model_api_deployment
uv sync
```

The machine-learning projects use `pyproject.toml`, `uv.lock`, and a local virtual environment.

On Windows, run them with `uv`.

## Getting Started

Clone the repository and enter the project directory from a terminal:

```bash
git clone https://github.com/jinesh-06/python-beginner-project.git
cd python-beginner-project
```

Run each project from its own directory because many scripts use relative paths for data files and output folders.

## Greeting Bot

```bash
cd Greet_bot
python greet_bot.py
```

Enter a name when prompted. If the name is blank, the program prints a missing-name message.

## Calculator

```bash
cd Calculator
python Calculator.py
```

Available operations:

- Addition
- Subtraction
- Multiplication
- Division
- Exponentiation
- Modulus
- View calculation history
- Clear calculation history
- Exit

Calculation history is written to `calculation_history.txt` in the directory where the script is run.

## Console Chatbot

```bash
cd Console_chatbot
python chatbot.py
```

The chatbot recognizes greetings and help commands, answers basic Python questions, and summarizes a built-in student marks list. Enter `bye` to end the conversation.

## Persistent Chatbot

```bash
cd Chat_bot
python main.py
```

Commands:

- `history` - Display previous chat messages.
- `students` - Analyze `students.csv`.
- `bye` - End the conversation.

Chat history is saved in `chat_history.json`.

Configure the chatbot name with `Chat_bot/.env`:

```text
BOT_NAME=PythonBot
```

The CSV must contain these columns:

```text
name,python,math,english
```

## Pandas Practice

```bash
cd pandas_Practice
python main.py
```

This project loads `Dataset/StudentsPerformance.csv`, removes duplicate rows, reports missing values, creates an average score and performance category, calculates grouped averages, and saves `clean.csv`.

## Titanic EDA

```bash
cd "EDA  Titanic"
python main.py
```

The script loads `data/train.csv` and:

- Shows dataset structure and quality checks.
- Calculates summary statistics.
- Visualizes survival, gender, age, passenger class, fare, and family size.
- Creates a correlation heatmap.
- Prints focused observations based on the analysis.

Plots are displayed interactively by matplotlib or seaborn.

## Classification Model Comparison

```bash
cd classification_comparison
uv run python main.py
```

The project loads `dataset/Titanic-Dataset.csv`, preprocesses numeric and categorical features, and compares:

- Logistic regression
- Decision tree classifier
- Random forest classifier

It prints accuracy, precision, recall, and F1 score, then displays a confusion matrix and a model-comparison chart.

## House Price Regression

```bash
cd house_price_regression
uv run python main.py
```

The script loads `data/train.csv`, preprocesses numeric and categorical features, compares mean-baseline and random forest models, and writes the following files to `outputs/`:

- `model_comparison.csv`
- `predictions.csv`
- `actual_vs_predicted.png`
- `feature_importance.png`

It also prints model metrics, including MAE, RMSE, and R2 score.

## ML Model API Deployment

This project develops and deploys a Titanic Survival Prediction model using Machine Learning and FastAPI.

### Machine Learning Models

Three classification algorithms are compared:

- Logistic Regression
- Decision Tree
- Random Forest

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 score

The best-performing model is automatically selected based on F1 score.

### Machine Learning Pipeline

The selected model is wrapped in a Scikit-learn Pipeline that handles:

- Missing numerical values using median imputation.
- Numerical feature scaling using StandardScaler.
- Missing categorical values using most frequent imputation.
- Categorical feature encoding using OneHotEncoder.

The complete trained pipeline is saved as `model.joblib` using Joblib.

### Dataset

The project uses the Titanic dataset.

Dataset files:

- `train.csv` - Model training and evaluation.
- `test.csv` - Separate test dataset.
- `gender_submission.csv` - Sample submission file.

Target column: `Survived`

- `0` - Did not survive.
- `1` - Survived.

### Project Setup

Navigate to the project directory:

```bash
cd ml_model_api_deployment
```

Install dependencies:

```bash
uv sync
```

### Train the Model

```bash
uv run python train.py
```

This command trains the three classification models, compares their performance, selects the best model, and generates `model.joblib`.

### Start FastAPI

```bash
uv run uvicorn main:app --reload --port 8000
```

The API runs at:

```text
http://127.0.0.1:8000
```

### API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | Check API status |
| POST | `/predict` | Predict passenger survival |

### Swagger UI

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Use Swagger UI to submit passenger information and test predictions.

### Sample Prediction Input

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

### Sample Prediction Output

```json
{
    "prediction": "Survived",
    "confidence": 0.95
}
```

The confidence value is illustrative. Actual predictions depend on the trained model.

The API uses Pydantic for input validation and returns JSON responses containing the prediction and confidence.

## SMS Text Classifier API

```bash
cd text_classifier_api
uv sync
```

Train the TF-IDF and Multinomial Naive Bayes pipeline:

```bash
uv run python train.py
```

The training script cleans `dataset/spam.csv`, evaluates the model, and saves `models/spam_classifier.pkl`.

Start the API:

```bash
uv run uvicorn app:app --reload --port 8000
```

The interactive documentation is available at `http://127.0.0.1:8000/docs`, and the classification endpoint is `POST /classify-text`.

Example request:

```json
{
    "message": "Congratulations! You won a free prize. Claim now!"
}
```

Example response:

```json
{
    "message": "Congratulations! You won a free prize. Claim now!",
    "prediction": "spam",
    "confidence": 0.98
}
```

## Project Structure

```text
python-beginner-project/
│
├── Calculator/
├── Chat_bot/
├── Console_chatbot/
├── Greet_bot/
├── pandas_Practice/
│
├── EDA  Titanic/
│
├── classification_comparison/
│
├── house_price_regression/
│
├── ml_model_api_deployment/
│   ├── data/
│   │   ├── train.csv
│   │   ├── test.csv
│   │   └── gender_submission.csv
│   ├── train.py
│   ├── main.py
│   ├── model.joblib
│   ├── requirements.txt
│   ├── pyproject.toml
│   └── README.md
│
├── text_classifier_api/
│   ├── dataset/
│   │   └── spam.csv
│   ├── models/
│   │   └── spam_classifier.pkl
│   ├── train.py
│   ├── app.py
│   ├── requirements.txt
│   ├── pyproject.toml
│   └── README.md
│
└── README.md
```

## License

This repository is a personal Python practice project. No license is currently specified.

## Author

Jinesh R

AI/ML Student | Python Programmer | Generative AI Enthusiast

- GitHub: [jinesh-06](https://github.com/jinesh-06)
- LinkedIn: [Jinesh R](https://linkedin.com/in/jinesh-r-979319388)
