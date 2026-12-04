# Python Beginner Practice

A collection of beginner-friendly Python projects covering core Python,
terminal applications, chatbots, data analysis, visualization, and machine
learning.

## Projects

| Project | Topics | Description |
| --- | --- | --- |
| [`Greet_bot`](Greet_bot) | Input, strings, `time` | Greets the user and welcomes them to Python. |
| [`Calculator`](Calculator) | Functions, loops, file I/O | Performs arithmetic operations and saves calculation history. |
| [`Console_chatbot`](Console_chatbot) | Lists, dictionaries, keyword matching | A console chatbot that also summarizes student marks. |
| [`Chat_bot`](Chat_bot) | Classes, JSON, CSV, environment variables | A persistent chatbot with chat history and detailed student analysis. |
| [`pandas_Practice`](pandas_Practice) | pandas, data cleaning, grouping | Cleans student performance data and calculates averages and categories. |
| [`EDA  Titanic`](EDA%20%20Titanic) | pandas, NumPy, seaborn, matplotlib | Explores the Titanic dataset and analyzes factors related to survival. |
| [`house_price_regression`](house_price_regression) | Scikit-learn, pipelines, regression | Compares a baseline model with random forest house-price prediction. |

## Requirements

- Python 3.10 or newer
- pandas
- NumPy
- matplotlib
- seaborn
- scikit-learn
- python-dotenv

Install the shared dependencies:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn python-dotenv
```

For the house-price project, its local requirements file can also be used:

```bash
cd house_price_regression
python -m pip install -r requirements.txt
```

## Getting Started

Clone the repository and enter the project directory:

```bash
git clone https://github.com/jinesh-06/python-beginner-project.git
cd python-beginner-project
```

Run each project from its own directory unless noted otherwise.

## Greeting Bot

```bash
cd Greet_bot
python greet_bot.py
```

Enter a name when prompted. An empty name displays a missing-name message.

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

Calculation history is written to `calculation_history.txt` in the directory
where the script is run.

## Console Chatbot

```bash
cd Console_chatbot
python chatbot.py
```

The chatbot recognizes greetings and help commands, answers a few Python
questions, and can summarize a built-in student marks list. Enter `bye` to
finish the conversation.

## Persistent Chatbot

```bash
cd Chat_bot
python main.py
```

Commands:

- `history` - display previous chat messages
- `students` - analyze `students.csv`
- `bye` - end the conversation

Chat history is saved in `chat_history.json`. Configure the chatbot name with
`Chat_bot/.env`:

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

This project loads `Dataset/StudentsPerformance.csv`, removes duplicate rows,
reports missing values, creates an average score and performance category,
calculates grouped averages, and saves `clean.csv`.

## Titanic EDA

```bash
cd "EDA  Titanic"
python main.py
```

The script loads `data/train.csv` and:

- Shows dataset structure and quality checks
- Calculates summary statistics
- Visualizes survival, gender, age, class, fare, and family size
- Creates a correlation heatmap
- Selects features for a future survival-prediction task

Plots are displayed interactively by matplotlib or seaborn.

## House Price Regression

```bash
cd house_price_regression
python main.py
```

The script loads `data/train.csv`, preprocesses numeric and categorical
features, compares mean-baseline and random forest models, and writes the
following files to `outputs/`:

- `model_comparison.csv`
- `predictions.csv`
- `actual_vs_predicted.png`
- `feature_importance.png`

It also prints model metrics, including MAE, RMSE, and R2 score.

## Project Structure

```text
python-beginner-project/
|-- Calculator/
|   `-- Calculator.py
|-- Chat_bot/
|   |-- chatbot.py
|   |-- main.py
|   |-- students.csv
|   `-- .env
|-- Console_chatbot/
|   `-- chatbot.py
|-- Greet_bot/
|   `-- greet_bot.py
|-- pandas_Practice/
|   |-- main.py
|   |-- clean.csv
|   `-- Dataset/
|       `-- StudentsPerformance.csv
|-- EDA  Titanic/
|   |-- main.py
|   `-- data/
|       |-- train.csv
|       |-- test.csv
|       `-- gender_submission.csv
|-- house_price_regression/
|   |-- main.py
|   |-- requirements.txt
|   |-- data/
|   |   |-- train.csv
|   |   |-- test.csv
|   |   |-- sample_submission.csv
|   |   `-- data_description.txt
|   `-- outputs/
|       |-- predictions.csv
|       `-- model_comparison.csv
`-- README.md
```

## License

This repository is a personal Python practice project. No license is currently
specified.
