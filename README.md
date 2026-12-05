# Python Beginner Practice

A collection of beginner-friendly Python projects covering core programming,
command-line applications, chatbots, data analysis, visualization, and machine
learning.

## Projects

| Project | Topics | Description |
| --- | --- | --- |
| [`Greet_bot`](Greet_bot/) | Input, strings, `time` | Greets the user and welcomes them to Python. |
| [`Calculator`](Calculator/) | Functions, loops, file I/O | Performs arithmetic operations and saves calculation history. |
| [`Console_chatbot`](Console_chatbot/) | Lists, dictionaries, keyword matching | Answers simple questions and summarizes student marks. |
| [`Chat_bot`](Chat_bot/) | Classes, JSON, CSV, environment variables | A persistent chatbot with saved history and student analysis. |
| [`pandas_Practice`](pandas_Practice/) | pandas, cleaning, grouping | Cleans student-performance data and creates summaries. |
| [`EDA  Titanic`](EDA%20%20Titanic/) | pandas, NumPy, seaborn, matplotlib | Performs exploratory analysis and visualizes Titanic survival patterns. |
| [`classification_comparison`](classification_comparison/) | Classification, pipelines, model comparison | Compares logistic regression, decision tree, and random forest classifiers. |
| [`house_price_regression`](house_price_regression/) | Regression, pipelines, model comparison | Compares a mean baseline with random forest house-price prediction. |

## General Requirements

- Python 3.14 or newer for the newer data and machine-learning projects
- pandas
- NumPy
- matplotlib
- seaborn
- scikit-learn
- python-dotenv

The beginner console projects require only the Python standard library unless
they are using `python-dotenv`. Install shared packages with:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn python-dotenv
```

The machine-learning folders also include `pyproject.toml`, `uv.lock`, and a
local virtual environment. On Windows, run them with `uv`:

```bash
cd classification_comparison
uv run python main.py
```

## Getting Started

Clone the repository and enter the project directory from a terminal:

```bash
git clone https://github.com/jinesh-06/python-beginner-project.git
cd python-beginner-project
```

Run each project from its own directory because many scripts use relative paths
for data files and output folders.

## Greeting Bot

```bash
cd Greet_bot
python greet_bot.py
```

Enter a name when prompted. If the name is blank, the program prints a
missing-name message.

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

The chatbot recognizes greetings and help commands, answers basic Python
questions, and summarizes a built-in student marks list. Enter `bye` to end
the conversation.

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
- Visualizes survival, gender, age, passenger class, fare, and family size
- Creates a correlation heatmap
- Prints focused observations based on the analysis

Plots are displayed interactively by matplotlib or seaborn.

## Classification Model Comparison

```bash
cd classification_comparison
uv run python main.py
```

The project loads `dataset/Titanic-Dataset.csv`, preprocesses numeric and
categorical features, and compares:

- Logistic regression
- Decision tree classifier
- Random forest classifier

It prints accuracy, precision, recall, and F1 score, then displays a confusion
matrix and a model-comparison chart.

## House Price Regression

```bash
cd house_price_regression
uv run python main.py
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
├── Calculator/
├── Chat_bot/
├── Console_chatbot/
├── Greet_bot/
├── pandas_Practice/
├── EDA  Titanic/
├── classification_comparison/
├── house_price_regression/
└── README.md
```

## License

This repository is a personal Python practice project. No license is currently
specified.
