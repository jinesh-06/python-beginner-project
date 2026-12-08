# SMS Spam Classification API

A Machine Learning project that classifies SMS messages as **Spam** or **Ham** using TF-IDF and Multinomial Naive Bayes. The trained model is deployed using FastAPI to provide real-time text classification through a REST API.

## Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning to identify unwanted SMS messages.

The system takes a text message as input, converts it into numerical features using TF-IDF, and predicts whether the message is spam or ham.

The trained model is exposed through a FastAPI endpoint that can be integrated into chatbot applications.

## Features

- SMS spam detection using Machine Learning.
- Text feature extraction using TF-IDF.
- Multinomial Naive Bayes classification.
- Dataset cleaning and preprocessing.
- Model evaluation using precision, recall, F1-score and accuracy.
- Confusion matrix visualization.
- Model serialization using Joblib.
- REST API development using FastAPI.
- Interactive API testing using Swagger UI.

## Technologies Used

| Technology | Purpose |
| --- | --- |
| Python | Programming language |
| Pandas | Dataset loading and cleaning |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| Multinomial Naive Bayes | Classification algorithm |
| Matplotlib | Data visualization |
| Seaborn | Confusion matrix visualization |
| Joblib | Model serialization |
| FastAPI | REST API development |
| Uvicorn | ASGI server |

## Dataset

**Dataset:** SMS Spam Collection Dataset

**Source:** [Kaggle - SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

The dataset contains SMS messages classified into two categories:

| Label | Description |
| --- | --- |
| ham | Normal messages |
| spam | Unwanted messages |

The original CSV file contains the following important columns:

| Column | Description |
| --- | --- |
| v1 | Message classification label |
| v2 | SMS message content |

The project renames these columns to `label` and `message` for easier processing.

## Project Structure

```text
text_classifier_api/
│
├── dataset/
│   └── spam.csv
│
├── models/
│   └── spam_classifier.pkl
│
├── train.py
├── app.py
├── requirements.txt
└── README.md
```

## Machine Learning Workflow

1. Load the SMS Spam Collection dataset.
2. Select the required columns.
3. Handle missing values and duplicate records.
4. Explore the distribution of spam and ham messages.
5. Separate messages and classification labels.
6. Split the dataset into training and testing sets.
7. Convert text into numerical features using TF-IDF.
8. Train the Multinomial Naive Bayes classifier.
9. Evaluate model performance.
10. Save the trained pipeline using Joblib.
11. Load the model into FastAPI.
12. Classify incoming messages through a REST API.

## Model Details

### TF-IDF Vectorization

TF-IDF (Term Frequency-Inverse Document Frequency) converts text messages into numerical feature vectors.

The vectorizer uses:

- Lowercase conversion.
- English stop-word removal.
- Unigrams and bigrams.
- Maximum of 10,000 features.
- Sublinear term frequency scaling.

### Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic classification algorithm suitable for text classification tasks.

The model learns word patterns from the training messages and predicts whether an incoming message belongs to the spam or ham category.

The smoothing parameter is configured as:

```python
MultinomialNB(alpha=0.5)
```

## Model Evaluation

The model is evaluated using the following metrics:

| Metric | Purpose |
| --- | --- |
| Accuracy | Overall prediction correctness |
| Precision | Correctness of spam predictions |
| Recall | Coverage of actual spam messages |
| F1-score | Balance between precision and recall |
| Confusion Matrix | Displays correct and incorrect predictions |

The evaluation results are printed when `train.py` is executed.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd text_classifier_api
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Download the Dataset

Download the SMS Spam Collection dataset from [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset).

Extract `spam.csv` and place it inside the `dataset` directory.

### 6. Train the Model

```bash
python train.py
```

This command performs data cleaning, model training, evaluation and model saving.

The trained model is saved at:

```text
models/spam_classifier.pkl
```

### 7. Start the FastAPI Server

```bash
uvicorn app:app --reload
```

The API runs at:

`http://127.0.0.1:8000`

## API Documentation

FastAPI automatically generates interactive API documentation using Swagger UI.

**Swagger UI:** [Open API Documentation](http://127.0.0.1:8000/docs)

### Available Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | Check API status |
| POST | `/classify-text` | Classify an SMS message |

### Example API Request

**Endpoint:**

```text
POST /classify-text
```

**Request Body:**

```json
{
    "message": "Congratulations! You won a free prize. Claim now!"
}
```

**Example Response:**

```json
{
    "message": "Congratulations! You won a free prize. Claim now!",
    "prediction": "spam",
    "confidence": 0.98
}
```

The confidence value above is illustrative. Actual predictions and probabilities are generated by the trained model.

## Future Improvements

- Compare Naive Bayes with Logistic Regression and Linear SVM.
- Improve model performance through hyperparameter tuning.
- Add sentiment analysis.
- Extend classification to identify chatbot complaints.
- Integrate the API with a chatbot application.
- Add automated API testing using Pytest.
- Deploy the API to a cloud platform.

## Learning Outcomes

Through this project, I learned:

- Text preprocessing and feature extraction.
- TF-IDF vectorization.
- Probabilistic text classification.
- Training and evaluating Machine Learning models.
- Model serialization and loading.
- Building REST APIs using FastAPI.
- Integrating Machine Learning models into backend applications.

## Author

Jinesh R

AI/ML Student | Python Programmer | Generative AI Enthusiast

- GitHub: [jinesh-06](https://github.com/jinesh-06)
- LinkedIn: [Jinesh R](https://linkedin.com/in/jinesh-r-979319388)
