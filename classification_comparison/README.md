
# Classification Model Comparison

## Aim

To train and compare three machine learning classification algorithms:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

The models are evaluated using Accuracy, Precision, Recall, and F1-score. The confusion matrix of the best-performing model is also visualized.

## Dataset

**Dataset:** Titanic Survival Prediction Dataset

**Source:** [Kaggle - Titanic Dataset](https://www.kaggle.com/datasets/yasserh/titanic-dataset)

The dataset contains passenger information such as:

- Passenger class
- Gender
- Age
- Number of siblings and spouses
- Number of parents and children
- Ticket fare
- Embarkation point

**Target Variable:** `Survived`

- `0` - Did not survive
- `1` - Survived

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Project Structure

```text
classification_comparison/
│
├── dataset/
│   └── Titanic-Dataset.csv
│
├── main.py
├── requirements.txt
└── README.md
```

## Algorithms Used

### 1. Logistic Regression

A supervised classification algorithm that predicts the probability of a passenger surviving based on input features.

### 2. Decision Tree Classifier

A tree-based algorithm that makes predictions using a sequence of decision rules.

### 3. Random Forest Classifier

An ensemble learning algorithm that combines multiple decision trees to improve prediction performance.

## Workflow

1. Load the Titanic dataset.
2. Select input features and target variable.
3. Handle missing values using SimpleImputer.
4. Encode categorical variables using OneHotEncoder.
5. Scale numerical features using StandardScaler.
6. Split the dataset into training and testing sets (80:20).
7. Train all three classification models.
8. Evaluate model performance.
9. Compare the evaluation metrics.
10. Display the confusion matrix of the best model.

## Evaluation Metrics

| Metric | Description |
| :--- | :--- |
| Accuracy | Measures overall correct predictions. |
| Precision | Measures the correctness of positive predictions. |
| Recall | Measures how many actual positive cases are identified. |
| F1-score | Harmonic mean of precision and recall. |

## Installation

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the Project Folder

```bash
cd classification_comparison
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Download the Dataset

Download the Titanic dataset from Kaggle and place `Titanic-Dataset.csv` inside the `dataset` folder.

## Execution

Run the following command:

```bash
python main.py
```

## Expected Output

The program generates:

1. Dataset information and preview.
2. Classification model performance comparison table.
3. Best-performing model based on F1-score.
4. Confusion matrix of the best model.
5. Bar chart comparing all three classifiers.

## Model Comparison

The results table contains:

| Model | Accuracy | Precision | Recall | F1-score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | Calculated | Calculated | Calculated | Calculated |
| Decision Tree | Calculated | Calculated | Calculated | Calculated |
| Random Forest | Calculated | Calculated | Calculated | Calculated |

**Note:** Actual values are generated when the program is executed.

## Conclusion

Three machine learning classification algorithms were successfully trained and evaluated using the Titanic dataset.

Their performance was compared using Accuracy, Precision, Recall, and F1-score.

The model with the highest F1-score was selected as the best-performing classifier, and its predictions were analyzed using a confusion matrix.
