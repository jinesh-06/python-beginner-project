
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# 1. Load dataset

data = pd.read_csv(
    "dataset/spam.csv",
    encoding="latin-1"
)

print("Original dataset shape:", data.shape)

# 2. Select required columns

data = data[["v1", "v2"]]

data.columns = ["label", "message"]

# 3. Dataset cleaning

print("\nMissing values:")
print(data.isnull().sum())

data.dropna(inplace=True)

print("\nDuplicate rows:", data.duplicated().sum())

data.drop_duplicates(inplace=True)

print("\nCleaned dataset shape:", data.shape)

# 4. Exploratory Data Analysis

print("\nLabel distribution:")
print(data["label"].value_counts())

plt.figure(figsize=(6, 4))

sns.countplot(
    data=data,
    x="label"
)

plt.title("Spam vs Ham Distribution")
plt.xlabel("Message Type")
plt.ylabel("Count")

plt.tight_layout()
plt.show()


# 5. Separate features and target

X = data["message"]
y = data["label"]


# 6. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# 7. Create ML pipeline

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        MultinomialNB(alpha=0.5)
    )
])


# 8. Train model

model.fit(X_train, y_train)

print("\nModel training completed!")


# 9. Predictions

y_pred = model.predict(X_test)


# 10. Model evaluation

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label="spam"
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label="spam"
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label="spam"
)

print("\nMODEL PERFORMANCE")

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# 11. Confusion matrix

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["ham", "spam"]
)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.show()


# 12. Save model

Path("models").mkdir(exist_ok=True)

joblib.dump(
    model,
    "models/spam_classifier.pkl"
)

print("\nModel saved successfully!")


# 13. Test with custom messages

test_messages = [
    "Hey, how are you doing?",
    "Congratulations! You have won a free prize. Claim now!",
    "Can we meet tomorrow?",
    "URGENT! You have won a cash reward. Call now!"
]

print("\nCUSTOM PREDICTIONS")

for message in test_messages:

    prediction = model.predict([message])[0]

    print("\nMessage:", message)
    print("Prediction:", prediction)
