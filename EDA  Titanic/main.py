
# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 2. CONFIGURATION
sns.set_theme(style="whitegrid")

plt.rcParams["figure.figsize"] = (8, 5)

DATA_PATH = "data/train.csv"

# 3. LOAD DATASET

print("=" * 60)
print("TITANIC DATASET - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")

print("\nFirst 5 Records:")
print(df.head())


# 4. DATASET UNDERSTANDING

print("\n" + "=" * 60)
print("DATASET UNDERSTANDING")
print("=" * 60)

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe(include="all").T)

print("\nSurvival Distribution:")
print(df["Survived"].value_counts())

print("\nSurvival Percentage:")
print((df["Survived"].value_counts(normalize=True) * 100).round(2))


# 5. DATA QUALITY CHECK
print("\n" + "=" * 60)
print("DATA QUALITY CHECK")
print("=" * 60)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nData Types:")
print(df.dtypes)

# 6. FEATURE ANALYSIS

print("\n" + "=" * 60)
print("FEATURE ANALYSIS")
print("=" * 60)

print("\nGender Distribution:")
print(df["Sex"].value_counts())

print("\nPassenger Class Distribution:")
print(df["Pclass"].value_counts())

print("\nEmbarkation Distribution:")
print(df["Embarked"].value_counts())

print("\nAverage Age:")
print(df["Age"].mean())

print("\nAverage Ticket Fare:")
print(df["Fare"].mean())


# 7. VISUALIZATION 1
# SURVIVAL DISTRIBUTION
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Survived")

plt.title("Passenger Survival Distribution")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")

plt.tight_layout()
plt.show()

survival_counts = df["Survived"].value_counts()

print("\nInsight 1:")
print(
    f"{survival_counts.get(0, 0)} passengers did not survive, "
    f"while {survival_counts.get(1, 0)} passengers survived."
)


# 8. VISUALIZATION 2
# SURVIVAL BY GENDER

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Sex",
    hue="Survived"
)

plt.title("Passenger Survival by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")

plt.tight_layout()
plt.show()

gender_survival = df.groupby("Sex")["Survived"].mean() * 100

print("\nInsight 2:")
for gender, rate in gender_survival.items():
    print(f"{gender}: {rate:.2f}% survival rate")

# 9. VISUALIZATION 3
# AGE DISTRIBUTION

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Age",
    bins=30,
    kde=True
)

plt.title("Age Distribution of Passengers")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

print("\nInsight 3:")
print(
    f"The average passenger age is "
    f"{df['Age'].mean():.2f} years."
)

# 10. VISUALIZATION 4
# SURVIVAL BY PASSENGER CLASS

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="Pclass",
    y="Survived",
    errorbar=None
)

plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")

plt.tight_layout()
plt.show()

class_survival = df.groupby("Pclass")["Survived"].mean() * 100

print("\nInsight 4:")
for passenger_class, rate in class_survival.items():
    print(
        f"Class {passenger_class}: "
        f"{rate:.2f}% survival rate"
    )


# 11. VISUALIZATION 5
# FARE DISTRIBUTION

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Pclass",
    y="Fare"
)

plt.title("Ticket Fare Distribution by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Fare")

plt.tight_layout()
plt.show()

print("\nInsight 5:")
print(
    "Ticket fares differ across passenger classes, "
    "with first-class passengers generally paying higher fares."
)


# 12. VISUALIZATION 6
# FAMILY SIZE ANALYSIS

df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="FamilySize",
    y="Survived",
    errorbar=None
)

plt.title("Survival Rate by Family Size")
plt.xlabel("Family Size")
plt.ylabel("Survival Rate")

plt.tight_layout()
plt.show()

print("\nInsight 6:")
print(
    "Survival rates vary with family size, "
    "suggesting that travelling with family may be associated with survival."
)


# 13. CORRELATION ANALYSIS

print("\n" + "=" * 60)
print("CORRELATION ANALYSIS")
print("=" * 60)

numeric_df = df.select_dtypes(include=np.number)

correlation = numeric_df.corr()

print("\nCorrelation Table:")
print(correlation.round(2))


# 14. CORRELATION HEATMAP

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0
)

plt.title("Titanic Dataset Correlation Heatmap")

plt.tight_layout()
plt.show()

print("\nCorrelation with Survival:")

survival_correlation = (
    correlation["Survived"]
    .drop("Survived")
    .sort_values(key=abs, ascending=False)
)

print(survival_correlation.round(3))


# 15. FEATURE SELECTION

print("\n" + "=" * 60)
print("FEATURE SELECTION")
print("=" * 60)

features = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked"
]

X = df[features].copy()

y = df["Survived"].copy()

# Feature engineering

X["FamilySize"] = X["SibSp"] + X["Parch"] + 1

X["IsAlone"] = (X["FamilySize"] == 1).astype(int)

print("\nSelected Input Features:")
print(X.columns.tolist())

print("\nTarget Variable:")
print(y.name)

print("\nInput Feature Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)

# 16. FINAL EDA SUMMARY

print("\n" + "=" * 60)
print("FINAL EDA SUMMARY")
print("=" * 60)

print(f"\nTotal Passengers: {df.shape[0]}")

print(f"Total Features: {df.shape[1]}")

print(f"Missing Values: {df.isnull().sum().sum()}")

print(f"Duplicate Records: {df.duplicated().sum()}")

print("\nImportant Prediction Features:")

for feature in X.columns:
    print("-", feature)

print("\nTarget: Survived")

print("\nEDA COMPLETED SUCCESSFULLY!")
print("=" * 60)
