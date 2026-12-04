
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Load dataset
print("Loading dataset...")

df = pd.read_csv("data/train.csv")

print("\nDataset Preview:")
print(df.head())

print("\nDataset Shape:", df.shape)


# 2. Separate features and target
X = df.drop(columns=["SalePrice", "Id"])
y = df["SalePrice"]


# 3. Identify numerical and categorical columns
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns

categorical_features = X.select_dtypes(
    include=["object"]
).columns

print("\nNumerical Features:", len(numeric_features))
print("Categorical Features:", len(categorical_features))


# 4. Preprocessing numerical data
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)


# 5. Preprocessing categorical data
categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)


# 6. Combine preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# 7. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# 8. Train baseline model
baseline = DummyRegressor(strategy="mean")

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)


# 9. Create Random Forest model
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


# 10. Train regression model
print("\nTraining Random Forest Model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)


# 11. Evaluation function
def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    r2 = r2_score(actual, predicted)

    print(f"\n{name}")
    print("-" * 40)

    print(f"MAE  : ${mae:,.2f}")
    print(f"RMSE : ${rmse:,.2f}")
    print(f"R2   : {r2:.4f}")

    return mae, rmse, r2


# 12. Evaluate baseline
baseline_scores = evaluate_model(
    "Mean Baseline Model",
    y_test,
    baseline_predictions
)


# 13. Evaluate Random Forest
model_scores = evaluate_model(
    "Random Forest Regression",
    y_test,
    predictions
)


# 14. Compare models
comparison = pd.DataFrame({
    "Model": ["Mean Baseline", "Random Forest"],
    "MAE": [baseline_scores[0], model_scores[0]],
    "RMSE": [baseline_scores[1], model_scores[1]],
    "R2 Score": [baseline_scores[2], model_scores[2]]
})

print("\nMODEL COMPARISON")
print("=" * 65)
print(comparison.to_string(index=False))


# 15. Save comparison results
os.makedirs("outputs", exist_ok=True)

comparison.to_csv(
    "outputs/model_comparison.csv",
    index=False
)


# 16. Save predictions
prediction_results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": predictions
})

prediction_results.to_csv(
    "outputs/predictions.csv",
    index=False
)


# 17. Actual vs Predicted plot
plt.figure(figsize=(9, 6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.6
)

minimum = min(y_test.min(), predictions.min())
maximum = max(y_test.max(), predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual House Price ($)")
plt.ylabel("Predicted House Price ($)")

plt.title("Actual vs Predicted House Prices")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("outputs/actual_vs_predicted.png")

plt.show()


# 18. Feature importance
trained_preprocessor = model.named_steps["preprocessor"]

feature_names = trained_preprocessor.get_feature_names_out()

feature_importances = model.named_steps[
    "regressor"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": feature_importances
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 15 IMPORTANT FEATURES")
print(importance_df.head(15).to_string(index=False))

importance_df.head(15).sort_values(
    by="Importance"
).plot(
    x="Feature",
    y="Importance",
    kind="barh",
    figsize=(10, 7),
    legend=False
)

plt.title("Top 15 Important Features")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig("outputs/feature_importance.png")

plt.show()


print("\nAll operations completed successfully!")
print("Check the outputs folder for results and graphs.")
