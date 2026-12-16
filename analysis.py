"""
Name: Liya Tekie, Daisy BM, Andyn Lam
Date: December 6, 2026
Course: CPSC 323 Final Project

ML-Assisted Route Planning: FIRST VERSION of the model comparison.

Compares Linear Regression, k-NN, and Random Forest at predicting road
travel times in Spokane, then predicts the travel time of a demo route
(Gonzaga University -> WSU Spokane).

NOTE: this version has a data-leakage problem. Its target, travel_time,
is computed by OSMnx as length / speed limit, and both of those are input
features, so the models only re-learn a division. That is why R^2 is so
high here. route_experiment.py is the final version: it predicts simulated
travel times that depend on rush hour, traffic signals and hidden per-road
factors, and uses the predictions as edge costs for our own A* search.
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from training_functions import get_GU_to_WSU, plot_data


# 1. Load the road dataset.
data_path = "data/spokane_edges.csv"
df = pd.read_csv(data_path)

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())


# 2. Select the features and target.
features = ["length", "speed_kph", "highway"]
target = "travel_time"

df = df[features + [target]].copy()

# Make sure numeric columns contain numbers, then remove missing values.
for col in ["length", "speed_kph", "travel_time"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna()

# Keep valid road segments.
df = df[
    (df["length"] > 0)
    & (df["speed_kph"] > 0)
    & (df["travel_time"] > 0)
].copy()

# Convert road types to text.
df["highway"] = df["highway"].astype(str)

if len(df) < 10:
    raise ValueError("Not enough valid road segments to train models.")

# Use a smaller sample to keep training manageable.
if len(df) > 5000:
    df = df.sample(n=5000, random_state=42)

print("Rows used:", len(df))


# 3. Split features and target. Keep 20% for final testing.
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)


# 4. Prepare numeric and category features.
def make_preprocessor():
    return ColumnTransformer([
        ("numeric", StandardScaler(), ["length", "speed_kph"]),
        ("category", OneHotEncoder(handle_unknown="ignore"), ["highway"]),
    ])


# 5. Create the three models.
models = {
    "Linear Regression": LinearRegression(),
    "k-NN": KNeighborsRegressor(n_neighbors=5),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
}


# 6. Set up 5-fold cross-validation.
cv = KFold(n_splits=5, shuffle=True, random_state=42)


# 7. Train and compare the models.
results = []
best_model = None
best_name = None
best_cv_rmse = float("inf")

for name, model in models.items():
    print("\nTraining:", name)

    pipeline = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("model", model),
    ])

    # Check performance using cross-validation.
    scores = cross_validate(
        pipeline, X_train, y_train, cv=cv,
        scoring={
            "mae": "neg_mean_absolute_error",
            "mse": "neg_mean_squared_error",
            "r2": "r2",
        },
    )

    cv_mae = -scores["test_mae"].mean()
    cv_rmse = np.sqrt(-scores["test_mse"]).mean()
    cv_r2 = scores["test_r2"].mean()

    # Train using the full training set.
    pipeline.fit(X_train, y_train)

    # Predict travel times on the test set. Travel times cannot be negative.
    predictions = np.maximum(pipeline.predict(X_test), 0)

    # Calculate test errors.
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("CV MAE:", round(cv_mae, 2))
    print("CV RMSE:", round(cv_rmse, 2))
    print("CV R2:", round(cv_r2, 4))
    print("Test MAE:", round(mae, 2))
    print("Test RMSE:", round(rmse, 2))
    print("Test R2:", round(r2, 4))

    results.append({
        "Model": name,
        "CV MAE": cv_mae,
        "CV RMSE": cv_rmse,
        "CV R2": cv_r2,
        "Test MAE": mae,
        "Test RMSE": rmse,
        "Test R2": r2,
    })

    # Choose the model using cross-validation results.
    if cv_rmse < best_cv_rmse:
        best_cv_rmse = cv_rmse
        best_model = pipeline
        best_name = name


# 8. Show the comparison.
results_df = pd.DataFrame(results)

print("\nModel Comparison:")
print(results_df.round(4).to_string(index=False))
print("\nBest model:", best_name)
print("Best CV RMSE:", round(best_cv_rmse, 2))


# 9. Save the results and best model.
os.makedirs("data", exist_ok=True)
results_df.to_csv("data/model_comparison.csv", index=False)
joblib.dump(best_model, "data/best_travel_time_model.joblib")
print("\nResults and model saved successfully.")

# Plots for analysis.
plot_data(results_df, "CV RMSE")
plot_data(results_df, "Test RMSE")


# 10. Demo: predict the travel time of the Gonzaga -> WSU Spokane route.
# (This route is chosen by shortest distance; A* is in route_experiment.py.)
path = get_GU_to_WSU()
print(path)

demo_data = pd.read_csv("data/demo_edges.csv")
demo_data["highway"] = demo_data["highway"].astype(str)
print(demo_data)

demo_X = demo_data[features]
demo_y = demo_data["travel_time"]

# Predict with the BEST model. Travel times cannot be negative.
demo_predict = np.maximum(best_model.predict(demo_X), 0)

# Total predicted vs actual time for the whole route (seconds).
print("Predicted route time (s):", round(demo_predict.sum(), 1))
print("Actual route time (s):", round(demo_y.sum(), 1))

# Error per road segment on the demo route.
demo_error = np.sqrt(mean_squared_error(demo_y, demo_predict))
print("Demo RMSE per segment (s):", round(demo_error, 2))
