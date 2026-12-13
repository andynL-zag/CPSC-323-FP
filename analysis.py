from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd

def preprocessing():
    #Data Preprocessing: Converting CSV to Array
    df = pd.read_csv("data/spokane_edges.csv")

    #Dropping u and v columns, don't need highway id in learning
    df = df.drop(colums=["u", "v"])

    #X and Y datasets: X is parameters, Y is travel time
    X = df.drop(columns=["travel_time"])
    y = df["travel_time"]

    #Split dataset: 60/20/20; Training/Validation/Test
    X_temp, X_test, y_temp, y_test = train_test_split(X,y,test_size=0.2, random_state=42, stratify=y)

    X_train, X_vali, y_train, y_vali = train_test_split(X_temp, y_temp, train_size=.75, random_state=42, stratify=y_temp)

    #Added scalers.
    scaler = StandardScaler()

    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_vali)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, y_train, X_val_scaled, y_vali, X_test_scaled, y_test

"""
Name: Liya Tekie, Daisy, Andyn
Date: December 6, 2026
Course: CPSC 323 Final Project

ML-Assisted Route Planning

Compare Linear Regression, k-NN, and Random Forest
to predict road travel times in Spokane.
"""

from training_functions import plot_data, view_road, get_GU_to_WSU

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_validate, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Load the road dataset.
data_path = "data/spokane_edges.csv"
df = pd.read_csv(data_path)

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())


# 2. Select the features and target.
features = ["length", "speed_kph", "highway"]
target = "travel_time"

df = df[features + [target]].copy()

# Remove missing values.
df = df.dropna()

# Make sure numeric columns contain numbers.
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


# 3. Split features and target.
X = df[features]
y = df[target]

# Keep 20% for final testing.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# 4. Prepare numeric and category features.
def make_preprocessor():
    return ColumnTransformer([
        (
            "numeric",
            StandardScaler(),
            ["length", "speed_kph"]
        ),
        (
            "category",
            OneHotEncoder(handle_unknown="ignore"),
            ["highway"]
        )
    ])


# 5. Create the three models.
models = {
    "Linear Regression": LinearRegression(),
    "k-NN": KNeighborsRegressor(n_neighbors=5),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}


# 6. Set up 5-fold cross-validation.
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 7. Train and compare the models.
results = []
best_model = None
best_name = None
best_cv_rmse = float("inf")

for name, model in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("model", model)
    ])

    # Check performance using cross-validation.
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "mae": "neg_mean_absolute_error",
            "mse": "neg_mean_squared_error",
            "r2": "r2"
        }
    )

    cv_mae = -scores["test_mae"].mean()
    cv_rmse = np.sqrt(-scores["test_mse"]).mean()
    cv_r2 = scores["test_r2"].mean()

    # Train using the full training set.
    pipeline.fit(X_train, y_train)

    # Predict travel times on the test set.
    predictions = pipeline.predict(X_test)

    # Travel times cannot be negative.
    predictions = np.maximum(predictions, 0)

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
        "Test R2": r2
    })

    # Choose the model using validation results.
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

results_df.to_csv(
    "data/model_comparison.csv",
    index=False
)

joblib.dump(
    best_model,
    "data/best_travel_time_model.joblib"
)

print("\nResults and model saved successfully.")

#Plots for analysis
plot_data(results_df, 'CV RMSE')
plot_data(results_df, 'Test RMSE')

#Generate path to predict on
path = get_GU_to_WSU()
print(path)
demo_path = "data/demo_edges.csv"
demo_data = pd.read_csv(demo_path)
print(demo_data)

#Scale/Separate data
demo_X = demo_data.drop(columns=["travel_time"])
demo_Y = demo_data["travel_time"]

#Predict
demo_predict = pipeline.predict(demo_X)

# Travel times cannot be negative.
demo_predict = np.maximum(demo_predict, 0)

#From predicted time, add values to get total time. Also compute actual total time.
predicted_time = sum(demo_predict)
print(predicted_time)
print(sum(demo_Y))

#Compute error
demo_error = np.sqrt(mean_squared_error(demo_Y, demo_predict))
print(demo_error)