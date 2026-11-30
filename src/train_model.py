
import hashlib
import json
import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from mp214.cleaning import clean_dataframe, FEATURES, TARGET


# Load parameters
import yaml

with open("params.yaml", "r") as f:
    params = yaml.safe_load(f)

MODEL_NAME = params["mlflow"]["registered_model_name"]
EXPERIMENT = params["mlflow"]["experiment_name"]

# Calculate SHA256 of original training data
with open(params["data"]["train"], "rb") as f:
    data_sha256 = hashlib.sha256(f.read()).hexdigest()

# Load and clean training data
raw = pd.read_csv(params["data"]["train"])
df = clean_dataframe(raw, repair_train_issues=True)
df = df.dropna(subset=[TARGET])

X = df[FEATURES]
y = df[TARGET]

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=params["model"]["test_size"],
    random_state=params["model"]["random_state"]
)

numeric_features = [
    "ticket_price_rs",
    "days_since_release",
    "star_rating",
    "show_hour",
    "screen_seats",
    "distance_to_metro_km",
]

categorical_features = ["language", "location"]

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric_features),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# MLflow setup
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment(EXPERIMENT)

# Three training experiments
settings = [
    {"n_estimators": 50, "max_depth": 6},
    {"n_estimators": 100, "max_depth": 12},
    {"n_estimators": 200, "max_depth": 16},
]

best_mae = float("inf")
best_model = None
best_run_id = None

for setting in settings:
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            random_state=42,
            n_estimators=setting["n_estimators"],
            max_depth=setting["max_depth"]
        ))
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_val)
    mae = mean_absolute_error(y_val, predictions)

    with mlflow.start_run() as run:
        mlflow.log_params(setting)
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_metric("validation_mae", mae)

        print("Run:", run.info.run_id)
        print("Settings:", setting)
        print("MAE:", mae)

        if mae < best_mae:
            best_mae = mae
            best_model = pipeline
            best_run_id = run.info.run_id

# Save best model locally
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/model.joblib")

# Register best model as version 1
with mlflow.start_run(run_name="register-v1") as run:
    mlflow.log_param("data_sha256", data_sha256)
    mlflow.log_metric("validation_mae", best_mae)

    mlflow.sklearn.log_model(
    best_model,
    name="model",
    registered_model_name=MODEL_NAME,
    serialization_format="cloudpickle"

    )

# Assign champion alias
from mlflow.tracking import MlflowClient

client = MlflowClient()
versions = client.search_model_versions(f"name='{MODEL_NAME}'")
version = max(int(v.version) for v in versions)

client.set_registered_model_alias(
    MODEL_NAME, "champion", str(version)
)

# Save tracking information
os.makedirs("reports", exist_ok=True)

with open("reports/training_results.json", "w") as f:
    json.dump({
        "experiment_name": EXPERIMENT,
        "best_run_id": best_run_id,
        "registered_model_name": MODEL_NAME,
        "champion_version": version,
        "best_validation_mae": best_mae,
        "data_sha256": data_sha256
    }, f, indent=4)

print("\nTRAINING COMPLETED!")
print("Best MAE:", best_mae)
print("Best Run ID:", best_run_id)
print("Registered Model:", MODEL_NAME)
print("Champion Version:", version)
