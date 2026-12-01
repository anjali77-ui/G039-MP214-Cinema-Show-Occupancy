import json
import os
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
import hashlib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from mlflow.tracking import MlflowClient
from mp214.cleaning import clean_dataframe, FEATURES, TARGET

# Load parameters
with open("params.yaml") as f:
    params = yaml.safe_load(f)

MODEL_NAME = params["mlflow"]["registered_model_name"]
EXPERIMENT = params["mlflow"]["experiment_name"]

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment(EXPERIMENT)

# Load datasets
with open(params["data"]["train"], "rb") as f:
    data_sha256 = hashlib.sha256(f.read()).hexdigest()
train_raw = pd.read_csv("data/raw/train.csv")
later_raw = pd.read_csv("data/raw/later.csv")
holdout_raw = pd.read_csv("data/raw/holdout_features.csv")

train = clean_dataframe(train_raw, repair_train_issues=True)
later = clean_dataframe(later_raw)
holdout = clean_dataframe(holdout_raw)

train = train.dropna(subset=[TARGET])
later = later.dropna(subset=[TARGET])

# 1. Calculate PSI for numeric features
def calculate_psi(reference, current):
    reference = pd.to_numeric(reference, errors="coerce").dropna()
    current = pd.to_numeric(current, errors="coerce").dropna()

    if len(reference) == 0 or len(current) == 0:
        return 0.0

    quantiles = np.nanquantile(reference, np.linspace(0, 1, 11))
    bins = np.unique(np.r_[-np.inf, quantiles[1:-1], np.inf])

    ref_counts = np.histogram(reference, bins=bins)[0]
    cur_counts = np.histogram(current, bins=bins)[0]

    ref_pct = np.clip(ref_counts / len(reference), 0.0001, None)
    cur_pct = np.clip(cur_counts / len(current), 0.0001, None)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

numeric_features = [
    "ticket_price_rs", "days_since_release", "star_rating",
    "show_hour", "screen_seats", "distance_to_metro_km"
]

psi = {
    col: calculate_psi(train[col], later[col])
    for col in numeric_features
}

most_drifted = max(psi, key=psi.get)

# 2. Load v1 and calculate group-wise MAE
v1_model = joblib.load("models/model.joblib")
X_later = later[FEATURES]
y_later = later[TARGET]

v1_predictions = v1_model.predict(X_later)
v1_mae = mean_absolute_error(y_later, v1_predictions)

group_mae = {}
for group, indices in later.groupby("location").groups.items():
    group_mae[str(group)] = float(
        mean_absolute_error(
            later.loc[indices, TARGET],
            v1_model.predict(later.loc[indices, FEATURES])
        )
    )

worst_group = max(group_mae, key=group_mae.get)

# 3. Sort later data and split 70:30
later = later.sort_values("date").reset_index(drop=True)
split_index = int(len(later) * 0.70)

later_train = later.iloc[:split_index]
later_check = later.iloc[split_index:]

combined = pd.concat([train, later_train], ignore_index=True)
combined = combined.dropna(subset=[TARGET])

# 4. Train v2 using same preprocessing pipeline
numeric = numeric_features
categorical = ["language", "location"]

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

v2_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        random_state=42,
        n_estimators=params["model"]["n_estimators"],
        max_depth=params["model"]["max_depth"]
    ))
])

v2_model.fit(combined[FEATURES], combined[TARGET])

# 5. Compare v1 and v2 on last 30%
X_check = later_check[FEATURES]
y_check = later_check[TARGET]

v1_check_mae = float(mean_absolute_error(y_check, v1_model.predict(X_check)))
v2_check_mae = float(mean_absolute_error(y_check, v2_model.predict(X_check)))

promote = v2_check_mae <= v1_check_mae * 0.88

# Register v2 in MLflow
with mlflow.start_run(run_name="stage4-v2") as run:
    mlflow.log_param("data_sha256", data_sha256)
    mlflow.log_param("training_rows", len(combined))
    mlflow.log_param("later_training_rows", len(later_train))
    mlflow.log_metric("mae_v1_on_check", v1_check_mae)
    mlflow.log_metric("mae_v2_on_check", v2_check_mae)

    mlflow.sklearn.log_model(
        v2_model,
        name="model",
        registered_model_name=MODEL_NAME,
        serialization_format="cloudpickle"
    )

client = MlflowClient()
versions = client.search_model_versions(f"name='{MODEL_NAME}'")
v2_version = max(int(v.version) for v in versions)

if promote:
    client.set_registered_model_alias(MODEL_NAME, "champion", str(v2_version))
    champion_model = v2_model
    decision = "promoted_v2"
else:
    champion_model = v1_model
    decision = "kept_v1"

# Save champion model for API
joblib.dump(champion_model, "models/model.joblib")

# 6. Generate holdout predictions
holdout_predictions = champion_model.predict(holdout[FEATURES])

os.makedirs("predictions", exist_ok=True)

pd.DataFrame({
    "record_id": holdout_raw["record_id"],
    "prediction": holdout_predictions
}).to_csv("predictions/holdout_predictions.csv", index=False)

# 7. Save Stage 4 results
results = {
    "psi": psi,
    "most_drifted_feature": most_drifted,
    "mae_by_group": group_mae,
    "worst_served_group": worst_group,
    "mae_v1_on_check": v1_check_mae,
    "mae_v2_on_check": v2_check_mae,
    "decision": decision,
    "v2_version": v2_version,
    "v1_mae_on_later": float(v1_mae),
    "v2_promoted": bool(promote)
}

os.makedirs("reports", exist_ok=True)

with open("reports/stage4_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nSTAGE 4 COMPLETED")
print(json.dumps(results, indent=4))
print("\nHoldout predictions saved.")
