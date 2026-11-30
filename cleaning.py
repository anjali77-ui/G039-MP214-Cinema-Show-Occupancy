
import pandas as pd

TARGET = "occupancy_pct"

FEATURES = [
    "ticket_price_rs",
    "days_since_release",
    "star_rating",
    "show_hour",
    "screen_seats",
    "distance_to_metro_km",
    "language",
    "location",
]


def clean_dataframe(df, repair_train_issues=False):
    df = df.copy()

    # Remove data leakage column
    df = df.drop(columns=["tickets_scanned_pct"], errors="ignore")

    # Standardize language names
    if "language" in df.columns:
        df["language"] = (
            df["language"].astype(str).str.strip().str.lower()
        )

        language_map = {
            "reg.": "regional",
            "reg": "regional",
            "eng.": "english",
            "eng": "english",
            "hin.": "hindi",
            "hin": "hindi",
        }

        df["language"] = df["language"].replace(language_map)

    if "location" in df.columns:
        df["location"] = df["location"].astype(str).str.strip()

    if repair_train_issues:
        # Correct City Centre ticket price unit
        mask = df["location"].eq("City Centre")
        df.loc[mask, "ticket_price_rs"] /= 100

        # Replace invalid show hour
        df["show_hour"] = df["show_hour"].replace(-999, float("nan"))

        # Correct target values entered 10 times too large
        if TARGET in df.columns:
            mask = df[TARGET] > 100
            df.loc[mask, TARGET] /= 10

    return df


def prepare_datasets():
    train = pd.read_csv("data/raw/train.csv")
    later = pd.read_csv("data/raw/later.csv")
    holdout = pd.read_csv("data/raw/holdout_features.csv")

    train_clean = clean_dataframe(train, repair_train_issues=True)
    later_clean = clean_dataframe(later)
    holdout_clean = clean_dataframe(holdout)

    train_clean.to_csv("data/processed/train_clean.csv", index=False)
    later_clean.to_csv("data/processed/later_clean.csv", index=False)
    holdout_clean.to_csv("data/processed/holdout_clean.csv", index=False)

    return train_clean, later_clean, holdout_clean
