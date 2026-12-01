
import pandas as pd

from mp214.cleaning import clean_dataframe


def test_clean_dataframe():
    df = pd.DataFrame({
        "ticket_price_rs": [10000],
        "show_hour": [-999],
        "language": [" ENG. "],
        "location": [" City Centre "],
        "tickets_scanned_pct": [80],
        "occupancy_pct": [120]
    })

    cleaned = clean_dataframe(df, repair_train_issues=True)

    # City Centre price correction
    assert cleaned.loc[0, "ticket_price_rs"] == 100

    # Invalid show hour becomes missing
    assert pd.isna(cleaned.loc[0, "show_hour"])

    # Language standardization
    assert cleaned.loc[0, "language"] == "english"

    # Location spaces removed
    assert cleaned.loc[0, "location"] == "City Centre"

    # Leakage column removed
    assert "tickets_scanned_pct" not in cleaned.columns

    # Occupancy correction
    assert cleaned.loc[0, "occupancy_pct"] == 12
