import pandas as pd

from src.features import add_history


def test_history_uses_only_outcomes_known_at_booking():
    df = pd.DataFrame({
        "patient_id": [1, 1, 1],
        "booked_at": pd.to_datetime(["2016-05-01", "2016-05-02", "2016-05-10"]),
        "appt_date": pd.to_datetime(["2016-05-05", "2016-05-06", "2016-05-12"]),
        "no_show": [1, 0, 1],
    })
    out = add_history(df)
    assert out["prior_visits"].tolist() == [0, 0, 2]
    assert out["prior_no_shows"].tolist() == [0, 0, 1]
