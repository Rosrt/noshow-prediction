"""Cleaning and feature engineering. Every feature must be known at booking time."""
import numpy as np
import pandas as pd

FEATURES = [
    "age", "male", "welfare", "hypertension", "diabetes", "alcoholism", "disability",
    "lead_days", "appt_weekday", "booking_hour", "prior_visits", "prior_no_shows",
    "prior_no_show_rate", "neighbourhood",
]


def load(path):
    df = pd.read_csv(path).rename(columns={
        "PatientId": "patient_id", "Gender": "gender", "Age": "age",
        "ScheduledDay": "booked_at", "AppointmentDay": "appt_date",
        "Neighbourhood": "neighbourhood", "Scholarship": "welfare",
        "Hipertension": "hypertension", "Diabetes": "diabetes",
        "Alcoholism": "alcoholism", "Handcap": "disability", "No-show": "no_show",
    })
    df["booked_at"] = pd.to_datetime(df["booked_at"]).dt.tz_localize(None)
    df["appt_date"] = pd.to_datetime(df["appt_date"]).dt.tz_localize(None)
    df["no_show"] = (df["no_show"] == "Yes").astype(int)
    return df


def add_history(df):
    """Count each patient's earlier appointments whose outcome was known at booking.

    An earlier appointment counts only if its date is before the booking date,
    which prevents target leakage.
    """
    visits = np.zeros(len(df), dtype=int)
    misses = np.zeros(len(df), dtype=int)
    booked = df["booked_at"].dt.normalize().to_numpy()
    appt = df["appt_date"].to_numpy()
    y = df["no_show"].to_numpy()
    for idx in df.groupby("patient_id").indices.values():
        order = idx[np.argsort(appt[idx], kind="stable")]
        dates = appt[order]
        cum = np.concatenate([[0], np.cumsum(y[order])])
        k = np.searchsorted(dates, booked[idx], side="left")
        visits[idx] = k
        misses[idx] = cum[k]
    return df.assign(prior_visits=visits, prior_no_shows=misses)


def build(df):
    df = df.copy()
    df["lead_days"] = (df["appt_date"] - df["booked_at"].dt.normalize()).dt.days
    df = df[(df["age"] >= 0) & (df["lead_days"] >= 0)].reset_index(drop=True)
    df = add_history(df)
    df["prior_no_show_rate"] = df["prior_no_shows"] / df["prior_visits"].where(df["prior_visits"] > 0)
    df["male"] = (df["gender"] == "M").astype(int)
    df["appt_weekday"] = df["appt_date"].dt.dayofweek
    df["booking_hour"] = df["booked_at"].dt.hour
    df["neighbourhood"] = df["neighbourhood"].astype("category")
    return df
