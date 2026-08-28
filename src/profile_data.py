#!/usr/bin/env python3
"""
Week 4 data profile for the HealthConnect appointment dataset.

Every figure quoted in docs/ML_System_Design_Document.md is produced by this
script. Run it to verify the document rather than taking the numbers on trust:

    python3 src/profile_data.py

The raw file is opened read only and is never modified.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "HealthConnect_Appointment_Data.csv"
SEED = 42

NUMERIC = [
    "age",
    "booking_lead_days",
    "previous_appointments",
    "previous_no_shows",
    "distance_to_clinic_km",
    "waiting_time_minutes",
]
CATEGORICAL = [
    "gender",
    "appointment_type",
    "appointment_day",
    "appointment_time",
    "reminder_sent",
    "reminder_channel",
]


def rule(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def load() -> pd.DataFrame:
    df = pd.read_csv(RAW)
    # Recorded before the parsed date columns are added, so that the reported
    # width matches the source file rather than the working frame.
    df.attrs["source_columns"] = df.shape[1]
    df["booking_dt"] = pd.to_datetime(df["booking_date"], format="%m/%d/%Y")
    df["appointment_dt"] = pd.to_datetime(df["appointment_date"], format="%m/%d/%Y")
    return df


def overview(df: pd.DataFrame) -> None:
    rule("1. Dataset overview")
    print(f"records                 : {len(df):,}")
    print(f"columns                 : {df.attrs['source_columns']}")
    print(f"unique patients         : {df.patient_id.nunique():,}")
    counts = df.patient_id.value_counts()
    print(f"appointments per patient: {counts.min()} to {counts.max()}, "
          f"mean {counts.mean():.2f}, median {counts.median():.0f}")
    print(f"appointment date range  : {df.appointment_dt.min().date()} to {df.appointment_dt.max().date()}")
    print(f"booking date range      : {df.booking_dt.min().date()} to {df.booking_dt.max().date()}")
    print(f"duplicate rows          : {df.duplicated().sum()}")
    print(f"duplicate appointment_id: {df.appointment_id.duplicated().sum()}")

    rule("Outcome distribution")
    outcome = df.appointment_outcome.value_counts()
    for name, n in outcome.items():
        print(f"{name:<12}{n:>6,}  {n / len(df) * 100:>6.2f}%")

    labelled = df[df.appointment_outcome != "Cancelled"]
    rate = (labelled.appointment_outcome == "No-Show").mean()
    print(f"\nlabelled records (cancellations removed): {len(labelled):,}")
    print(f"no-show rate on the labelled set       : {rate * 100:.2f}%")


def completeness(df: pd.DataFrame) -> None:
    rule("2. Completeness")
    missing = df.isna().sum()
    for col, n in missing[missing > 0].items():
        print(f"{col:<24}{n:>6,}  {n / len(df) * 100:>6.2f}%")
    print("all other columns are complete")


def consistency(df: pd.DataFrame) -> None:
    rule("3. Internal consistency (all five rules must pass)")

    lead_ok = ((df.appointment_dt - df.booking_dt).dt.days == df.booking_lead_days).sum()
    day_ok = (df.appointment_dt.dt.day_name() == df.appointment_day).sum()

    bins = [17, 24, 34, 44, 54, 64, 200]
    labels = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    band_ok = (pd.cut(df.age, bins=bins, labels=labels).astype(str) == df.age_group).sum()

    hist_ok = (df.previous_no_shows <= df.previous_appointments).sum()

    no_reminder = df.reminder_sent == "No"
    channel_null = df.reminder_channel.isna()
    channel_ok = int((no_reminder == channel_null).sum())

    n = len(df)
    print(f"booking_lead_days matches the date difference : {lead_ok:,} of {n:,}")
    print(f"appointment_day matches the weekday           : {day_ok:,} of {n:,}")
    print(f"age_group matches age                         : {band_ok:,} of {n:,}")
    print(f"previous_no_shows <= previous_appointments    : {hist_ok:,} of {n:,}")
    print(f"reminder_channel null iff no reminder sent    : {channel_ok:,} of {n:,}")
    print(f"negative booking lead times                   : {(df.booking_lead_days < 0).sum()}")


def history_integrity(df: pd.DataFrame) -> None:
    rule("4. Patient history integrity (the Week 4 headline finding)")

    ordered = df.sort_values(["patient_id", "appointment_dt"]).copy()
    grouped = ordered.groupby("patient_id", sort=False)
    ordered["sequence_position"] = grouped.cumcount()
    ordered["delta"] = grouped["previous_appointments"].diff()

    transitions = int(ordered.delta.notna().sum())
    decreases = int((ordered.delta < 0).sum())
    corr = ordered.sequence_position.corr(ordered.previous_appointments)

    print("If previous_appointments were a real cumulative count it would never")
    print("decrease as a patient's appointments advance in time.\n")
    print(f"within-patient transitions examined      : {transitions:,}")
    print(f"transitions where the count decreases    : {decreases:,} ({decreases / transitions * 100:.1f}%)")
    print(f"correlation with chronological position  : {corr:.3f}")

    worked = ordered[ordered.patient_id == "P-1399"]
    if not worked.empty:
        values = ", ".join(str(v) for v in worked.previous_appointments)
        print(f"\nworked example, patient P-1399 in date order: {values}")


def signal(df: pd.DataFrame) -> None:
    rule("5. Signal assessment (cancellations removed)")

    d = df[df.appointment_outcome != "Cancelled"].copy()
    d["y"] = (d.appointment_outcome == "No-Show").astype(int)

    print("point-biserial correlation with the no-show target")
    for col in NUMERIC:
        print(f"  {col:<24}{d[col].corr(d.y):>7.3f}")

    for col in CATEGORICAL:
        print(f"\nno-show rate by {col}")
        table = d.groupby(col, dropna=False)["y"].agg(["mean", "count"]).sort_values("mean", ascending=False)
        for name, row in table.iterrows():
            label = "none sent" if pd.isna(name) else str(name)
            print(f"  {label:<26}{row['mean'] * 100:>6.2f}%   n={int(row['count']):,}")

    print("\nno-show rate by previous_no_shows")
    table = d.groupby("previous_no_shows")["y"].agg(["mean", "count"])
    for name, row in table.iterrows():
        print(f"  {name:<26}{row['mean'] * 100:>6.2f}%   n={int(row['count']):,}")

    rule("Numeric ranges (full file, matching Appendix A)")
    print(df[NUMERIC].describe().loc[["mean", "min", "max"]].T.round(2).to_string())


def feasibility_probe(df: pd.DataFrame) -> None:
    """Section 4.6. A check on the design, not a modelling result.

    The split groups by patient so that no patient appears on both sides. No
    tuning is performed and preprocessing is fitted on the training split only.
    """
    rule("6. Feasibility probe (patient-grouped split, no tuning)")

    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    d = df[df.appointment_outcome != "Cancelled"].copy()
    d["y"] = (d.appointment_outcome == "No-Show").astype(int)

    X, y, groups = d[NUMERIC + CATEGORICAL], d.y, d.patient_id
    train_idx, test_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups)
    )

    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="None")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])

    candidates = [
        ("Stratified dummy", DummyClassifier(strategy="stratified", random_state=SEED)),
        ("Logistic Regression", LogisticRegression(max_iter=2000)),
        ("Gradient Boosting", GradientBoostingClassifier(random_state=SEED)),
    ]

    print(f"{'model':<22}{'ROC-AUC':>9}{'PR-AUC':>9}{'recall':>9}{'F1':>9}")
    for name, estimator in candidates:
        model = Pipeline([("preprocess", preprocess), ("estimator", estimator)])
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = model.predict_proba(X.iloc[test_idx])[:, 1]
        pred = model.predict(X.iloc[test_idx])
        print(
            f"{name:<22}"
            f"{roc_auc_score(y.iloc[test_idx], proba):>9.3f}"
            f"{average_precision_score(y.iloc[test_idx], proba):>9.3f}"
            f"{recall_score(y.iloc[test_idx], pred):>9.3f}"
            f"{f1_score(y.iloc[test_idx], pred):>9.3f}"
        )

    print(f"\ntest set: {len(test_idx):,} appointments, base rate {y.iloc[test_idx].mean() * 100:.1f}%")
    print("no patient appears in both the training and test sets")


def main() -> None:
    if not RAW.exists():
        raise SystemExit(f"raw file not found at {RAW}")

    print("HealthConnect Week 4 data profile")
    print(f"source: {RAW.name} (read only)")

    df = load()
    overview(df)
    completeness(df)
    consistency(df)
    history_integrity(df)
    signal(df)
    feasibility_probe(df)
    print("\ndone")


if __name__ == "__main__":
    main()
