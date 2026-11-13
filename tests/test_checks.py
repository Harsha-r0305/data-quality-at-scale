"""Unit tests for Data Quality Checks (Basic and Statistical Suites)."""
import pandas as pd
import numpy as np
import pytest
from datetime import datetime, timedelta
from checks import run_checks, learn_baseline_stats, detection_scores

@pytest.fixture
def clean_row():
    """A single known-clean TLC trip record."""
    t0 = datetime(2023, 1, 15, 12, 0, 0)
    t1 = t0 + timedelta(minutes=15)
    return pd.DataFrame([{
        "tpep_pickup_datetime": t0,
        "tpep_dropoff_datetime": t1,
        "passenger_count": 1.0,
        "trip_distance": 2.5,
        "PULocationID": 161,
        "DOLocationID": 237,
        "payment_type": 1,
        "fare_amount": 16.50,
        "borough": "Manhattan"
    }])

def test_clean_row_passes(clean_row):
    """Known-good row must pass all basic and statistical checks."""
    stats = {"fare_per_mile_min": 3.20, "speed_mph_max": 50.0}
    flags, per_check, secs = run_checks(clean_row, suite="statistical", baseline_stats=stats)
    assert not flags.iloc[0], f"Clean row was incorrectly flagged: {per_check}"
    assert per_check["null_distance"] == 0
    assert per_check["fare_range"] == 0
    assert per_check["dropoff_after_pickup"] == 0
    assert per_check["duplicates"] == 0
    assert per_check["statistical_unit_distance"] == 0

def test_null_distance_flagged(clean_row):
    """Row with null distance must be flagged by null_distance."""
    bad = clean_row.copy()
    bad["trip_distance"] = np.nan
    flags, per_check, _ = run_checks(bad, suite="basic")
    assert flags.iloc[0]
    assert per_check["null_distance"] == 1

def test_null_passenger_flagged(clean_row):
    """Row with null passenger count must be flagged by null_passengers."""
    bad = clean_row.copy()
    bad["passenger_count"] = np.nan
    flags, per_check, _ = run_checks(bad, suite="basic")
    assert flags.iloc[0]
    assert per_check["null_passengers"] == 1

def test_fare_out_of_range_flagged(clean_row):
    """Fares < 0 or > 500 must be flagged by fare_range."""
    bad_high = clean_row.copy(); bad_high["fare_amount"] = 800.0
    bad_neg = clean_row.copy(); bad_neg["fare_amount"] = -10.0
    df = pd.concat([bad_high, bad_neg], ignore_index=True)
    flags, per_check, _ = run_checks(df, suite="basic")
    assert flags.all()
    assert per_check["fare_range"] == 2

def test_distance_out_of_range_flagged(clean_row):
    """Distance > 100 must be flagged by distance_range."""
    bad = clean_row.copy()
    bad["trip_distance"] = 150.0
    flags, per_check, _ = run_checks(bad, suite="basic")
    assert flags.iloc[0]
    assert per_check["distance_range"] == 1

def test_passenger_out_of_range_flagged(clean_row):
    """Passenger count > 6 must be flagged by passenger_range."""
    bad = clean_row.copy()
    bad["passenger_count"] = 9.0
    flags, per_check, _ = run_checks(bad, suite="basic")
    assert flags.iloc[0]
    assert per_check["passenger_range"] == 1

def test_time_swap_flagged(clean_row):
    """Dropoff timestamp before pickup must be flagged by dropoff_after_pickup."""
    bad = clean_row.copy()
    pu = bad["tpep_pickup_datetime"].copy()
    do = bad["tpep_dropoff_datetime"].copy()
    bad["tpep_pickup_datetime"] = do
    bad["tpep_dropoff_datetime"] = pu
    flags, per_check, _ = run_checks(bad, suite="basic")
    assert flags.iloc[0]
    assert per_check["dropoff_after_pickup"] == 1

def test_duplicate_flagged(clean_row):
    """Appended duplicate row must be flagged while first row passes."""
    df = pd.concat([clean_row, clean_row], ignore_index=True)
    flags, per_check, _ = run_checks(df, suite="basic")
    assert not flags.iloc[0], "First row should not be flagged"
    assert flags.iloc[1], "Duplicate second row must be flagged"
    assert per_check["duplicates"] == 1

def test_statistical_unit_distance_flagged(clean_row):
    """Miles-as-km shift: passes basic range check, but flagged by statistical check."""
    bad = clean_row.copy()
    # 3.0 miles trip ($13.00 fare) -> multiplied by 1.609 to 4.827 km
    # In basic suite: 4.827 is inside [0, 100], so it passes basic checks!
    bad["trip_distance"] = 3.0 * 1.609
    bad["fare_amount"] = 13.00
    
    # 1. Basic suite passes (false negative for basic suite)
    flags_basic, per_basic, _ = run_checks(bad, suite="basic")
    assert not flags_basic.iloc[0], "Basic range suite should fail to catch miles-as-km"
    
    # 2. Statistical suite catches it
    stats = {"fare_per_mile_min": 3.20, "speed_mph_max": 50.0}
    flags_stat, per_stat, _ = run_checks(bad, suite="statistical", baseline_stats=stats)
    assert flags_stat.iloc[0], "Statistical suite must catch miles-as-km unit conversion"
    assert per_stat["statistical_unit_distance"] == 1

def test_detection_scores():
    """Verify precision, recall, and f1 score computations."""
    truth = pd.Series([1, 1, 0, 0, 1])
    flags = pd.Series([1, 0, 0, 1, 1])
    scores = detection_scores(flags, truth)
    assert scores["tp"] == 2
    assert scores["fp"] == 1
    assert scores["fn"] == 1
    assert scores["precision"] == 2 / 3
    assert scores["recall"] == 2 / 3
