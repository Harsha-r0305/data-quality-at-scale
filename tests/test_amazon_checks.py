"""Unit tests for Amazon Reviews Data Quality Checks (Basic and Statistical Suites)."""
import numpy as np
import pandas as pd
import pytest
from amazon_checks import run_amazon_checks, learn_amazon_baseline_stats, detection_scores
from amazon_common import MIN_TIMESTAMP_MS, MAX_TIMESTAMP_MS


@pytest.fixture
def clean_review_row():
    """A single known-clean Amazon Appliances review record."""
    return pd.DataFrame([{
        "user_id": "U12345678",
        "parent_asin": "B01N0TQ0OH",
        "asin": "B01N0TQ0OH",
        "timestamp": 1600000000000,
        "rating": 5.0,
        "helpful_vote": 2,
        "verified_purchase": True,
        "title": "Works great and easy to install",
        "text": "Great replacement filter for my refrigerator. Works perfectly and easy installation.",
        "store": "Whirlpool",
        "average_rating": 4.6,
        "rating_number": 150,
    }])


def test_clean_review_passes(clean_review_row):
    """Known-good review row must pass all basic and statistical checks."""
    stats = {"max_rating_dev": 2.8, "helpful_max": 250.0}
    flags, per_check, secs = run_amazon_checks(clean_review_row, suite="statistical", baseline_stats=stats)
    assert not flags.iloc[0], f"Clean review was incorrectly flagged: {per_check}"
    assert per_check["null_rating"] == 0
    assert per_check["rating_range"] == 0
    assert per_check["timestamp_range"] == 0
    assert per_check["duplicates"] == 0
    assert per_check["statistical_rating_inversion"] == 0


def test_null_rating_flagged(clean_review_row):
    """Row with null rating must be flagged by null_rating."""
    bad = clean_review_row.copy()
    bad["rating"] = np.nan
    flags, per_check, _ = run_amazon_checks(bad, suite="basic")
    assert flags.iloc[0]
    assert per_check["null_rating"] == 1


def test_null_helpful_flagged(clean_review_row):
    """Row with null helpful_vote must be flagged by null_helpful."""
    bad = clean_review_row.copy()
    bad["helpful_vote"] = np.nan
    flags, per_check, _ = run_amazon_checks(bad, suite="basic")
    assert flags.iloc[0]
    assert per_check["null_helpful"] == 1


def test_rating_out_of_range_flagged(clean_review_row):
    """Ratings < 1.0 or > 5.0 must be flagged by rating_range."""
    bad_high = clean_review_row.copy(); bad_high["rating"] = 100.0
    bad_low = clean_review_row.copy(); bad_low["rating"] = 0.5
    df = pd.concat([bad_high, bad_low], ignore_index=True)
    flags, per_check, _ = run_amazon_checks(df, suite="basic")
    assert flags.all()
    assert per_check["rating_range"] == 2


def test_helpful_negative_flagged(clean_review_row):
    """Helpful votes < 0 must be flagged by helpful_range."""
    bad = clean_review_row.copy()
    bad["helpful_vote"] = -5
    flags, per_check, _ = run_amazon_checks(bad, suite="basic")
    assert flags.iloc[0]
    assert per_check["helpful_range"] == 1


def test_future_timestamp_flagged(clean_review_row):
    """Timestamp in far future must be flagged by timestamp_range."""
    bad = clean_review_row.copy()
    bad["timestamp"] = MAX_TIMESTAMP_MS + 500000000000
    flags, per_check, _ = run_amazon_checks(bad, suite="basic")
    assert flags.iloc[0]
    assert per_check["timestamp_range"] == 1


def test_duplicate_review_flagged(clean_review_row):
    """Appended duplicate review must be flagged while first row passes."""
    df = pd.concat([clean_review_row, clean_review_row], ignore_index=True)
    flags, per_check, _ = run_amazon_checks(df, suite="basic")
    assert not flags.iloc[0], "First row should not be flagged"
    assert flags.iloc[1], "Duplicate second row must be flagged"
    assert per_check["duplicates"] == 1


def test_rating_inversion_blindspot_and_statistical_detection(clean_review_row):
    """Rating inversion: passes basic range check, but caught by statistical suite."""
    bad = clean_review_row.copy()
    # Invert 5.0 rating to 1.0 rating
    # Review text says: "Great replacement filter for my refrigerator. Works perfectly..."
    bad["rating"] = 1.0
    
    # 1. Basic suite passes (false negative: 1.0 is inside [1.0, 5.0])
    flags_basic, per_basic, _ = run_amazon_checks(bad, suite="basic")
    assert not flags_basic.iloc[0], "Basic range suite should fail to catch rating inversion"
    
    # 2. Statistical suite catches it via bivariate sentiment-rating disparity
    stats = {"max_rating_dev": 2.8, "helpful_max": 250.0}
    flags_stat, per_stat, _ = run_amazon_checks(bad, suite="statistical", baseline_stats=stats)
    assert flags_stat.iloc[0], "Statistical suite must catch rating inversion"
    assert per_stat["statistical_rating_inversion"] == 1


def test_amazon_detection_scores():
    """Verify precision, recall, and f1 score computations."""
    truth = pd.Series([1, 1, 0, 0, 1])
    flags = pd.Series([1, 0, 0, 1, 1])
    scores = detection_scores(flags, truth)
    assert scores["tp"] == 2
    assert scores["fp"] == 1
    assert scores["fn"] == 1
    assert scores["precision"] == 2 / 3
    assert scores["recall"] == 2 / 3

