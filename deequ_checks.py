"""PyDeequ / Apache Spark Reference Implementation of Core Data Quality Checks.

This module provides the PyDeequ VerificationSuite implementation matching the
basic Great Expectations suite: completeness, uniqueness, and value ranges.

Note: Requires Apache Spark and Java 8/11. If Java is not present in the runtime
environment, this module can be executed on a remote Spark cluster or Databricks.
"""
import sys

def run_deequ_verification(spark_df=None):
    """Run Deequ checks on a Spark DataFrame."""
    try:
        from pyspark.sql import SparkSession
        import pydeequ
        from pydeequ.checks import Check, CheckLevel
        from pydeequ.verification import VerificationSuite, VerificationResult
    except ImportError as e:
        print(f"[PyDeequ] Optional dependency not installed or Java missing: {e}")
        print("[PyDeequ] To run on a Spark cluster: pip install pyspark pydeequ")
        return None

    if spark_df is None:
        print("[PyDeequ] No Spark DataFrame provided.")
        return None

    spark = SparkSession.builder.getOrCreate()
    check = (
        Check(spark, CheckLevel.Error, "NYC TLC Core Data Quality Checks")
        .hasCompleteness("trip_distance", lambda x: x == 1.0)
        .hasCompleteness("passenger_count", lambda x: x == 1.0)
        .isNonNegative("fare_amount")
        .isLessThanOrEqualTo("fare_amount", 500.0)
        .isNonNegative("trip_distance")
        .isLessThanOrEqualTo("trip_distance", 100.0)
        .isGreaterThanOrEqualTo("passenger_count", 1)
        .isLessThanOrEqualTo("passenger_count", 6)
        .hasUniqueKey(["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID", "trip_distance", "fare_amount"])
    )

    checkResult = (
        VerificationSuite(spark)
        .onData(spark_df)
        .addCheck(check)
        .run()
    )

    result_df = VerificationResult.checkResults_to_data_frame(spark, checkResult)
    return result_df

if __name__ == "__main__":
    print("PyDeequ Reference Suite initialized.")
    run_deequ_verification(None)
