import os
from datetime import datetime
from pyspark.sql.functions import col


def process_bronze_attributes(snapshot_date_str, bronze_dir, spark):
    # for a given snapshot_date, ingest features_attributes.csv into bronze layer
    # doesn't do any transformations -> just raw ingestion 
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")

    df = spark.read.csv("./data/features_attributes.csv", header=True, inferSchema=True)
    df = df.filter(col("snapshot_date") == snapshot_date)

    row_count = df.count()
    print(f"[bronze_attributes] {snapshot_date_str} | row count: {row_count}")

    partition_name = f"bronze_features_attributes_{snapshot_date_str.replace('-', '_')}.csv"
    filepath = bronze_dir + partition_name
    df.toPandas().to_csv(filepath, index=False)
    print(f"[bronze_attributes] saved to: {filepath}")

    return df


def process_bronze_financials(snapshot_date_str, bronze_dir, spark):
    # for a given snapshot date, ingest features_financials.csv into bronze
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")

    df = spark.read.csv("./data/features_financials.csv", header=True, inferSchema=True)
    df = df.filter(col("snapshot_date") == snapshot_date)

    row_count = df.count()
    print(f"[bronze_financials] {snapshot_date_str} | row count: {row_count}")

    partition_name = f"bronze_features_financials_{snapshot_date_str.replace('-', '_')}.csv"
    filepath = bronze_dir + partition_name
    df.toPandas().to_csv(filepath, index=False)
    print(f"[bronze_financials] saved to: {filepath}")

    return df


def process_bronze_clickstream(snapshot_date_str, bronze_dir, spark):
    # ingest feature_clickstream.csv for a given snapshot_date into bronze
    # each partition is one month of behavioral data for all customers active that month
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")

    df = spark.read.csv("./data/feature_clickstream.csv", header=True, inferSchema=True)
    df = df.filter(col("snapshot_date") == snapshot_date)

    row_count = df.count()
    print(f"[bronze_clickstream] {snapshot_date_str} | row count: {row_count}")

    partition_name = f"bronze_features_clickstream_{snapshot_date_str.replace('-', '_')}.csv"
    filepath = bronze_dir + partition_name
    df.toPandas().to_csv(filepath, index=False)
    print(f"[bronze_clickstream] saved to: {filepath}")

    return df
