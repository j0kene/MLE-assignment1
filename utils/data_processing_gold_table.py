import os
from datetime import datetime
import pyspark.sql.functions as F
from pyspark.sql.functions import col
from pyspark.sql.types import StringType, DateType


def process_gold_feature_store(
    snapshot_date_str,
    silver_attrs_dir,
    silver_fin_dir,
    silver_click_dir,
    gold_dir,
    spark
):
    """
    Build one partition of the gold feature store for a given snapshot_date.

    Joins three silver feature tables on (Customer_ID, snapshot_date):
      - silver_features_attributes  (demographic features at loan application)
      - silver_features_financials  (financial profile at loan application)
      - silver_features_clickstream (behavioural signals at loan application month)

    Anti-leakage is enforced structurally:
      - features_attributes partitions only contain customers whose loan_start_date
        equals snapshot_date, 
      - so the clickstream join on (Customer_ID, snapshot_date)
        can only pull behavioural data from the exact application month 
      - and not the future stuffs

    Output: one row per customer who applied for a loan in snapshot_date's month.
    This table is directly joinable to gold_label_store aka stuffs in lab 2 on
    (Customer_ID, snapshot_date) -- and will produce the ML training dataset.
    """
    attrs_path = silver_attrs_dir + f"silver_features_attributes_{snapshot_date_str.replace('-', '_')}.parquet"
    fin_path   = silver_fin_dir   + f"silver_features_financials_{snapshot_date_str.replace('-', '_')}.parquet"
    click_path = silver_click_dir + f"silver_features_clickstream_{snapshot_date_str.replace('-', '_')}.parquet"

    # clickstream only covers 2023-01 to 2024-12
    # so we skip dates beyond that range
    if not os.path.exists(click_path):
        print(f"[gold_feature_store] {snapshot_date_str} | no clickstream partition — skipping")
        return None

    df_attrs = spark.read.parquet(attrs_path)
    df_fin   = spark.read.parquet(fin_path)
    df_click = spark.read.parquet(click_path)

    print(
        f"[gold_feature_store] {snapshot_date_str} | "
        f"attrs={df_attrs.count()}, fin={df_fin.count()}, click={df_click.count()}"
    )

    # join attrs + fin on (Customer_ID, snapshot_date)
    # both partitions have snapshot_date = loan_start_date for the customers
    df = df_attrs.join(df_fin, on=["Customer_ID", "snapshot_date"], how="inner")

    # join in clickstream on (Customer_ID, snapshot_date)
    # click partition at date T has all customers' behavioural data for month T
    # ensures we only keep rows matching the loan application month
    df = df.join(df_click, on=["Customer_ID", "snapshot_date"], how="inner")

    row_count = df.count()
    print(f"[gold_feature_store] {snapshot_date_str} | output row count: {row_count}")

    partition_name = f"gold_feature_store_{snapshot_date_str.replace('-', '_')}.parquet"
    filepath = gold_dir + partition_name
    df.write.mode("overwrite").parquet(filepath)
    print(f"[gold_feature_store] saved to: {filepath}")

    return df
