import os
import glob
from datetime import datetime
import pyspark

import utils.data_processing_bronze_table
import utils.data_processing_silver_table
import utils.data_processing_gold_table


# setup spark
spark = pyspark.sql.SparkSession.builder \
    .appName("assignment1_feature_store") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")


# helpers for date range 
def generate_first_of_month_dates(start_date_str, end_date_str):
    start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
    end_date   = datetime.strptime(end_date_str,   "%Y-%m-%d")

    dates = []
    current = datetime(start_date.year, start_date.month, 1)
    while current <= end_date:
        dates.append(current.strftime("%Y-%m-%d"))
        if current.month == 12:
            current = datetime(current.year + 1, 1, 1)
        else:
            current = datetime(current.year, current.month + 1, 1)
    return dates


# features_attributes and features_financials: Jan 2023 – Jan 2025 (25 months)
dates_attrs_fin = generate_first_of_month_dates("2023-01-01", "2025-01-01")

# feature_clickstream: Jan 2023 – Dec 2024 (24 months)
dates_click = generate_first_of_month_dates("2023-01-01", "2024-12-01")

# gold feature store: intersection of attrs/fin and clickstream date ranges
dates_gold = generate_first_of_month_dates("2023-01-01", "2024-12-01")

print("Dates to process (attrs/fin):", dates_attrs_fin)
print("Dates to process (clickstream / gold):", dates_click)


# setup the directories
bronze_attrs_dir  = "datamart/bronze/features_attributes/"
bronze_fin_dir    = "datamart/bronze/features_financials/"
bronze_click_dir  = "datamart/bronze/features_clickstream/"

silver_attrs_dir  = "datamart/silver/features_attributes/"
silver_fin_dir    = "datamart/silver/features_financials/"
silver_click_dir  = "datamart/silver/features_clickstream/"

gold_feature_dir  = "datamart/gold/feature_store/"

for directory in [
    bronze_attrs_dir, bronze_fin_dir, bronze_click_dir,
    silver_attrs_dir, silver_fin_dir, silver_click_dir,
    gold_feature_dir,
]:
    os.makedirs(directory, exist_ok=True)


# bronze: raw ingestion
print("\n=== BRONZE: features_attributes ===")
for date_str in dates_attrs_fin:
    utils.data_processing_bronze_table.process_bronze_attributes(date_str, bronze_attrs_dir, spark)

print("\n=== BRONZE: features_financials ===")
for date_str in dates_attrs_fin:
    utils.data_processing_bronze_table.process_bronze_financials(date_str, bronze_fin_dir, spark)

print("\n=== BRONZE: feature_clickstream ===")
for date_str in dates_click:
    utils.data_processing_bronze_table.process_bronze_clickstream(date_str, bronze_click_dir, spark)


# silver: clean & validate
print("\n=== SILVER: features_attributes ===")
for date_str in dates_attrs_fin:
    utils.data_processing_silver_table.process_silver_attributes(date_str, bronze_attrs_dir, silver_attrs_dir, spark)

print("\n=== SILVER: features_financials ===")
for date_str in dates_attrs_fin:
    utils.data_processing_silver_table.process_silver_financials(date_str, bronze_fin_dir, silver_fin_dir, spark)

print("\n=== SILVER: feature_clickstream ===")
for date_str in dates_click:
    utils.data_processing_silver_table.process_silver_clickstream(date_str, bronze_click_dir, silver_click_dir, spark)


# gold: feature store
print("\n=== GOLD: feature_store ===")
for date_str in dates_gold:
    utils.data_processing_gold_table.process_gold_feature_store(
        date_str,
        silver_attrs_dir,
        silver_fin_dir,
        silver_click_dir,
        gold_feature_dir,
        spark,
    )


# final output -- just do sanity check and pray
print("\n=== Gold feature store — final inspection ===")
gold_files = glob.glob(gold_feature_dir + "*.parquet")
# read parquet directories and check individual partition files
df_gold = spark.read.parquet(*gold_files)
print(f"Total rows: {df_gold.count()}")
print(f"Total columns: {len(df_gold.columns)}")
df_gold.show(5)
df_gold.printSchema()
