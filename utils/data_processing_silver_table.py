import os
from datetime import datetime
import pyspark.sql.functions as F
from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType


def process_silver_attributes(snapshot_date_str, bronze_dir, silver_dir, spark):
    """
    clean and validate features_attributes bronze partition:
      - Drop PII columns (Name, SSN)
      - Age: strip trailing '_', cast to int, null out impossible values (> 100)
      - Occupation: map placeholder '______' values to null
      - Enforce schema types
    """
    partition_name = f"bronze_features_attributes_{snapshot_date_str.replace('-', '_')}.csv"
    filepath = bronze_dir + partition_name
    df = spark.read.csv(filepath, header=True, inferSchema=True)
    print(f"[silver_attributes] loaded from: {filepath} | row count: {df.count()}")

    # drop PII: Name and SSN are not ML features + carry compliance risk :(
    df = df.drop("Name", "SSN")

    # enforce types
    df = df.withColumn("Customer_ID", col("Customer_ID").cast(StringType()))
    df = df.withColumn("snapshot_date", col("snapshot_date").cast(DateType()))

    # age: strip any trailing '_' characters
    # cast to int, 
    # null out biologically impossible ages
    df = df.withColumn(
        "Age",
        F.when(
            F.regexp_replace(col("Age"), "[^0-9]", "").cast(IntegerType()) > 100,
            F.lit(None).cast(IntegerType())
        ).otherwise(
            F.regexp_replace(col("Age"), "[^0-9]", "").cast(IntegerType())
        )
    )

    # Occupation: rows with only underscores are placeholder unknowns
    # map to null
    df = df.withColumn(
        "Occupation",
        F.when(col("Occupation").rlike("^_+$"), F.lit(None).cast(StringType()))
         .otherwise(col("Occupation").cast(StringType()))
    )

    partition_name = f"silver_features_attributes_{snapshot_date_str.replace('-', '_')}.parquet"
    filepath = silver_dir + partition_name
    df.write.mode("overwrite").parquet(filepath)
    print(f"[silver_attributes] saved to: {filepath}")

    return df


def process_silver_financials(snapshot_date_str, bronze_dir, silver_dir, spark):
    """
    Clean and validate features_financials bronze partition:
      - Strip trailing '_' from numeric string columns and cast to correct types
      - Num_of_Loan: null out negatives (logically impossible); retain high positives
        — do not apply an arbitrary upper cap without domain evidence
      - Credit_History_Age: parse 'X Years and Y Months' string to total months (int)
      - Credit_Mix: map '_' sentinel to null
      - Payment_Behaviour: map junk values (non-standard patterns) to null
      - Amount_invested_monthly, Monthly_Balance: cast high-precision float strings
      - Enforce schema types on all columns
    """
    partition_name = f"bronze_features_financials_{snapshot_date_str.replace('-', '_')}.csv"
    filepath = bronze_dir + partition_name
    df = spark.read.csv(filepath, header=True, inferSchema=True)
    print(f"[silver_financials] loaded from: {filepath} | row count: {df.count()}")

    # enforce base types
    df = df.withColumn("Customer_ID", col("Customer_ID").cast(StringType()))
    df = df.withColumn("snapshot_date", col("snapshot_date").cast(DateType()))

    # Annual_Income: strip trailing '_', cast to float
    df = df.withColumn(
        "Annual_Income",
        F.regexp_replace(col("Annual_Income"), "_", "").cast(FloatType())
    )

    # Num_of_Loan: strip '_', 
    # null out negative values (corrupt), 
    # keep positives 
    df = df.withColumn("_Num_of_Loan_clean", F.regexp_replace(col("Num_of_Loan"), "_", "").cast(IntegerType()))
    df = df.withColumn(
        "Num_of_Loan",
        F.when(col("_Num_of_Loan_clean") < 0, F.lit(None).cast(IntegerType()))
         .otherwise(col("_Num_of_Loan_clean"))
    ).drop("_Num_of_Loan_clean")

    # Num_of_Delayed_Payment: string with occasional '_', 
    # cast to int
    df = df.withColumn(
        "Num_of_Delayed_Payment",
        F.regexp_replace(col("Num_of_Delayed_Payment"), "_", "").cast(IntegerType())
    )

    # Changed_Credit_Limit: cast to float (instead of str)
    df = df.withColumn(
        "Changed_Credit_Limit",
        F.regexp_replace(col("Changed_Credit_Limit"), "_", "").cast(FloatType())
    )

    # Outstanding_Debt: cast to float
    df = df.withColumn(
        "Outstanding_Debt",
        F.regexp_replace(col("Outstanding_Debt"), "_", "").cast(FloatType())
    )

    # Credit_History_Age: parse 'X Years and Y Months' -> total months
    # as int
    df = df.withColumn(
        "Credit_History_Age",
        F.when(
            col("Credit_History_Age").rlike(r"^\d+ Years? and \d+ Months?$"),
            (F.regexp_extract(col("Credit_History_Age"), r"(\d+) Years?", 1).cast(IntegerType()) * 12 +
             F.regexp_extract(col("Credit_History_Age"), r"(\d+) Months?", 1).cast(IntegerType()))
        ).otherwise(F.lit(None).cast(IntegerType()))
    )

    # Credit_Mix: valid values are Standard / Good / Bad; underscore rows are unknown
    df = df.withColumn(
        "Credit_Mix",
        F.when(col("Credit_Mix").isin(["Standard", "Good", "Bad"]), col("Credit_Mix"))
         .otherwise(F.lit(None).cast(StringType()))
    )

    # Payment_Behaviour: valid entries follow 'High_spent_...' / 'Low_spent_...' pattern
    # Junk values ('!@9#%8') are mapped to null
    df = df.withColumn(
        "Payment_Behaviour",
        F.when(col("Payment_Behaviour").rlike("^(High|Low)_spent_"), col("Payment_Behaviour"))
         .otherwise(F.lit(None).cast(StringType()))
    )

    # Amount_invested_monthly float 
    df = df.withColumn(
        "Amount_invested_monthly",
        col("Amount_invested_monthly").cast(FloatType())
    )

    # Monthly_Balance: float
    df = df.withColumn(
        "Monthly_Balance",
        col("Monthly_Balance").cast(FloatType())
    )

    # other cols
    df = df.withColumn("Monthly_Inhand_Salary", col("Monthly_Inhand_Salary").cast(FloatType()))
    df = df.withColumn("Num_Bank_Accounts", col("Num_Bank_Accounts").cast(IntegerType()))
    df = df.withColumn("Num_Credit_Card", col("Num_Credit_Card").cast(IntegerType()))
    df = df.withColumn("Interest_Rate", col("Interest_Rate").cast(IntegerType()))
    df = df.withColumn("Delay_from_due_date", col("Delay_from_due_date").cast(IntegerType()))
    df = df.withColumn("Num_Credit_Inquiries", col("Num_Credit_Inquiries").cast(FloatType()))
    df = df.withColumn("Credit_Utilization_Ratio", col("Credit_Utilization_Ratio").cast(FloatType()))
    df = df.withColumn("Total_EMI_per_month", col("Total_EMI_per_month").cast(FloatType()))

    partition_name = f"silver_features_financials_{snapshot_date_str.replace('-', '_')}.parquet"
    filepath = silver_dir + partition_name
    df.write.mode("overwrite").parquet(filepath)
    print(f"[silver_financials] saved to: {filepath}")

    return df


def process_silver_clickstream(snapshot_date_str, bronze_dir, silver_dir, spark):
    """
    Clean and validate feature_clickstream bronze partition:
      - fe_1 to fe_20 are already clean integers — just enforce types
      - Cast snapshot_date and Customer_ID
    Clickstream bronze contains all customers for a given month.
    """
    partition_name = f"bronze_features_clickstream_{snapshot_date_str.replace('-', '_')}.csv"
    filepath = bronze_dir + partition_name
    df = spark.read.csv(filepath, header=True, inferSchema=True)
    print(f"[silver_clickstream] loaded from: {filepath} | row count: {df.count()}")

    # Enforce types
    df = df.withColumn("Customer_ID", col("Customer_ID").cast(StringType()))
    df = df.withColumn("snapshot_date", col("snapshot_date").cast(DateType()))

    for i in range(1, 21):
        df = df.withColumn(f"fe_{i}", col(f"fe_{i}").cast(IntegerType()))

    partition_name = f"silver_features_clickstream_{snapshot_date_str.replace('-', '_')}.parquet"
    filepath = silver_dir + partition_name
    df.write.mode("overwrite").parquet(filepath)
    print(f"[silver_clickstream] saved to: {filepath}")

    return df
