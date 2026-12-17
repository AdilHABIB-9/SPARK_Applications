from functools import reduce
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

RAW_DIR = "hdfs://ids-namenode:9000/user/ids/raw"
SPLIT_ROOT = "hdfs://ids-namenode:9000/user/ids/prepared"

def main():
    spark = (
        SparkSession.builder
        .appName("IDS-Job1-EDA-Prep-Split")
        .config("spark.sql.parquet.enableVectorizedReader", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    # List individual parquet files via Hadoop FS
    hadoop_conf = spark._jsc.hadoopConfiguration()
    fs_path = spark._jvm.org.apache.hadoop.fs.Path(RAW_DIR)
    fs = fs_path.getFileSystem(hadoop_conf)
    file_paths = [
        f.getPath().toString()
        for f in fs.listStatus(fs_path)
        if f.getPath().toString().endswith(".parquet")
    ]

    print(f"Found {len(file_paths)} parquet files")

    dfs = []
    for path in file_paths:
        tmp = spark.read.parquet(path)
        clean_cols = [c.strip().replace(" ", "_").replace("/", "_") for c in tmp.columns]
        tmp = tmp.toDF(*clean_cols)

        label_col = next((c for c in tmp.columns if c.lower() == "label"), None)
        if label_col is None:
            continue

        # Cast all non-label columns to double so schemas match across all 8 files
        exprs = [
            F.when(
                F.col(c).isNull() | F.isnan(F.col(c).cast(DoubleType())) |
                (F.col(c).cast(DoubleType()) == float("inf")) |
                (F.col(c).cast(DoubleType()) == float("-inf")),
                F.lit(None).cast(DoubleType())
            ).otherwise(F.col(c).cast(DoubleType())).alias(c)
            for c in tmp.columns if c != label_col
        ]
        exprs.append(
            F.when(F.lower(F.trim(F.col(label_col).cast("string"))) == "benign", F.lit(0.0))
             .otherwise(F.lit(1.0)).alias("label")
        )
        dfs.append(tmp.select(*exprs))

    df_clean = reduce(DataFrame.unionByName, dfs).dropna()

    # 50% Train / 20% Eval / 30% Unseen Live Stream split
    train_df, eval_df, stream_df = df_clean.randomSplit([0.5, 0.2, 0.3], seed=42)

    print(f"Total clean rows : {df_clean.count():,}")
    print(f"  Train (50%)    : {train_df.count():,}")
    print(f"  Eval  (20%)    : {eval_df.count():,}")
    print(f"  Stream (30%)   : {stream_df.count():,}")

    train_df.write.mode("overwrite").parquet(f"{SPLIT_ROOT}/train")
    eval_df.write.mode("overwrite").parquet(f"{SPLIT_ROOT}/eval")
    stream_df.write.mode("overwrite").parquet(f"{SPLIT_ROOT}/stream_unseen")

    print("Saved train, eval, and stream_unseen splits to HDFS.")
    spark.stop()

if __name__ == "__main__":
    main()