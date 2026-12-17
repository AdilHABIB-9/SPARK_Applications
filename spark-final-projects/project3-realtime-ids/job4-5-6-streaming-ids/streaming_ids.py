from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, DoubleType
from pyspark.ml import PipelineModel

KAFKA_BOOTSTRAP = "ids-kafka:9092"
IN_TOPIC = "network-events"
ALERT_TOPIC = "intrusion-alerts"
TRAIN_PATH = "hdfs://ids-namenode:9000/user/ids/prepared/train"
MODEL_PATH = "hdfs://ids-namenode:9000/user/ids/models/best_ids_model"
ALERTS_HDFS = "hdfs://ids-namenode:9000/user/ids/alerts"
INCOMING_HDFS = "hdfs://ids-namenode:9000/user/ids/prepared/incoming_events"
CHK_ROOT = "hdfs://ids-namenode:9000/user/ids/checkpoints"

def main():
    spark = SparkSession.builder.appName("IDS-Jobs456-Streaming").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    sample_schema = spark.read.parquet(TRAIN_PATH).schema
    feature_cols = [f.name for f in sample_schema.fields if f.name != "label"]
    json_schema = StructType(
        [StructField(f.name, f.dataType, True) for f in sample_schema.fields]
        + [StructField("event_time", DoubleType(), True)]
    )

    model = PipelineModel.load(MODEL_PATH)

    raw_stream = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe", IN_TOPIC)
        .option("startingOffsets", "latest")
        .load()
    )

    events = (
        raw_stream
        .select(F.from_json(F.col("value").cast("string"), json_schema).alias("data"))
        .select("data.*")
        .withColumn("event_ts", F.to_timestamp(F.from_unixtime(F.col("event_time"))))
        .dropna(subset=feature_cols)
    )

    preds = model.transform(events)

    # Sink 1: Alerts -> Kafka
    alerts = (
        preds.filter(F.col("prediction") == 1.0)
        .select(
            F.col("event_ts"),
            F.col("label").alias("actual_label"),
            F.col("prediction").alias("predicted_label"),
            F.col("probability").cast("string").alias("probability"),
        )
    )

    q_kafka = (
        alerts
        .select(F.to_json(F.struct("*")).alias("value"))
        .writeStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("topic", ALERT_TOPIC)
        .option("checkpointLocation", f"{CHK_ROOT}/kafka_alerts")
        .start()
    )

    # Sink 2: Alerts -> HDFS Parquet
    q_alerts_hdfs = (
        alerts
        .writeStream
        .format("parquet")
        .option("path", ALERTS_HDFS)
        .option("checkpointLocation", f"{CHK_ROOT}/hdfs_alerts")
        .outputMode("append")
        .start()
    )

    # Sink 3: ALL incoming events (full features + actual label + prediction) -> HDFS for retraining
    q_retrain_hdfs = (
        preds
        .select(feature_cols + ["label", "prediction", "event_ts"])
        .writeStream
        .format("parquet")
        .option("path", INCOMING_HDFS)
        .option("checkpointLocation", f"{CHK_ROOT}/hdfs_incoming")
        .outputMode("append")
        .start()
    )

    # Job 6: 10-second tumbling window aggregations (console)
    window_stats = (
        preds
        .withWatermark("event_ts", "20 seconds")
        .groupBy(F.window(F.col("event_ts"), "10 seconds"))
        .agg(
            F.count("*").alias("total_events"),
            F.sum(F.when(F.col("prediction") == 1.0, 1).otherwise(0)).alias("attack_count"),
            F.sum(F.when(F.col("prediction") == 0.0, 1).otherwise(0)).alias("benign_count"),
        )
        .withColumn("attack_rate_pct", F.round((F.col("attack_count") / F.col("total_events")) * 100, 2))
    )

    q_win = (
        window_stats
        .writeStream
        .outputMode("update")
        .format("console")
        .option("truncate", False)
        .option("checkpointLocation", f"{CHK_ROOT}/window_console")
        .start()
    )

    spark.streams.awaitAnyTermination()

if __name__ == "__main__":
    main()