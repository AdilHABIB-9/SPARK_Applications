import json
import time
from kafka import KafkaProducer
from pyspark.sql import SparkSession

KAFKA_BOOTSTRAP = "ids-kafka:9092"
TOPIC = "network-events"
STREAM_PATH = "hdfs://ids-namenode:9000/user/ids/prepared/stream_unseen"

def send_partition(rows):
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        batch_size=65536,
        linger_ms=10,
        acks=1,
    )
    count = 0
    for row in rows:
        event = row.asDict()
        event["event_time"] = time.time()
        producer.send(TOPIC, value=event)
        count += 1
        if count % 2000 == 0:
            producer.flush()
    producer.flush()
    producer.close()
    print(f"[Executor] Sent {count:,} events to '{TOPIC}'", flush=True)

def main():
    spark = SparkSession.builder.appName("IDS-Job3-Producer").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    df = spark.read.parquet(STREAM_PATH)
    print(f"Streaming {STREAM_PATH} -> '{TOPIC}' via cluster executors...", flush=True)

    df.foreachPartition(send_partition)

    print("Done streaming all partitions to Kafka.", flush=True)
    spark.stop()

if __name__ == "__main__":
    main()