from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator

SPLIT_ROOT = "hdfs://ids-namenode:9000/user/ids/prepared"
MODEL_PATH = "hdfs://ids-namenode:9000/user/ids/models/best_ids_model"

def score_split(model, df, name):
    preds = model.transform(df)
    f1 = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="f1"
    ).evaluate(preds)
    auc = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    ).evaluate(preds)
    print(f"  {name:<15} | F1: {f1:.4f} | AUC: {auc:.4f}")
    return f1, auc

def main():
    spark = SparkSession.builder.appName("IDS-Leakage-Overfit-Report").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    train_df = spark.read.parquet(f"{SPLIT_ROOT}/train").cache()
    eval_df = spark.read.parquet(f"{SPLIT_ROOT}/eval").cache()
    stream_df = spark.read.parquet(f"{SPLIT_ROOT}/stream_unseen").cache()
    model = PipelineModel.load(MODEL_PATH)

    feature_cols = [c for c in train_df.columns if c != "label"]

    print("\n================ IDS MODEL INTEGRITY REPORT ================")

    # 1. Exact duplicate leakage check (Train vs Eval, Train vs Stream)
    eval_overlap = eval_df.join(train_df.select(feature_cols).distinct(), on=feature_cols, how="inner").count()
    stream_overlap = stream_df.join(train_df.select(feature_cols).distinct(), on=feature_cols, how="inner").count()
    eval_pct = (eval_overlap / eval_df.count()) * 100
    stream_pct = (stream_overlap / stream_df.count()) * 100

    print("\n[1] DATA LEAKAGE CHECK (exact feature matches in train)")
    print(f"  Train <-> Eval overlap   : {eval_overlap:,} rows ({eval_pct:.2f}%)")
    print(f"  Train <-> Stream overlap : {stream_overlap:,} rows ({stream_pct:.2f}%)")
    if eval_pct < 1.0 and stream_pct < 1.0:
        print("  VERDICT: NO DATA LEAKAGE (negligible exact overlap)")
    else:
        print("  VERDICT: WARNING - Duplicate flows exist across splits (common in CICIDS2017)")

    # 2. Overfitting check (Train vs Eval vs Unseen Stream)
    print("\n[2] OVERFITTING CHECK (F1 & AUC gap)")
    tr_f1, tr_auc = score_split(model, train_df, "Train (50%)")
    ev_f1, ev_auc = score_split(model, eval_df, "Eval (20%)")
    st_f1, st_auc = score_split(model, stream_df, "Stream (30%)")

    f1_gap = abs(tr_f1 - ev_f1)
    auc_gap = abs(tr_auc - ev_auc)
    print(f"  Train-Eval Gap  | F1 diff: {f1_gap:.4f} | AUC diff: {auc_gap:.4f}")
    if f1_gap < 0.02 and auc_gap < 0.02:
        print("  VERDICT: NO OVERFITTING (generalizes consistently)")
    else:
        print("  VERDICT: WARNING - Possible overfitting detected")

    # 3. Class distribution consistency
    print("\n[3] CLASS BALANCE CHECK (label=1 attack rate)")
    for name, df in [("Train", train_df), ("Eval", eval_df), ("Stream", stream_df)]:
        total = df.count()
        attacks = df.filter(F.col("label") == 1.0).count()
        print(f"  {name:<7}: {attacks:,} / {total:,} ({(attacks / total) * 100:.2f}% attacks)")

    print("============================================================\n")
    spark.stop()

if __name__ == "__main__":
    main()