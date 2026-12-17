from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import (
    LogisticRegression,
    DecisionTreeClassifier,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    BinaryClassificationEvaluator,
)

TRAIN_PATH = "hdfs://ids-namenode:9000/user/ids/prepared/train"
EVAL_PATH = "hdfs://ids-namenode:9000/user/ids/prepared/eval"
MODEL_OUT_PATH = "hdfs://ids-namenode:9000/user/ids/models/best_ids_model"

def evaluate_predictions(preds, model_name):
    mc_eval = lambda m: MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName=m
    ).evaluate(preds)

    auc = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    ).evaluate(preds)

    acc = mc_eval("accuracy")
    prec = mc_eval("weightedPrecision")
    rec = mc_eval("weightedRecall")
    f1 = mc_eval("f1")

    print(f"\n--- {model_name} ---")
    print(f"  Accuracy : {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
    preds.groupBy("label").pivot("prediction", [0.0, 1.0]).count().fillna(0).orderBy("label").show()
    return f1

def main():
    spark = SparkSession.builder.appName("IDS-Job2-Train-Models").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    train_df = spark.read.parquet(TRAIN_PATH).cache()
    eval_df = spark.read.parquet(EVAL_PATH).cache()
    feature_cols = [c for c in train_df.columns if c != "label"]

    print(f"Train (50%): {train_df.count():,} | Eval (20%): {eval_df.count():,} | Features: {len(feature_cols)}")

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features", handleInvalid="skip")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=True)

    candidates = [
        ("LogisticRegression", LogisticRegression(labelCol="label", featuresCol="features", maxIter=50, regParam=0.01)),
        ("DecisionTree", DecisionTreeClassifier(labelCol="label", featuresCol="features", maxDepth=10, seed=42)),
        ("RandomForest", RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=50, maxDepth=10, seed=42)),
    ]

    best_f1, best_name, best_model = -1.0, None, None
    for name, clf in candidates:
        print(f"\nTraining {name} ...")
        model = Pipeline(stages=[assembler, scaler, clf]).fit(train_df)
        f1 = evaluate_predictions(model.transform(eval_df), name)
        if f1 > best_f1:
            best_f1, best_name, best_model = f1, name, model

    print(f"\n=== Best Model: {best_name} (F1 = {best_f1:.4f}) -> Saving to HDFS ===")
    best_model.write().overwrite().save(MODEL_OUT_PATH)
    spark.stop()

if __name__ == "__main__":
    main()