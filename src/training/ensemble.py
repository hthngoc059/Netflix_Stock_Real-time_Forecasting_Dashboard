from typing import Any, Dict, List, Tuple

import numpy as np
from pyspark.ml import PipelineModel
from pyspark.ml.feature import SQLTransformer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.training.evaluate import evaluate_spark_predictions
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _optimize_simplex_weights(
    y_close: np.ndarray,
    y_next_close: np.ndarray,
    preds_matrix: np.ndarray,
) -> np.ndarray:
    """Grid search non-negative weights over validation predictions minimizing price RMSE."""
    n_models = preds_matrix.shape[1]
    if n_models == 1:
        return np.array([1.0])

    best_w = np.full(n_models, 1.0 / n_models)
    best_rmse = float("inf")

    if n_models == 2:
        grid = np.linspace(0.0, 1.0, 21)
        candidates = [(w, 1.0 - w) for w in grid]
    elif n_models == 3:
        candidates = []
        steps = 20
        for i in range(steps + 1):
            for j in range(steps + 1 - i):
                k = steps - i - j
                candidates.append((i / steps, j / steps, k / steps))
    else:
        candidates = [tuple(best_w.tolist())]

    for w in candidates:
        w_arr = np.asarray(w, dtype=float)
        blended_ret = np.clip(preds_matrix @ w_arr, -0.5, 0.5)
        pred_close = y_close * np.exp(blended_ret)
        rmse = float(np.sqrt(np.mean((y_next_close - pred_close) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_w = w_arr

    return best_w


def build_weighted_ensemble(
    prep_model: PipelineModel,
    base_models: List[Tuple[str, Any, str]],
    val_df: DataFrame,
    test_df: DataFrame,
) -> Tuple[PipelineModel, Dict[str, Any], Dict[str, Any]]:
    """Combine fitted Spark base models via validation-optimized weighted average."""
    val_feat = prep_model.transform(val_df)
    for _, model, _ in base_models:
        val_feat = model.transform(val_feat)

    pred_cols = [pred_col for _, _, pred_col in base_models]
    val_pd = val_feat.select("Close", "Target_Next_Close", *pred_cols).toPandas()

    weights = _optimize_simplex_weights(
        val_pd["Close"].to_numpy(),
        val_pd["Target_Next_Close"].to_numpy(),
        val_pd[pred_cols].to_numpy(dtype=float),
    )

    terms = [f"({w:.4f} * {col})" for w, col in zip(weights, pred_cols)]
    sql_expr = f"SELECT *, ({' + '.join(terms)}) AS prediction FROM __THIS__"
    combiner = SQLTransformer(statement=sql_expr)

    stages = list(prep_model.stages) + [m for _, m, _ in base_models] + [combiner]
    ensemble_pipeline = PipelineModel(stages=stages)

    val_metrics = evaluate_spark_predictions(
        ensemble_pipeline.transform(val_df),
        model_name="WeightedEnsemble_SparkML",
        model_type="ensemble",
        deployable=True,
    )
    test_metrics = evaluate_spark_predictions(
        ensemble_pipeline.transform(test_df),
        model_name="WeightedEnsemble_SparkML",
        model_type="ensemble",
        deployable=True,
    )
    logger.info(
        "WeightedEnsemble weights=%s -> Val Price RMSE=%.4f, Test Price RMSE=%.4f, DA=%.2f%%",
        dict(zip([n for n, _, _ in base_models], [round(float(x), 3) for x in weights])),
        val_metrics["price_rmse"],
        test_metrics["price_rmse"],
        test_metrics["directional_accuracy"],
    )
    return ensemble_pipeline, val_metrics, test_metrics


def build_stacking_ensemble(
    prep_model: PipelineModel,
    base_models: List[Tuple[str, Any, str]],
    val_df: DataFrame,
    test_df: DataFrame,
    label_col: str = "Target_Log_Return",
) -> Tuple[PipelineModel, Dict[str, Any], Dict[str, Any]]:
    """Train Ridge meta-learner on validation predictions of Spark base models."""
    val_feat = prep_model.transform(val_df)
    for _, model, _ in base_models:
        val_feat = model.transform(val_feat)

    pred_cols = [pred_col for _, _, pred_col in base_models]
    meta_assembler = VectorAssembler(
        inputCols=pred_cols,
        outputCol="meta_features",
        handleInvalid="skip",
    )
    val_meta = meta_assembler.transform(val_feat)
    meta_lr = LinearRegression(
        featuresCol="meta_features",
        labelCol=label_col,
        predictionCol="prediction",
        regParam=0.05,
        elasticNetParam=0.0,
        maxIter=100,
    ).fit(val_meta)

    stages = list(prep_model.stages) + [m for _, m, _ in base_models] + [meta_assembler, meta_lr]
    stacking_pipeline = PipelineModel(stages=stages)

    val_metrics = evaluate_spark_predictions(
        stacking_pipeline.transform(val_df),
        model_name="StackingEnsemble_SparkML",
        model_type="ensemble",
        deployable=True,
    )
    test_metrics = evaluate_spark_predictions(
        stacking_pipeline.transform(test_df),
        model_name="StackingEnsemble_SparkML",
        model_type="ensemble",
        deployable=True,
    )
    logger.info(
        "StackingEnsemble -> Val Price RMSE=%.4f, Test Price RMSE=%.4f, DA=%.2f%%",
        val_metrics["price_rmse"],
        test_metrics["price_rmse"],
        test_metrics["directional_accuracy"],
    )
    return stacking_pipeline, val_metrics, test_metrics


def build_hybrid_linear_gbt(
    prep_model: PipelineModel,
    train_df: DataFrame,
    val_df: DataFrame,
    test_df: DataFrame,
    best_reg_param: float = 0.05,
    label_col: str = "Target_Log_Return",
    seed: int = 42,
) -> Tuple[PipelineModel, Dict[str, Any], Dict[str, Any]]:
    """Two-stage Spark hybrid: Ridge captures linear trend, GBT models nonlinear residuals."""
    tr_feat = prep_model.transform(train_df).cache()
    va_feat = prep_model.transform(val_df).cache()

    lr_stage = LinearRegression(
        featuresCol="scaled_features",
        labelCol=label_col,
        predictionCol="pred_linear",
        regParam=best_reg_param,
        elasticNetParam=0.0,
        maxIter=100,
    ).fit(tr_feat)

    tr_res = lr_stage.transform(tr_feat).withColumn(
        "hybrid_residual", F.col(label_col) - F.col("pred_linear")
    )

    best_gbt = None
    best_val_rmse = float("inf")
    for max_iter in (20, 40):
        for max_depth in (2, 3):
            gbt = GBTRegressor(
                featuresCol="raw_features",
                labelCol="hybrid_residual",
                predictionCol="pred_residual",
                maxIter=max_iter,
                maxDepth=max_depth,
                stepSize=0.05,
                subsamplingRate=0.8,
                seed=seed,
            ).fit(tr_res)

            candidate = PipelineModel(
                stages=list(prep_model.stages)
                + [
                    lr_stage,
                    gbt,
                    SQLTransformer(statement="SELECT *, (pred_linear + pred_residual) AS prediction FROM __THIS__"),
                ]
            )
            m = evaluate_spark_predictions(
                candidate.transform(val_df),
                model_name="Hybrid_Linear_GBT",
                model_type="hybrid",
            )
            if best_gbt is None or m["price_rmse"] < best_val_rmse:
                best_val_rmse = m["price_rmse"]
                best_gbt = gbt

    hybrid_pipeline = PipelineModel(
        stages=list(prep_model.stages)
        + [
            lr_stage,
            best_gbt,
            SQLTransformer(statement="SELECT *, (pred_linear + pred_residual) AS prediction FROM __THIS__"),
        ]
    )

    val_metrics = evaluate_spark_predictions(
        hybrid_pipeline.transform(val_df),
        model_name="Hybrid_Linear_GBT",
        model_type="hybrid",
        deployable=True,
    )
    test_metrics = evaluate_spark_predictions(
        hybrid_pipeline.transform(test_df),
        model_name="Hybrid_Linear_GBT",
        model_type="hybrid",
        deployable=True,
    )

    tr_feat.unpersist()
    va_feat.unpersist()
    logger.info(
        "Hybrid_Linear_GBT -> Val Price RMSE=%.4f, Test Price RMSE=%.4f, DA=%.2f%%",
        val_metrics["price_rmse"],
        test_metrics["price_rmse"],
        test_metrics["directional_accuracy"],
    )
    return hybrid_pipeline, val_metrics, test_metrics
