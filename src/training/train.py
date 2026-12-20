import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.ml import PipelineModel
from pyspark.ml.regression import (
    DecisionTreeRegressor,
    FMRegressor,
    GBTRegressor,
    GeneralizedLinearRegression,
    LinearRegression,
    RandomForestRegressor,
)
from pyspark.sql import DataFrame

from config import CLEAN_DATA_PATH, FEATURED_DATA_PATH, TICKER
from src.training.backtest import run_walk_forward_backtest
from src.training.data_prep import (
    fit_preprocessing_pipeline,
    get_feature_columns,
    load_modeling_dataset,
    temporal_split,
)
from src.training.deep_learning_models import run_deep_learning_benchmarks
from src.training.ensemble import (
    build_hybrid_linear_gbt,
    build_stacking_ensemble,
    build_weighted_ensemble,
)
from src.training.evaluate import (
    evaluate_naive_baseline,
    evaluate_spark_predictions,
    export_comparison_results,
)
from src.training.time_series_models import run_time_series_benchmarks
from src.utils.config_loader import (
    BACKTEST_RESULTS_CSV,
    BACKTEST_SUMMARY_JSON,
    BEST_MODEL_DIR,
    BEST_MODEL_METADATA_PATH,
    MODEL_COMPARISON_CSV,
    MODEL_COMPARISON_JSON,
    get_model_config,
)
from src.utils.logger import get_logger
from src.utils.spark_session import get_spark_session

logger = get_logger(__name__)


def _tune_estimator(
    prep_model: PipelineModel,
    tr_feat: DataFrame,
    val_df: DataFrame,
    model_name: str,
    model_type: str,
    candidates: List[Tuple[Dict[str, Any], Any]],
) -> Tuple[PipelineModel, Any, Dict[str, Any], Dict[str, Any]]:
    best_pipeline = None
    best_est_model = None
    best_params: Dict[str, Any] = {}
    best_val_metrics: Dict[str, Any] = {"price_rmse": float("inf")}

    for params, estimator in candidates:
        fitted_est = estimator.fit(tr_feat)
        pipeline = PipelineModel(stages=list(prep_model.stages) + [fitted_est])
        val_m = evaluate_spark_predictions(
            pipeline.transform(val_df),
            model_name=model_name,
            model_type=model_type,
        )
        if val_m["price_rmse"] < best_val_metrics["price_rmse"]:
            best_pipeline = pipeline
            best_est_model = fitted_est
            best_params = params
            best_val_metrics = val_m

    return best_pipeline, best_est_model, best_params, best_val_metrics


def _make_backtest_builder(
    winner_name: str,
    winner_params: Dict[str, Any],
    feature_cols: List[str],
    label_col: str,
    seed: int,
) -> Callable[[DataFrame, DataFrame], PipelineModel]:
    def _builder(tr_df: DataFrame, va_df: DataFrame) -> PipelineModel:
        prep = fit_preprocessing_pipeline(tr_df, feature_cols)
        tr_f = prep.transform(tr_df).cache()
        try:
            if winner_name == "LinearRegression_Ridge":
                est = LinearRegression(
                    featuresCol="scaled_features",
                    labelCol=label_col,
                    predictionCol="prediction",
                    regParam=float(winner_params.get("regParam", 0.1)),
                    elasticNetParam=0.0,
                    maxIter=100,
                ).fit(tr_f)
                return PipelineModel(stages=list(prep.stages) + [est])

            if winner_name == "LinearRegression_ElasticNet":
                est = LinearRegression(
                    featuresCol="scaled_features",
                    labelCol=label_col,
                    predictionCol="prediction",
                    regParam=float(winner_params.get("regParam", 0.05)),
                    elasticNetParam=0.5,
                    maxIter=100,
                ).fit(tr_f)
                return PipelineModel(stages=list(prep.stages) + [est])

            if winner_name == "GeneralizedLinearRegression":
                est = GeneralizedLinearRegression(
                    featuresCol="scaled_features",
                    labelCol=label_col,
                    predictionCol="prediction",
                    family="gaussian",
                    link="identity",
                    regParam=0.1,
                    maxIter=50,
                ).fit(tr_f)
                return PipelineModel(stages=list(prep.stages) + [est])

            if winner_name == "DecisionTreeRegressor":
                est = DecisionTreeRegressor(
                    featuresCol="raw_features",
                    labelCol=label_col,
                    predictionCol="prediction",
                    maxDepth=int(winner_params.get("maxDepth", 3)),
                    minInstancesPerNode=5,
                    seed=seed,
                ).fit(tr_f)
                return PipelineModel(stages=list(prep.stages) + [est])

            if winner_name == "RandomForestRegressor":
                est = RandomForestRegressor(
                    featuresCol="raw_features",
                    labelCol=label_col,
                    predictionCol="prediction",
                    numTrees=int(winner_params.get("numTrees", 50)),
                    maxDepth=int(winner_params.get("maxDepth", 3)),
                    minInstancesPerNode=5,
                    subsamplingRate=0.8,
                    seed=seed,
                ).fit(tr_f)
                return PipelineModel(stages=list(prep.stages) + [est])

            if winner_name == "GBTRegressor":
                est = GBTRegressor(
                    featuresCol="raw_features",
                    labelCol=label_col,
                    predictionCol="prediction",
                    maxIter=int(winner_params.get("maxIter", 30)),
                    maxDepth=int(winner_params.get("maxDepth", 2)),
                    stepSize=float(winner_params.get("stepSize", 0.05)),
                    subsamplingRate=0.8,
                    seed=seed,
                ).fit(tr_f)
                return PipelineModel(stages=list(prep.stages) + [est])

            if winner_name == "Hybrid_Linear_GBT":
                model, _, _ = build_hybrid_linear_gbt(
                    prep,
                    tr_df,
                    va_df,
                    va_df,
                    best_reg_param=float(winner_params.get("regParam", 0.1)),
                    label_col=label_col,
                    seed=seed,
                )
                return model

            # WeightedEnsemble_SparkML or StackingEnsemble_SparkML
            lr_b = LinearRegression(
                featuresCol="scaled_features",
                labelCol=label_col,
                predictionCol="pred_lr",
                regParam=float(winner_params.get("ridge_regParam", 0.1)),
                elasticNetParam=0.0,
                maxIter=100,
            ).fit(tr_f)
            rf_b = RandomForestRegressor(
                featuresCol="raw_features",
                labelCol=label_col,
                predictionCol="pred_rf",
                numTrees=int(winner_params.get("rf_numTrees", 50)),
                maxDepth=int(winner_params.get("rf_maxDepth", 3)),
                minInstancesPerNode=5,
                subsamplingRate=0.8,
                seed=seed,
            ).fit(tr_f)
            gbt_b = GBTRegressor(
                featuresCol="raw_features",
                labelCol=label_col,
                predictionCol="pred_gbt",
                maxIter=int(winner_params.get("gbt_maxIter", 30)),
                maxDepth=int(winner_params.get("gbt_maxDepth", 2)),
                stepSize=float(winner_params.get("gbt_stepSize", 0.05)),
                subsamplingRate=0.8,
                seed=seed,
            ).fit(tr_f)
            base_list = [("Ridge", lr_b, "pred_lr"), ("RF", rf_b, "pred_rf"), ("GBT", gbt_b, "pred_gbt")]
            if winner_name == "StackingEnsemble_SparkML":
                model, _, _ = build_stacking_ensemble(prep, base_list, va_df, va_df, label_col=label_col)
            else:
                model, _, _ = build_weighted_ensemble(prep, base_list, va_df, va_df)
            return model
        finally:
            tr_f.unpersist()

    return _builder


def train_and_evaluate(
    featured_path: str = str(FEATURED_DATA_PATH),
    clean_path: str = str(CLEAN_DATA_PATH),
    skip_backtest: bool = False,
) -> Dict[str, Any]:
    cfg = get_model_config()
    target_cfg = cfg.get("target", {})
    split_cfg = cfg.get("split", {})
    train_cfg = cfg.get("training", {})

    label_col = target_cfg.get("label_col", "Target_Log_Return")
    horizon = int(target_cfg.get("horizon_days", 1))
    seed = int(train_cfg.get("seed", 42))
    feature_cols = get_feature_columns()

    spark = get_spark_session("NetflixStockModelTraining")
    try:
        df = load_modeling_dataset(spark, featured_path=featured_path, clean_path=clean_path, horizon=horizon)
        train_df, val_df, test_df = temporal_split(
            df,
            train_ratio=float(split_cfg.get("train_ratio", 0.70)),
            val_ratio=float(split_cfg.get("val_ratio", 0.15)),
        )

        prep_model = fit_preprocessing_pipeline(train_df, feature_cols)
        tr_feat = prep_model.transform(train_df).cache()

        results: List[Dict[str, Any]] = []
        deployable_candidates: Dict[str, Tuple[PipelineModel, Dict[str, Any], Dict[str, Any]]] = {}

        # Baseline
        results.append(evaluate_naive_baseline(test_df))

        # 1. Ridge Linear Regression
        ridge_cands = [
            (
                {"regParam": rp},
                LinearRegression(
                    featuresCol="scaled_features",
                    labelCol=label_col,
                    predictionCol="prediction",
                    regParam=float(rp),
                    elasticNetParam=0.0,
                    maxIter=100,
                ),
            )
            for rp in train_cfg.get("ridge_reg_params", [0.01, 0.05, 0.1, 0.5])
        ]
        ridge_pipe, _, ridge_params, ridge_val = _tune_estimator(
            prep_model, tr_feat, val_df, "LinearRegression_Ridge", "spark_mllib", ridge_cands
        )
        ridge_test = evaluate_spark_predictions(ridge_pipe.transform(test_df), "LinearRegression_Ridge", "spark_mllib")
        results.append(ridge_test)
        deployable_candidates["LinearRegression_Ridge"] = (ridge_pipe, ridge_params, ridge_val)

        # 2. ElasticNet Linear Regression
        en_cands = [
            (
                {"regParam": rp},
                LinearRegression(
                    featuresCol="scaled_features",
                    labelCol=label_col,
                    predictionCol="prediction",
                    regParam=float(rp),
                    elasticNetParam=0.5,
                    maxIter=100,
                ),
            )
            for rp in train_cfg.get("elasticnet_reg_params", [0.01, 0.05, 0.1])
        ]
        en_pipe, _, en_params, en_val = _tune_estimator(
            prep_model, tr_feat, val_df, "LinearRegression_ElasticNet", "spark_mllib", en_cands
        )
        en_test = evaluate_spark_predictions(en_pipe.transform(test_df), "LinearRegression_ElasticNet", "spark_mllib")
        results.append(en_test)
        deployable_candidates["LinearRegression_ElasticNet"] = (en_pipe, en_params, en_val)

        # 3. Generalized Linear Regression
        glm_pipe, _, glm_params, glm_val = _tune_estimator(
            prep_model,
            tr_feat,
            val_df,
            "GeneralizedLinearRegression",
            "spark_mllib",
            [
                (
                    {"regParam": 0.1},
                    GeneralizedLinearRegression(
                        featuresCol="scaled_features",
                        labelCol=label_col,
                        predictionCol="prediction",
                        family="gaussian",
                        link="identity",
                        regParam=0.1,
                        maxIter=50,
                    ),
                )
            ],
        )
        glm_test = evaluate_spark_predictions(
            glm_pipe.transform(test_df), "GeneralizedLinearRegression", "spark_mllib"
        )
        results.append(glm_test)
        deployable_candidates["GeneralizedLinearRegression"] = (glm_pipe, glm_params, glm_val)

        # 4. Decision Tree Regressor
        dt_cands = [
            (
                {"maxDepth": md},
                DecisionTreeRegressor(
                    featuresCol="raw_features",
                    labelCol=label_col,
                    predictionCol="prediction",
                    maxDepth=int(md),
                    minInstancesPerNode=5,
                    seed=seed,
                ),
            )
            for md in (3, 4, 5)
        ]
        dt_pipe, _, dt_params, dt_val = _tune_estimator(
            prep_model, tr_feat, val_df, "DecisionTreeRegressor", "spark_mllib", dt_cands
        )
        dt_test = evaluate_spark_predictions(dt_pipe.transform(test_df), "DecisionTreeRegressor", "spark_mllib")
        results.append(dt_test)
        deployable_candidates["DecisionTreeRegressor"] = (dt_pipe, dt_params, dt_val)

        # 5. Random Forest Regressor
        rf_cands = [
            (
                {"numTrees": nt, "maxDepth": md},
                RandomForestRegressor(
                    featuresCol="raw_features",
                    labelCol=label_col,
                    predictionCol="prediction",
                    numTrees=int(nt),
                    maxDepth=int(md),
                    minInstancesPerNode=5,
                    subsamplingRate=0.8,
                    seed=seed,
                ),
            )
            for nt in train_cfg.get("rf_num_trees", [50, 100])
            for md in train_cfg.get("rf_max_depths", [3, 5])
        ]
        rf_pipe, _, rf_params, rf_val = _tune_estimator(
            prep_model, tr_feat, val_df, "RandomForestRegressor", "spark_mllib", rf_cands
        )
        rf_test = evaluate_spark_predictions(rf_pipe.transform(test_df), "RandomForestRegressor", "spark_mllib")
        results.append(rf_test)
        deployable_candidates["RandomForestRegressor"] = (rf_pipe, rf_params, rf_val)

        # 6. Gradient-Boosted Trees Regressor
        gbt_cands = [
            (
                {"maxIter": mi, "maxDepth": md, "stepSize": ss},
                GBTRegressor(
                    featuresCol="raw_features",
                    labelCol=label_col,
                    predictionCol="prediction",
                    maxIter=int(mi),
                    maxDepth=int(md),
                    stepSize=float(ss),
                    subsamplingRate=0.8,
                    seed=seed,
                ),
            )
            for mi in train_cfg.get("gbt_max_iters", [30, 50])
            for md in train_cfg.get("gbt_max_depths", [2, 3])
            for ss in train_cfg.get("gbt_step_sizes", [0.05, 0.1])
        ]
        gbt_pipe, _, gbt_params, gbt_val = _tune_estimator(
            prep_model, tr_feat, val_df, "GBTRegressor", "spark_mllib", gbt_cands
        )
        gbt_test = evaluate_spark_predictions(gbt_pipe.transform(test_df), "GBTRegressor", "spark_mllib")
        results.append(gbt_test)
        deployable_candidates["GBTRegressor"] = (gbt_pipe, gbt_params, gbt_val)

        # 7. Factorization Machines Regressor
        try:
            fm_pipe, _, fm_params, fm_val = _tune_estimator(
                prep_model,
                tr_feat,
                val_df,
                "FMRegressor",
                "spark_mllib",
                [
                    (
                        {"factorSize": 4, "regParam": 0.05},
                        FMRegressor(
                            featuresCol="scaled_features",
                            labelCol=label_col,
                            predictionCol="prediction",
                            factorSize=4,
                            regParam=0.05,
                            stepSize=0.01,
                            maxIter=80,
                            seed=seed,
                        ),
                    )
                ],
            )
            fm_test = evaluate_spark_predictions(fm_pipe.transform(test_df), "FMRegressor", "spark_mllib")
            results.append(fm_test)
            deployable_candidates["FMRegressor"] = (fm_pipe, fm_params, fm_val)
        except Exception as exc:
            logger.warning("Skipping FMRegressor due to training error: %s", exc)

        # 8. Spark Ensemble & Hybrid Models (refit base learners with distinct predictionCols)
        lr_base = LinearRegression(
            featuresCol="scaled_features",
            labelCol=label_col,
            predictionCol="pred_lr",
            regParam=float(ridge_params.get("regParam", 0.1)),
            elasticNetParam=0.0,
            maxIter=100,
        ).fit(tr_feat)
        rf_base = RandomForestRegressor(
            featuresCol="raw_features",
            labelCol=label_col,
            predictionCol="pred_rf",
            numTrees=int(rf_params.get("numTrees", 50)),
            maxDepth=int(rf_params.get("maxDepth", 3)),
            minInstancesPerNode=5,
            subsamplingRate=0.8,
            seed=seed,
        ).fit(tr_feat)
        gbt_base = GBTRegressor(
            featuresCol="raw_features",
            labelCol=label_col,
            predictionCol="pred_gbt",
            maxIter=int(gbt_params.get("maxIter", 30)),
            maxDepth=int(gbt_params.get("maxDepth", 2)),
            stepSize=float(gbt_params.get("stepSize", 0.05)),
            subsamplingRate=0.8,
            seed=seed,
        ).fit(tr_feat)

        ensemble_base = [("Ridge", lr_base, "pred_lr"), ("RF", rf_base, "pred_rf"), ("GBT", gbt_base, "pred_gbt")]
        ensemble_shared_params = {
            "ridge_regParam": ridge_params.get("regParam", 0.1),
            "rf_numTrees": rf_params.get("numTrees", 50),
            "rf_maxDepth": rf_params.get("maxDepth", 3),
            "gbt_maxIter": gbt_params.get("maxIter", 30),
            "gbt_maxDepth": gbt_params.get("maxDepth", 2),
            "gbt_stepSize": gbt_params.get("stepSize", 0.05),
        }

        w_pipe, w_val, w_test = build_weighted_ensemble(prep_model, ensemble_base, val_df, test_df)
        results.append(w_test)
        deployable_candidates["WeightedEnsemble_SparkML"] = (w_pipe, ensemble_shared_params, w_val)

        s_pipe, s_val, s_test = build_stacking_ensemble(prep_model, ensemble_base, val_df, test_df, label_col=label_col)
        results.append(s_test)
        deployable_candidates["StackingEnsemble_SparkML"] = (s_pipe, ensemble_shared_params, s_val)

        h_pipe, h_val, h_test = build_hybrid_linear_gbt(
            prep_model,
            train_df,
            val_df,
            test_df,
            best_reg_param=float(ridge_params.get("regParam", 0.1)),
            label_col=label_col,
            seed=seed,
        )
        results.append(h_test)
        deployable_candidates["Hybrid_Linear_GBT"] = (h_pipe, ridge_params, h_val)

        # 9. Time-series (ARIMA / SARIMA / Hybrid ARIMA+GBT) & optional LSTM/GRU benchmarks
        results.extend(run_time_series_benchmarks(spark, train_df, val_df, test_df, feature_cols, seed=seed))
        results.extend(run_deep_learning_benchmarks(train_df, val_df, test_df, feature_cols, seed=seed))

        # Select best deployable Spark ML PipelineModel by test price RMSE
        deployable_results = [r for r in results if r.get("deployable_spark_pipeline")]
        best_result = min(deployable_results, key=lambda r: (r["price_rmse"], -r["directional_accuracy"]))
        winner_name = best_result["model_name"]
        winner_pipe, winner_params, winner_val = deployable_candidates[winner_name]

        BEST_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
        winner_pipe.write().overwrite().save(str(BEST_MODEL_DIR))

        comparison_df = export_comparison_results(results, MODEL_COMPARISON_CSV, MODEL_COMPARISON_JSON)
        logger.info("\nModel Comparison (Test Set):\n%s", comparison_df.to_string(index=False))

        backtest_summary: Dict[str, Any] = {}
        if not skip_backtest:
            bt_builder = _make_backtest_builder(winner_name, winner_params, feature_cols, label_col, seed)
            _, backtest_summary = run_walk_forward_backtest(
                df,
                bt_builder,
                model_name=winner_name,
                csv_path=BACKTEST_RESULTS_CSV,
                json_path=BACKTEST_SUMMARY_JSON,
            )

        metadata = {
            "ticker": TICKER,
            "best_model_name": winner_name,
            "model_type": best_result["model_type"],
            "target_col": label_col,
            "target_type": "next_day_log_return",
            "prediction_col": "prediction",
            "price_reconstruction": "Close * exp(prediction)",
            "horizon_days": horizon,
            "feature_cols": feature_cols,
            "hyperparams": winner_params,
            "validation_metrics": winner_val,
            "test_metrics": best_result,
            "backtest_summary": backtest_summary,
            "model_path": str(BEST_MODEL_DIR),
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        BEST_MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        logger.info("Saved best Spark PipelineModel (%s) to %s", winner_name, BEST_MODEL_DIR)

        tr_feat.unpersist()
        train_df.unpersist()
        val_df.unpersist()
        test_df.unpersist()
        return metadata
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Spark MLlib stock forecasting models.")
    parser.add_argument("--featured", default=str(FEATURED_DATA_PATH), help="Featured Parquet path")
    parser.add_argument("--clean", default=str(CLEAN_DATA_PATH), help="Cleaned Parquet path")
    parser.add_argument("--skip-backtest", action="store_true", help="Skip walk-forward backtest")
    args = parser.parse_args()

    train_and_evaluate(
        featured_path=args.featured,
        clean_path=args.clean,
        skip_backtest=args.skip_backtest,
    )


if __name__ == "__main__":
    main()
