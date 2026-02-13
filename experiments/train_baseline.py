from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Dict, Tuple

import json
import os
from pathlib import Path

import joblib
import numpy as np
import yaml
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data.load_data import load_raw_data
from src.data.preprocess import preprocess_dataframe
from src.data.split import TimeSplitConfig, time_based_split

from evaluation.calibration import CalibrationConfig, calibrate_model, calibration_metrics
from evaluation.decision_metrics import CostMatrix, expected_loss, profit_curve, summarize_policy, top_k_policy

@dataclass(frozen=True)
class TrainConfig:
    data_path: str="src/data/dataset/loan.csv"
    train_frac: float=0.7
    val_frac:float=0.15
    test_frac:float=0.15
    random_state:int=42
    artifacts_dir: str = "artifacts/baseline_logreg"
    config_path: str = "config/train_baseline.yaml"


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    model_type: str,
    model_params: dict,
) -> Pipeline:
    """
    Build a pipeline for the model.
    """
    if model_type == "logreg":
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_cols),
                ("cat", categorical_transformer, categorical_cols),
            ],
            remainder="drop",
        )
        model = LogisticRegression(
            max_iter=model_params["max_iter"],
            class_weight="balanced",
            n_jobs=None,
        )
    elif model_type == "hgb":
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ])
        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ])
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_cols),
                ("cat", categorical_transformer, categorical_cols),
            ],
            remainder="drop",
        )
        model = HistGradientBoostingClassifier(
            max_depth=model_params["max_depth"],
            max_iter=model_params["max_iter"],
            learning_rate=model_params["learning_rate"],
            l2_regularization=model_params["l2_regularization"],
        )
    elif model_type == "xgb":
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ])
        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ])
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_cols),
                ("cat", categorical_transformer, categorical_cols),
            ],
            remainder="drop",
        )
        model = XGBClassifier(
            n_estimators=model_params["max_iter"],
            max_depth=model_params["max_depth"],
            learning_rate=model_params["learning_rate"],
            subsample=model_params["subsample"],
            colsample_bytree=model_params["colsample_bytree"],
            eval_metric="logloss",
            n_jobs=-1,
            tree_method="hist",
        )
    elif model_type == "lgbm":
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ])
        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ])
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_cols),
                ("cat", categorical_transformer, categorical_cols),
            ],
            remainder="drop",
        )
        model = LGBMClassifier(
            n_estimators=model_params["max_iter"],
            max_depth=model_params["max_depth"],
            learning_rate=model_params["learning_rate"],
            subsample=model_params["subsample"],
            colsample_bytree=model_params["colsample_bytree"],
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])



def evaluate(y_true:np.ndarray, y_pred:np.ndarray) -> Dict[str,float]:
    """
    Evaluate the model.
    """
    return {
        "brier_score":brier_score_loss(y_true, y_pred),
        "log_loss":log_loss(y_true, y_pred),
        "roc_auc":roc_auc_score(y_true, y_pred)
    }

def save_artifacts(
    pipeline: Pipeline,
    metrics: Dict[str, Dict[str, float]],
    config: TrainConfig,
) -> None:
    out_dir = Path(config.artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, out_dir / "model.joblib")

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

def main(config:TrainConfig) -> None:
    """
    Mian function to train the model.
    """

    cfg = load_config(config.config_path)
    config = replace(
        config,
        data_path=cfg["data"]["path"],
        train_frac=cfg["split"]["train_frac"],
        val_frac=cfg["split"]["val_frac"],
        test_frac=cfg["split"]["test_frac"],
        artifacts_dir=cfg["artifacts"]["dir"],
    )

    if not os.path.exists(config.data_path):
        raise FileNotFoundError(f"The file {config.data_path} does not exist.")

    df=load_raw_data(config.data_path)
    split_config=TimeSplitConfig(
        train_frac=config.train_frac,
        val_frac=config.val_frac,
        test_frac=config.test_frac,
        date_column=cfg["data"]["date_col"],
    )
    train_df, val_df, test_df=time_based_split(df, split_config)
    X_train, y_train, numeric_cols, categorical_cols=preprocess_dataframe(train_df)
    X_val, y_val, _, _=preprocess_dataframe(val_df)
    X_test, y_test, _, _=preprocess_dataframe(test_df)
    model_type = cfg["model"]["type"]
    model_params = {
        "max_iter": cfg["model"]["max_iter"],
        "learning_rate": cfg["model"].get("learning_rate", 0.1),
        "max_depth": cfg["model"].get("max_depth", 6),
        "l2_regularization": cfg["model"].get("l2_regularization", 0.0),
        "subsample": cfg["model"].get("subsample", 1.0),
        "colsample_bytree": cfg["model"].get("colsample_bytree", 1.0),
    }
    pipeline = build_pipeline(
        numeric_cols,
        categorical_cols,
        model_type=model_type,
        model_params=model_params,
    )
    pipeline.fit(X_train, y_train)

    val_pred=pipeline.predict_proba(X_val)[:,1]
    test_pred=pipeline.predict_proba(X_test)[:,1]
    val_metrics=evaluate(y_val, val_pred)
    test_metrics=evaluate(y_test, test_pred)
    metrics={
        "validation":val_metrics,
        "test":test_metrics
    }
    print(f"Validation metrics: {val_metrics}")
    print(f"Test metrics: {test_metrics}")

    save_artifacts(pipeline, metrics, config)

    costs = CostMatrix(
        approve_default=cfg["decision"]["approve_default"],
        approve_no_default=cfg["decision"]["approve_nodefault"],
        reject_default=cfg["decision"]["reject_default"],
        reject_no_default=cfg["decision"]["reject_nodefault"],
    )

    policy_val_raw = summarize_policy(y_val.values, val_pred, costs)
    policy_test_raw = summarize_policy(y_test.values, test_pred, costs)

    

    # Calibrate on validation set
    cal_config = CalibrationConfig(
        method=cfg["calibration"]["method"],
        cv=cfg["calibration"]["cv"],
    )
    calibrated = calibrate_model(pipeline, X_val, y_val, cal_config)

    # Compare Brier before/after on validation
    val_cal_proba = calibrated.predict_proba(X_val)[:, 1]
    print("Val Brier (raw):", calibration_metrics(y_val.values, val_pred))
    print("Val Brier (cal):", calibration_metrics(y_val.values, val_cal_proba))

    # Use calibrated model on test
    test_cal_proba = calibrated.predict_proba(X_test)[:, 1]
    print("Test Brier (cal):", calibration_metrics(y_test.values, test_cal_proba))
    print("Test Brier (raw):", calibration_metrics(y_test.values, test_pred))

    # Diagnostic: Check probability distribution
    print("\n=== Probability Diagnostics ===")
    print(f"Val proba range: [{val_pred.min():.3f}, {val_pred.max():.3f}]")
    print(f"Val proba mean: {val_pred.mean():.3f}")
    print(f"Val proba median: {np.median(val_pred):.3f}")
    print(f"Val default rate: {y_val.mean():.3f}")

    # Check a few threshold options manually (use calibrated probabilities)
    test_thresholds = [0.0, 0.1, 0.2, 0.3, 0.5]
    print("\n=== Expected Loss at Different Thresholds (calibrated) ===")
    for t in test_thresholds:
        loss = expected_loss(y_val.values, val_cal_proba, costs, t)
        approve_rate = (val_cal_proba >= t).mean()
        print(f"Threshold {t:.1f}: Loss={loss:.4f}, Approve Rate={approve_rate:.2%}")

    # Cost sweep to see how thresholds move with default cost
    print("\n=== Cost Sweep (approve_default) ===")
    for default_cost in [1.0, 1.5, 2.0, 3.0]:
        test_costs = CostMatrix(
            approve_default=default_cost,
            approve_no_default=cfg["decision"]["approve_nodefault"],
            reject_default=cfg["decision"]["reject_default"],
            reject_no_default=cfg["decision"]["reject_nodefault"],
        )
        policy = summarize_policy(y_val.values, val_cal_proba, test_costs)
        print(f"default_cost={default_cost}: {policy}")

    # decision-theoretic comparison: raw vs calibrated
    
    policy_val_cal = summarize_policy(y_val.values, val_cal_proba, costs)
    policy_test_cal = summarize_policy(y_test.values, test_cal_proba, costs)

    manual_threshold = cfg["decision"]["threshold"]
    if manual_threshold is not None:
        manual_loss = expected_loss(y_test.values, test_cal_proba, costs, manual_threshold)
        print("Manual threshold:", manual_threshold, "Expected loss:", manual_loss)

    print("Policy val (raw):", policy_val_raw)
    print("Policy val (cal):", policy_val_cal)
    print("Policy test (raw):", policy_test_raw)
    print("Policy test (cal):", policy_test_cal)

    # Top-k approval policy and profit curve (calibrated probabilities)
    print("\n=== Top-K Approval Policy (calibrated) ===")
    curve_val = profit_curve(y_val.values, val_cal_proba, costs)
    best_val = min(curve_val, key=lambda x: x["expected_loss"])
    print("Best val policy:", best_val)
    for row in curve_val:
        print(row)

    curve_test = profit_curve(y_test.values, test_cal_proba, costs)
    best_test = min(curve_test, key=lambda x: x["expected_loss"])
    print("Best test policy:", best_test)

    # Save profit curve
    out_dir = Path(config.artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_path = out_dir / "profit_curve.csv"
    with open(curve_path, "w") as f:
        f.write("approve_rate,threshold,expected_loss,split\n")
        for row in curve_val:
            f.write(f"{row['approve_rate']},{row['threshold']},{row['expected_loss']},val\n")
        for row in curve_test:
            f.write(f"{row['approve_rate']},{row['threshold']},{row['expected_loss']},test\n")

    plt.figure(figsize=(8, 5))
    plt.plot(
        [r["approve_rate"] for r in curve_val],
        [r["expected_loss"] for r in curve_val],
        marker="o",
        label="Validation",
    )
    plt.plot(
        [r["approve_rate"] for r in curve_test],
        [r["expected_loss"] for r in curve_test],
        marker="o",
        label="Test",
    )
    plt.xlabel("Approval Rate (Top-K)")
    plt.ylabel("Expected Loss")
    plt.title("Profit Curve (Lower is Better)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "profit_curve.png", dpi=150)
    plt.close()

    return val_metrics, test_metrics, pipeline


if __name__ == "__main__":
    config=TrainConfig()
    main(config)
    print("Training complete.")