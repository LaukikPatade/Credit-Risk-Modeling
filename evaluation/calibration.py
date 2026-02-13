from  __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline

@dataclass(frozen=True)
class CalibrationConfig:
    method:str="isotonic"
    cv:int=5

def calibrate_model(
    pipeline:Pipeline,
    X_val,
    y_val,
    config:CalibrationConfig|None=None,
):
    if config is None:
        config=CalibrationConfig()
    calibrated=CalibratedClassifierCV(
        pipeline, 
        method=config.method, 
        cv=config.cv
        )

    calibrated.fit(X_val, y_val)
    return calibrated

def calibration_metrics(
    y_true:np.ndarray,
    y_pred:np.ndarray
):
    return {
        "brier_score":brier_score_loss(y_true, y_pred),
    }
