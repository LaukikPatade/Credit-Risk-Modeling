from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

@dataclass(frozen=True)
class CostMatrix:
    approve_default:float=1.0
    approve_no_default:float=-0.2
    reject_default:float=0.0
    reject_no_default:float=0.0

def expected_loss(
    y_true:np.ndarray,
    y_pred:np.ndarray,
    cost_matrix:CostMatrix,
    threshold:float,
)->float:
    """
    Calculate the expected loss for a given cost matrix.
    """
    approve=y_pred>=threshold

    default=y_true==1
    no_default=~default

    loss=0.0
    loss+= cost_matrix.approve_default*np.mean(approve&default)
    loss+= cost_matrix.approve_no_default*np.mean(approve&no_default)
    loss+= cost_matrix.reject_default*np.mean(~approve&default)
    loss+= cost_matrix.reject_no_default*np.mean(~approve&no_default)
    return loss

def find_optimal_threshold(
    y_true:np.ndarray,
    y_pred:np.ndarray,
    cost_matrix:CostMatrix,

)->Tuple[float,float]:
    """
    Find the optimal threshold for a given cost matrix.
    """
    thresholds=np.linspace(0.0,1.0,100)
    losses=[expected_loss(y_true, y_pred, cost_matrix, threshold) for threshold in thresholds]
    best_idx=np.argmin(losses)

    return thresholds[best_idx], losses[best_idx]


def summarize_policy(
    y_true:np.ndarray,
    y_pred:np.ndarray,
    cost_matrix:CostMatrix,
    threshold:float | None = None,
)->Dict[str,float]:
    """
    Summarize the policy for a given cost matrix.
    """
    if threshold is None:
        best_threshold, best_loss=find_optimal_threshold(y_true, y_pred, cost_matrix)
    else:
        best_threshold = threshold
        best_loss = expected_loss(y_true, y_pred, cost_matrix, threshold)
    return {
        "optimal_threshold":best_threshold,
        "expected_loss":best_loss,
    }


def top_k_policy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_matrix: CostMatrix,
    approve_rate: float,
) -> Dict[str, float]:
    """
    Approve the lowest-risk K% of applicants and compute expected loss.
    """
    if not 0 < approve_rate <= 1:
        raise ValueError("approve_rate must be in (0, 1].")

    cutoff = np.quantile(y_pred, approve_rate)
    approve = y_pred <= cutoff

    default = y_true == 1
    no_default = ~default

    loss = 0.0
    loss += cost_matrix.approve_default * np.mean(approve & default)
    loss += cost_matrix.approve_no_default * np.mean(approve & no_default)
    loss += cost_matrix.reject_default * np.mean(~approve & default)
    loss += cost_matrix.reject_no_default * np.mean(~approve & no_default)

    return {
        "approve_rate": approve_rate,
        "threshold": float(cutoff),
        "expected_loss": float(loss),
    }


def profit_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_matrix: CostMatrix,
    rates: List[float] | None = None,
) -> List[Dict[str, float]]:
    """
    Compute expected loss for a range of approval rates.
    """
    if rates is None:
        rates = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    results = []
    for rate in rates:
        results.append(top_k_policy(y_true, y_pred, cost_matrix, rate))
    return results
