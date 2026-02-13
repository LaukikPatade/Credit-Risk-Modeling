# Probability Calibration and Evaluation

In a decision-theoretic setting, the quality of a model is determined not only by its ability to rank instances, but by the accuracy of its predicted probabilities. Since optimal decisions depend directly on estimated default probabilities, probability calibration is a first-class concern.

---

## 1. Predictive Performance vs Decision Quality

Many commonly used metrics in credit risk modeling, such as accuracy or ROC AUC, focus on ranking performance. While useful, these metrics do not evaluate whether predicted probabilities correspond to true empirical frequencies.

In cost-sensitive decision problems, a model with strong ranking performance but poor calibration can induce systematically suboptimal decisions, even when its AUC is high.

---

## 2. Proper Scoring Rules

To evaluate probabilistic predictions, this project adopts **proper scoring rules**, which are minimized when predicted probabilities match the true data-generating distribution.

### 2.1 Logarithmic Loss

The negative log-likelihood evaluates the sharpness of probabilistic predictions but can be sensitive to extreme miscalibration.

### 2.2 Brier Score

The Brier score is defined as:
\[
\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2
\]

It provides a decomposable measure of calibration and refinement, making it well-suited for risk modeling.

---

## 3. Calibration Diagnostics

To assess calibration quality, the following diagnostics are used:

- **Reliability diagrams**: visualize predicted probability vs empirical frequency.
- **Expected Calibration Error (ECE)**: quantifies average deviation from perfect calibration.
- **Calibration curves under shift**: compare calibration before and after regime changes.

These diagnostics reveal failure modes that ranking metrics cannot capture.

---

## 4. Calibration Under Distribution Shift

A key challenge in deployed credit risk systems is **calibration collapse under dataset shift**. Even models that are well-calibrated on training data may become miscalibrated when economic conditions change.

This project explicitly evaluates calibration under:
- Temporal shifts (pre- vs post-crisis)
- Interest rate regime changes
- Income distribution shifts

This analysis motivates the use of recalibration and uncertainty-aware decision policies.

---

## 5. Calibration Methods

The following calibration strategies are explored:

- **Platt scaling**: parametric recalibration using logistic regression.
- **Isotonic regression**: non-parametric calibration for flexible correction.
- **Model-intrinsic calibration**: comparison across different model classes.

Calibration is always performed using held-out validation data to avoid leakage.

---

## 6. Calibration and Expected Loss

Because the optimal decision threshold depends directly on predicted probabilities, miscalibration leads to systematic deviations from loss-optimal behavior.

This project evaluates:
- Expected loss before and after calibration
- Sensitivity of decisions to calibration error
- Trade-offs between calibration and model complexity

This ties probabilistic evaluation directly back to the decision-theoretic objective.

---

## 7. Summary

Probability calibration is not an auxiliary modeling step, but a prerequisite for optimal decision-making in cost-sensitive settings. By evaluating and correcting calibration explicitly, this project ensures that predictive models support robust, loss-minimizing decisions under uncertainty and dataset shift.
C