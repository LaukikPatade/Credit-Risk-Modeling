# Baseline Models and Modeling Philosophy

This project begins with classical baseline models that are chosen deliberately for their probabilistic interpretability, calibration behavior, and robustness properties. The goal of these baselines is not to maximize predictive performance, but to establish a reliable reference point for decision quality and expected loss.

---

## 1. Why Baselines Matter

In high-stakes decision systems, strong baselines are essential for understanding:
- Whether model complexity is justified,
- How probability estimates behave under distribution shift,
- How calibration and uncertainty evolve as model capacity increases.

A poorly chosen baseline can obscure failure modes and inflate perceived gains from more complex models.

---

## 2. Logistic Regression as the Primary Baseline

Regularized logistic regression is used as the primary baseline for several reasons:

1. **Probabilistic Interpretability**  
   Logistic regression directly models the conditional probability:
   \[
   \mathbb{P}(Y = 1 \mid X = x)
   \]
   making it well-suited for decision-theoretic evaluation.

2. **Calibration Properties**  
   Under mild assumptions, logistic regression tends to produce better-calibrated probabilities than more flexible models.

3. **Stability Under Shift**  
   Simpler models are often more robust to covariate shift and less prone to exploiting spurious correlations.

---

## 3. Regularization and Bias–Variance Trade-off

To control variance and improve generalization, both L1 and L2 regularization are considered:

- **L1 regularization** encourages sparsity and feature selection.
- **L2 regularization** stabilizes coefficient estimates under correlated features.

Regularization strength is selected using a validation set that respects the temporal structure of the data.

---

## 4. Secondary Baselines

To assess the effect of model complexity, the following additional baselines are included:

- **Random Forests**: non-linear models with implicit feature interactions.
- **Gradient Boosted Trees**: strong tabular learners with higher capacity.

These models are evaluated not only on ranking performance, but on:
- Probability calibration,
- Expected financial loss,
- Sensitivity to distribution shift.

---

## 5. What Is Explicitly Avoided

To maintain clarity and theoretical grounding, the following practices are intentionally avoided at this stage:

- End-to-end neural networks without justification,
- Aggressive hyperparameter tuning aimed solely at maximizing AUC,
- Random cross-validation that violates temporal ordering.

These choices ensure that performance improvements can be meaningfully attributed to modeling decisions rather than evaluation artifacts.

---

## 6. Evaluation Protocol

All baseline models are evaluated using the metrics defined in earlier sections, including:
- Expected loss under the cost-sensitive decision rule,
- Brier score and calibration error,
- Stability of decision thresholds across regimes.

This ensures consistency between theoretical objectives and empirical evaluation.

---

## 7. Role of Baselines in the Overall System

The baseline models serve as:
- Reference points for uncertainty-aware extensions,
- Inputs to calibration and recalibration procedures,
- Benchmarks for robustness under economic regime shifts.

Subsequent modeling stages build upon these baselines rather than replacing them.
