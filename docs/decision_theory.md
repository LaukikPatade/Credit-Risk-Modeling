# Decision-Theoretic Formulation of Credit Risk

This project frames credit risk modeling as a **Bayesian decision-making problem under uncertainty**, rather than a pure prediction task. The purpose of this formulation is to explicitly connect probabilistic modeling, misclassification costs, and optimal decision policies.

---

## 1. Problem Setup

Let:

- \( X \in \mathbb{R}^d \) denote the observed borrower features.
- \( Y \in \{0,1\} \) denote the loan outcome, where:
  - \( Y = 1 \) indicates loan default,
  - \( Y = 0 \) indicates full repayment.

The learning system produces a **probabilistic estimate** of default risk:
\[
\hat{p}(x) = \mathbb{P}(Y = 1 \mid X = x)
\]

The task is to use this estimate to make a loan approval decision.

---

## 2. Action Space

The decision-maker chooses an action:
\[
A = \{\text{approve}, \text{reject}\}
\]

This decision is made *before* observing the true outcome \(Y\).

---

## 3. Loss Function and Cost Asymmetry

Credit decisions are inherently cost-sensitive. We define a loss matrix \(L(a, y)\) capturing the financial impact of each action–outcome pair.

| Action / Outcome | No Default (\(Y=0\)) | Default (\(Y=1\)) |
|------------------|---------------------|-------------------|
| Approve | \(0\) | \(C_D\) |
| Reject | \(C_R\) | \(0\) |

Where:
- \(C_D > 0\) represents the financial loss incurred when an approved loan defaults.
- \(C_R > 0\) represents the opportunity cost of rejecting a borrower who would have repaid.
- Typically, \(C_D \gg C_R\), reflecting asymmetric risk.

This loss structure explicitly encodes business priorities into the learning objective.

---

## 4. Expected Risk of Actions

Given borrower features \(x\), the expected loss associated with each action can be computed using the predicted probability \(\hat{p}(x)\).

### Approve
\[
\mathbb{E}[L \mid a=\text{approve}, x]
= \hat{p}(x) \cdot C_D
\]

### Reject
\[
\mathbb{E}[L \mid a=\text{reject}, x]
= (1 - \hat{p}(x)) \cdot C_R
\]

---

## 5. Optimal Decision Rule

The Bayes-optimal decision minimizes expected loss. A loan should be approved if:

\[
\hat{p}(x) \cdot C_D \le (1 - \hat{p}(x)) \cdot C_R
\]

Solving for \(\hat{p}(x)\), we obtain the optimal threshold:
\[
\hat{p}(x) \le \tau^\* = \frac{C_R}{C_R + C_D}
\]

This threshold depends **only on the relative costs**, not on classification accuracy or ranking metrics.

---

## 6. Implications for Model Evaluation

This formulation highlights several important implications:

- Maximizing accuracy implicitly assumes symmetric costs, which is inappropriate in credit risk.
- Metrics such as ROC AUC measure ranking quality but do not directly optimize expected loss.
- Two models with identical AUC can induce substantially different decision policies and financial outcomes.

As a result, model evaluation must be performed using **cost-aware and probabilistic metrics**, rather than accuracy alone.

---

## 7. Role of Probability Calibration

The optimal decision rule depends directly on the estimated probability \(\hat{p}(x)\). Consequently, probability calibration is not a secondary concern but a prerequisite for optimal decision-making.

Miscalibrated models may systematically overestimate or underestimate risk, leading to:
- Excessive rejections of creditworthy borrowers, or
- Overconfident approvals that amplify financial loss.

This motivates the use of proper scoring rules and post-hoc calibration techniques in subsequent stages of the project.

---

## 8. Decision-Making Under Uncertainty

In practice, the estimated probability \(\hat{p}(x)\) itself is uncertain, particularly when the data distribution shifts over time. Ignoring this uncertainty can lead to brittle decision policies.

Later sections extend this framework to incorporate **predictive uncertainty**, enabling the system to abstain from decisions or defer them when confidence is insufficient.

---

## 9. Summary

By explicitly formulating credit risk modeling as a Bayesian decision problem, this project establishes a principled foundation for:
- Cost-sensitive learning,
- Probability calibration,
- Robust evaluation under dataset shift,
- Uncertainty-aware decision-making.

All subsequent modeling and system design choices are grounded in this framework.