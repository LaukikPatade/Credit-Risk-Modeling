# Problem Formulation

## 1. Background and Motivation

Credit risk modeling is fundamentally a decision-making problem under uncertainty. Financial institutions must decide whether to approve or reject loan applications while balancing asymmetric costs: approving a loan that defaults results in significant financial loss, whereas rejecting a creditworthy borrower incurs opportunity cost.

Despite this, many machine learning approaches to credit risk focus primarily on predictive accuracy or ranking metrics such as AUC. While useful for model comparison, these metrics do not directly reflect the real-world objective of minimizing financial loss, nor do they account for uncertainty, calibration, or robustness under changing economic conditions.

This project reframes credit risk modeling as a **decision-theoretic problem**, emphasizing probabilistic predictions, uncertainty estimation, and robustness to distribution shift.

---

## 2. Decision-Theoretic View of Credit Risk

We consider the loan approval process as a sequential decision problem:

- **Actions**:  
  \( a \in \{\text{approve}, \text{reject}\} \)

- **Outcomes**:  
  \( y \in \{\text{default}, \text{no default}\} \)

The cost associated with each action–outcome pair is asymmetric. In particular, approving a loan that later defaults incurs a significantly higher cost than rejecting a loan that would have been fully repaid.

The goal of the system is therefore not to maximize classification accuracy, but to **minimize expected financial loss**, conditioned on the available information about the borrower.

---

## 3. Machine Learning Objective

Given borrower features \( x \), the model estimates a probability of default \( p(y = 1 \mid x) \). This probability is used to make a decision that minimizes expected loss.

Formally, the objective of the system is:

> To learn a calibrated probabilistic model whose predictions enable loss-optimal decisions under uncertainty and distribution shift.

This formulation explicitly separates **probability estimation** from **decision-making**, allowing thresholds and policies to be adapted as costs or economic conditions change.

---

## 4. Data Assumptions and Non-IID Nature

Real-world credit data violates the i.i.d. assumption commonly made in supervised learning:

- **Temporal dependence**: borrower behavior and default rates vary across time.
- **Economic regime shifts**: macroeconomic events (e.g., financial crises, interest rate changes) alter the relationship between features and default risk.
- **Label noise**: loan outcomes may be influenced by unobserved interventions or reporting inconsistencies.
- **Proxy variables**: certain features may correlate with default without being causally related.

As a result, models trained under historical conditions may degrade silently when deployed in new regimes.

---

## 5. Failure Modes of Naïve Models

This project explicitly studies and mitigates several common failure modes in deployed credit risk systems:

- Overconfident predictions under distribution shift
- Poor probability calibration despite high ranking performance
- Reliance on unstable or proxy features
- Performance degradation that is not captured by standard offline metrics

Understanding and addressing these failure modes is critical for building reliable ML systems in high-stakes domains.

---

## 6. Project Goals

The goals of this project are to:

1. Build calibrated probabilistic models for credit default prediction.
2. Formulate loan approval as a cost-sensitive decision problem.
3. Quantify predictive uncertainty and use it to control risk.
4. Evaluate model robustness under economic regime shifts.
5. Deploy and monitor the model as a production-grade ML system.

