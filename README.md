# Uncertainty-Aware Credit Risk Modeling Under Dataset Shift

This project reframes credit risk as a **decision-theoretic** problem. Instead of optimizing for AUC alone, it focuses on **expected financial loss**, calibrated probabilities, and robust decision policies under temporal shift.

## Highlights

- Decision-theoretic evaluation with expected loss and cost-sensitive thresholds
- Probability calibration (isotonic) to reduce overconfidence
- Temporal train/val/test split to simulate deployment drift
- Top-k approval policies with profit curves for operational decisioning
- Strong classical baselines (XGBoost/LightGBM) with robust preprocessing

## Project Structure

```
credit-risk-robust-ml/
├── config/
│   └── train_baseline.yaml
├── evaluation/
│   ├── calibration.py
│   └── decision_metrics.py
├── experiments/
│   └── train_baseline.py
├── src/
│   └── data/
│       ├── load_data.py
│       ├── preprocess.py
│       └── split.py
├── artifacts/               # generated outputs (ignored)
└── eda.ipynb
```

## Data

This project uses the LendingClub loan dataset. The raw CSV is **not** committed to the repo. Place it at:

```
src/data/dataset/loan.csv
```

The loader filters to final outcomes (Fully Paid / Charged Off) and creates a `default` label. Current loans are excluded.

## Setup

```bash
pip install -r requirements.txt
```

## Run Training

```bash
python -m experiments.train_baseline
```

Artifacts (model, metrics, profit curve) are saved to `artifacts/`.

## Decision Policy

We report:

- Expected loss at calibrated thresholds
- Top-k approval policies (approve lowest-risk K%)
- Profit curves to pick business-aligned operating points

## Roadmap

- MLflow experiment tracking
- FastAPI inference service
- Drift monitoring and retraining triggers
