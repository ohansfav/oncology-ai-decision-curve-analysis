# Oncology AI Decision Curve Analysis

A high-signal portfolio repository focused on **clinical utility analysis** for cancer screening models, not just raw classification performance.

## Repository Layout

```text
oncology-ai-decision-curve-analysis/
├── pipeline.py
└── README.md
```

## Project Overview

This project implements a decision-curve analysis workflow over the Breast Cancer Wisconsin dataset from scikit-learn. It trains a calibrated logistic model, evaluates discrimination and calibration quality, and estimates **net clinical benefit** across multiple decision thresholds.

In graduate-level Digital Health and Oncology AI contexts, this framing matters: clinicians do not deploy a model at one arbitrary threshold. They decide operating points based on risk tolerance, false positives, and missed cancer costs.

## Clinical Context

Screening systems are decision support tools. Their value depends on whether they improve outcomes relative to simple policies such as:

- treat all patients as high-risk
- treat no patients as high-risk

Decision-curve analysis quantifies this utility by combining true positives and false positives under a threshold-dependent penalty.

## Installation

```bash
pip install numpy pandas scikit-learn
python pipeline.py
```

## Mathematical Logic

The decision-curve net benefit at threshold probability $p_t$ is:

$$
\text{Net Benefit} = \frac{TP}{N} - \frac{FP}{N}\cdot\frac{p_t}{1-p_t}
$$

Where:

- $\frac{TP}{N}$ rewards true case detection
- $\frac{FP}{N}\cdot\frac{p_t}{1-p_t}$ penalizes false alarms based on threshold risk tolerance

Reported outputs include:

- precision and recall at baseline threshold 0.50
- ROC-AUC and PR-AUC
- Brier score for probability quality
- threshold-wise net benefit table
- best threshold by model net benefit

## Why This Stands Out

This repository demonstrates model-to-clinic thinking:

- threshold analysis instead of fixed-threshold assumptions
- explicit comparison against treat-all and treat-none policies
- calibrated probabilities for safer decision support framing
- concise, reproducible, typed implementation

For a master’s portfolio, this signals readiness for translational AI work rather than benchmark-only experimentation.
