# Lab 2: Classification Models I — Logistic Regression and KNN

## Overview

This lab introduces two fundamental supervised classification algorithms — **Logistic Regression** and **K-Nearest Neighbors (KNN)** — applied to a bank customer subscription prediction problem. The goal is to predict whether a customer will subscribe to a term deposit based on demographic and engagement data.

---

## Problem Statement

A bank runs telemarketing campaigns targeting customers for term deposit subscriptions. Using historical customer data, we train classification models to predict the likelihood of subscription — a classic **binary classification** task.

- **Target Variable:** `subscribed` — Will the customer subscribe? (`Yes` / `No`)
- **Dataset Size:** 1,000 synthetic customer records
- **Features:** 10 customer attributes

---

## Dataset

A synthetic dataset inspired by real-world bank marketing data, generated with controlled probabilistic rules.

### Features

| Feature | Description |
|---|---|
| `age` | Customer age (18–70) |
| `balance` | Account balance ($) |
| `duration` | Last contact call duration (seconds) |
| `campaign_contacts` | Number of contacts during campaign |
| `previous_contacts` | Number of contacts from previous campaign |
| `days_since_contact` | Days since last contact (−1 = never contacted) |
| `website_visits` | Monthly website visits |
| `email_open_rate` | Email engagement rate (0–1) |
| `customer_tenure` | Years as a customer |
| `num_products` | Number of bank products held |

### Subscription Probability Rules

Subscription likelihood increases for customers who:
- Had longer call durations (> 300s)
- Have a higher account balance (> $5,000)
- Visit the website frequently (> 20 visits/month)
- Have high email engagement (> 0.5 rate)
- Were previously contacted
- Have been customers for over 5 years

---

## Workflow

### Step 1 — Import Libraries
Core libraries used: `numpy`, `pandas`, `matplotlib`, `seaborn`, and `scikit-learn`.

### Step 2 — Dataset Creation
1,000 customer records generated with realistic features and a probabilistic target variable.

### Step 3–5 — Exploratory Data Analysis (EDA)
- Class distribution via bar chart and pie chart
- Feature-to-target relationship via boxplots for `duration`, `balance`, `website_visits`, and `email_open_rate`

### Step 6 — Train-Test Split
- **80% training / 20% test** stratified split to preserve class proportions

### Step 7 — Feature Scaling
`StandardScaler` applied to normalize all features (critical for KNN, which is distance-based).

---

## Models

### Logistic Regression

Logistic Regression uses the **sigmoid function** to convert a linear combination of features into a probability between 0 and 1.

```
P(y=1) = 1 / (1 + e^(-z))
```

- Decision threshold at 0.5
- Coefficients reveal feature importance and direction of influence
- Fast to train and predict; highly interpretable

**Key Steps:**
- Train with `max_iter=1000` for convergence
- Predict class labels and probabilities
- Analyze feature coefficients for interpretability

### K-Nearest Neighbors (KNN)

KNN classifies a new point by finding its **K nearest training examples** (using Euclidean distance) and taking a majority vote.

- A **lazy learner** — no model is built during training; all computation happens at prediction time
- Sensitive to feature scale (scaling is required)
- Non-linear decision boundary

**Key Steps:**
- Train baseline KNN with `K=5`
- Search for optimal K by testing `K = 1` to `K = 30`
- Retrain final model with best K

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| **Accuracy** | Overall fraction of correct predictions |
| **Precision** | Of all predicted positives, how many are truly positive |
| **Recall** | Of all actual positives, how many were correctly identified |
| **F1-Score** | Harmonic mean of precision and recall |
| **Confusion Matrix** | Breakdown of TP, TN, FP, FN |

---

## Model Comparison

| Aspect | Logistic Regression | KNN |
|---|---|---|
| Training Speed | Requires training | No training (lazy learner) |
| Prediction Speed | Very fast | Slow (calculates distances) |
| Scalability | Excellent | Poor for large datasets |
| Interpretability | High (via coefficients) | Low (black box) |
| Feature Scaling | Recommended | **Required** |
| Decision Boundary | Linear | Non-linear |
| Key Hyperparameter | Regularization (C) | K (number of neighbors) |

---

## Key Concepts Covered

- **Sigmoid Function** — converts any real number to a [0, 1] probability
- **Feature Importance** — using Logistic Regression coefficients to understand which features drive predictions
- **The Bias-Variance Tradeoff in KNN** — small K overfits (high variance), large K underfits (high bias)
- **Optimal K Selection** — plotting train vs. test accuracy curves to find the elbow/best K
- **Confusion Matrix Interpretation** — understanding TP, TN, FP, FN in business context
- **Class Imbalance Awareness** — fewer customers subscribe, which is typical in marketing datasets

---

## Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
```

Install all dependencies with:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

## How to Run

1. Clone or download the repository
2. Install the required libraries
3. Open the notebook:
   ```bash
   jupyter notebook "lab-2_Classification_models_I-_Logistic_Regression_and_KNN.ipynb"
   ```
4. Run cells sequentially from Step 1 to Step 22

---

## Learning Outcomes

By completing this lab, you will be able to:

- Understand and implement **Logistic Regression** for binary classification
- Understand and implement **K-Nearest Neighbors (KNN)** for classification
- Apply proper **train-test splitting** and **feature scaling** pipelines
- Evaluate classification models using accuracy, precision, recall, F1, and confusion matrices
- Tune the **K hyperparameter** in KNN using validation accuracy curves
- Compare model performance and understand the practical trade-offs between the two algorithms
