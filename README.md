# Bank Marketing Campaign Prediction

![R](https://img.shields.io/badge/R-4.x-276DC3) ![ML](https://img.shields.io/badge/Models-5%20Classifiers-orange) ![Dataset](https://img.shields.io/badge/Dataset-45k%20Records-green)

> **Multi-model classification benchmark** predicting whether a bank customer will subscribe to a term deposit. Compares Logistic Regression, Naive Bayes, Decision Tree, and feature-selected variants using an expected value framework to identify the most business-valuable model.

---

## Overview

This project analyzes the UCI Bank Marketing dataset — direct marketing campaigns (phone calls) from a Portuguese bank — and builds a suite of supervised classification models to predict term deposit subscriptions.

Beyond standard accuracy metrics, the project applies an **expected value matrix** to evaluate each model's real-world financial impact, weighing the cost of false positives (unnecessary calls: -$5) against the value of true positives (successful conversion: +$995).

---

## Dataset

- **Source:** UCI Machine Learning Repository — [Bank Marketing Dataset](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing)
- **Records:** 45,211 customer records
- **Features:** 20 (demographic, campaign, economic indicators)
- **Target:** `y` — did the client subscribe? (yes/no → 1/0)

Key features: `age`, `job`, `marital`, `education`, `contact`, `month`, `campaign`, `poutcome`, `emp.var.rate`, `cons.price.idx`, `nr.employed`

---

## Models Compared

| Model | Accuracy | Notes |
|-------|----------|-------|
| Logistic Regression (full) | ~90.6% | Baseline |
| Logistic Regression (backward AIC) | ~90.6% | 13 features selected |
| Logistic Regression (both-direction AIC) | ~90.6% | Same as backward |
| Naive Bayes | ~86.1% | Lower precision |
| Decision Tree (full) | ~90.2% | Interpretable |
| Decision Tree (economic vars removed) | ~88.9% | Demographic-only |

---

## Expected Value Analysis

Applied a value matrix to translate confusion matrix results into dollar impact:

```
         Predicted NO   Predicted YES
Actual NO      $0           -$5      (cost of unnecessary call)
Actual YES   -$995         +$995     (missed vs captured conversion)
```

The Logistic Regression (backward-selected) yielded the highest expected value, balancing precision on positive predictions against conversion revenue.

---

## Methodology

```
Raw Data (bank-additional-full.csv)
     │
     ▼
EDA: Missing values ("unknown"), class distribution, feature counts
     │
     ▼
Preprocessing: y → binary (1/0), 75/25 train/test split (seed=007)
     │
     ▼
Models:
  ├── Logistic Regression (full features)
  ├── Logistic Regression (backward AIC feature selection)
  ├── Logistic Regression (bidirectional AIC)
  ├── Naive Bayes
  └── Decision Tree (rpart, multiple variants)
     │
     ▼
Evaluation: confusionMatrix(), Expected Value Matrix
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | R |
| ML Models | `caret`, `e1071`, `naivebayes`, `rpart` |
| Feature Selection | `MASS` (stepAIC) |
| Visualization | `rpart.plot`, base R |
| Data | `tidyverse`, `readr` |
| Report | RMarkdown → Word |

---

## Project Structure

```
banking-campaign-prediction/
├── src/
│   └── banking_campaign_models.Rmd    # Full analysis: EDA → models → evaluation
└── README.md
```

---

## Setup

```r
install.packages(c("tidyverse", "caret", "e1071", "naivebayes",
                   "MASS", "rpart", "rpart.plot"))

# Download dataset
# https://archive.ics.uci.edu/ml/datasets/Bank+Marketing
# Place bank-additional-full.csv in your working directory

# Update file path in banking_campaign_models.Rmd, then:
rmarkdown::render("src/banking_campaign_models.Rmd")
```

---

## Academic Context

Final project for **ALY6020: Predictive Analytics** at Northeastern University (March 2020). The expected value framework was a course requirement to move beyond accuracy and assess real business impact of model choices.
