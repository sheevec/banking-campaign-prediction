# Bank Marketing Campaign Prediction

![R](https://img.shields.io/badge/R-4.x-276DC3) ![Python](https://img.shields.io/badge/Python-scikit--learn-3776AB) ![ML](https://img.shields.io/badge/Models-4%20Classifiers-orange) ![Dataset](https://img.shields.io/badge/Dataset-41k%20Records-green)

> **Multi-model classification benchmark** predicting whether a bank customer will subscribe to a term deposit. Compares Logistic Regression, stepwise-selected Logistic Regression, Naive Bayes and a Decision Tree, then uses an expected value framework and a gains analysis to decide **who to call and where to set the cutoff**.

---

## Overview

This project analyzes the UCI Bank Marketing dataset — direct marketing campaigns (phone calls) from a Portuguese bank — and builds a suite of supervised classification models to predict term deposit subscriptions.

Beyond standard accuracy metrics, the project applies an **expected value matrix** to evaluate each model's financial impact, weighing the cost of an unnecessary call (−$5) against the value of a conversion (+$995) and the cost of a missed one (−$995).

Call duration is excluded from every model: it is only known after a call ends, so it can't be used to decide whom to call.

---

## Dataset

- **Source:** UCI Machine Learning Repository — [Bank Marketing Dataset](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing) (Moro, Cortez & Rita, 2014)
- **File:** `bank-additional-full.csv`
- **Records:** 41,188 calls (May 2008 – Nov 2010)
- **Features:** 20 inputs (client, campaign and economic indicators); `duration` dropped
- **Target:** `y` — did the client subscribe? (yes/no → 1/0). 4,640 subscribed (11.3%).

Key features: `age`, `job`, `marital`, `education`, `contact`, `month`, `campaign`, `poutcome`, `emp.var.rate`, `cons.price.idx`, `euribor3m`, `nr.employed`

> The older `bank-full.csv` version of this dataset has 45,211 records and 16 features; this project uses the 41,188-record `bank-additional-full.csv`.

---

## What the data shows

| Finding | Value |
|---|---|
| Conversion when the previous campaign succeeded | **65.1%** (vs 8.8% for customers never contacted before) |
| Mobile vs landline conversion | **14.7%** vs 5.2% |
| May: share of calls vs conversion | **33.4%** of calls, only 6.4% converted |
| Call fatigue: 1 call vs 11+ calls in a campaign | **13.0%** vs 3.1% |
| 3-month Euribor below 1% vs above 4.5% | **45.7%** vs 4.8% |
| Highest-converting jobs | Students 31.4%, retirees 25.2% |

---

## Model results

Held-out 25% of customers (10,297, of whom 1,104 subscribed), default 0.5 cutoff:

| Model | Accuracy | Precision | Recall | AUC | Expected value |
|-------|----------|-----------|--------|-----|----------------|
| Logistic Regression (all features) | 90.1% | 60.3% | 22.0% | 0.787 | −$615,710 |
| Logistic Regression (13 stepwise-selected features) | 90.0% | 59.7% | 21.7% | 0.789 | −$621,690 |
| Naive Bayes | 84.3% | 34.9% | 53.3% | 0.770 | **+$66,145** |
| Decision Tree | 90.0% | 60.0% | 19.3% | 0.754 | −$675,320 |

Figures are from a re-run in Python (scikit-learn) that recreates the R analysis on a random 75/25 split; the original R run reported similar accuracy (~90.6% for logistic regression).

**Accuracy is misleading here.** With only 11% of customers subscribing, a model can reach 90% accuracy while missing nearly four in five subscribers.

---

## Expected value analysis

```
         Predicted NO   Predicted YES
Actual NO      $0           -$5      (cost of unnecessary call)
Actual YES   -$995         +$995     (missed vs captured conversion)
```

At the default 0.5 cutoff, every logistic and tree model has a **negative** expected value: each missed subscriber costs far more than a wasted call, and these models miss 78–81% of subscribers. Naive Bayes comes out ahead only because its recall is higher.

The fix is the cutoff, not the model. For the stepwise-selected logistic regression:

| Call everyone scoring above | Calls | Subscribers reached | Expected value |
|---|---|---|---|
| 0.50 | 402 | 240 | −$621,690 |
| 0.20 | 1,516 | 622 | +$134,830 |
| 0.10 | 2,516 | 736 | +$357,260 |
| 0.05 | 6,310 | 947 | +$759,235 |

With a $995 upside against a $5 call, the cutoff should be set by business value, not left at 0.5.

## Prioritizing the call list

When call-center capacity is limited, the model's value is in **ranking** customers:

- Calling the **top 10%** by score reaches **42.8%** of all subscribers at a **45.9%** conversion rate — **4.3×** the average.
- Calling the **top 20%** reaches **62.8%** of subscribers — **3.1×** what random calling achieves.

---

## Methodology

```
Raw Data (bank-additional-full.csv)
     │
     ▼
EDA: Missing values ("unknown"), class distribution, feature counts
     │
     ▼
Preprocessing: y → binary (1/0), drop `duration`, 75/25 train/test split
     │
     ▼
Models:
  ├── Logistic Regression (full features)
  ├── Logistic Regression (backward AIC feature selection → 13 features)
  ├── Logistic Regression (bidirectional AIC — same 13 features)
  ├── Naive Bayes
  └── Decision Tree (rpart, multiple variants)
     │
     ▼
Evaluation: confusion matrix, AUC, expected value matrix, cutoff sweep, cumulative gains
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | R (original analysis), Python (re-run and gains analysis) |
| ML Models | `caret`, `e1071`, `naivebayes`, `rpart`; scikit-learn |
| Feature Selection | `MASS` (stepAIC) |
| Visualization | `rpart.plot`, base R |
| Data | `tidyverse`, `readr`; pandas |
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
