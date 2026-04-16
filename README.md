# CS6502 — Fraudulent Review Detection

Large-scale fake review detection using Apache Spark and SparkML on the Amazon Electronics Reviews dataset.

Built as part of CS6502 Applied Big Data coursework.

---

## Project Overview

This project applies big data techniques to identify suspicious reviews using a combination of **textual features** (TF-IDF, Word2Vec) and **behavioural signals** (burst posting patterns, rating extremity, reviewer volume). Four classifiers are compared, with Gradient Boosted Trees achieving the best performance (AUC-ROC = 0.9914).

The pipeline is implemented entirely in Apache Spark, processing 1,676,061 reviews across a 10,055-dimensional feature space on a local multi-core machine.

---

## Results Summary

| Model | AUC-ROC | F1-Score | Accuracy | Training Time |
|---|---|---|---|---|
| Logistic Regression | 0.9478 | 0.8952 | 0.9035 | 13.9s |
| Linear SVC | 0.9442 | 0.8301 | 0.8681 | 21.7s |
| Random Forest | 0.8780 | 0.7779 | 0.8478 | 394.1s |
| **GBT (Best)** | **0.9914** | **0.9652** | **0.9645** | **3888.3s** |
| Ott et al. (2011) benchmark | — | 0.898 | 0.898 | — |
| Mukherjee et al. (2013) benchmark | — | 0.857 | 0.861 | — |

GBT Confusion Matrix (test set, N = 335,288):

| | Predicted Genuine | Predicted Suspicious |
|---|---|---|
| **Actual Genuine** | 275,969 (TN) | 8,275 (FP) |
| **Actual Suspicious** | 3,614 (FN) | 47,430 (TP) |

---

## Dataset

- **Source:** [Amazon Electronics 5-core Reviews](http://jmcauley.ucsd.edu/data/amazon/) — McAuley & Leskovec (2013)
- **Size:** 1,689,188 reviews loaded → 1,676,061 after cleaning
- **Period:** 1999–2014
- **Format:** `reviews_Electronics_5.json` (not included in repo — too large for GitHub)
- **Fraud rate:** 15.31% (threshold = 4 signals)

---

## Repository Structure

```
amazon-fraud-detection/
├── CS6502_FraudDetection_Final.ipynb   # Full pipeline — local Spark (main notebook)
├── README.md
├── README_GitHub.md
├── requirements.txt
├── .gitignore
├── Fraud detection analysis.pbix
└── visualisations/                     # Generated chart PNGs (produced after running)
    ├── rating_distribution.png
    ├── yearly_reviews.png
    ├── reviews_per_product.png
    ├── length_distribution.png
    ├── top_reviewers.png
    ├── review_length_by_rating.png
    ├── reviews_per_reviewer.png
    ├── helpfulness_distribution.png
    ├── burst_review_behaviour.png
    ├── model_comparison.png
    ├── confusion_matrix_gbt.png
    ├── roc_curves.png
    └── feature_importance.png
```

---

## Notebook Structure

The main notebook (`CS6502_FraudDetection_Final.ipynb`) is organised into 10 sections:

| Section | Content |
|---|---|
| 1 | Environment Setup — SparkSession configuration |
| 2 | Data Ingestion — JSON loading, RDD operations, caching |
| 3 | Data Cleaning — null audit, deduplication, word count filtering |
| 4 | Exploratory Data Analysis — 9 charts (see below) |
| 5 | Fraud Label Engineering — 6 signals, sensitivity analysis |
| 6 | Feature Engineering — SparkML pipeline (TF-IDF, Word2Vec, VectorAssembler) |
| 7 | Model Training — LR, Random Forest, GBT, Linear SVC |
| 8 | Evaluation — metrics, confusion matrix, ROC curves, feature importance |
| 9 | Memory Management — unpersist, caching health check |
| 10 | Hyperparameter Tuning — 2-fold cross-validation on GBT |

### EDA Charts (Section 4)

| # | Chart | Fraud Signal Connection |
|---|---|---|
| 4.1 | Rating Distribution | Informs Signal 1 (extreme rating) |
| 4.2 | Review Volume Over Time | Temporal validity of dataset |
| 4.3 | Reviews Per Product | Product-level fraud exposure |
| 4.4 | Review Length Distribution | Informs Signal 2 (short review) |
| 4.5 | Top 20 Reviewers by Volume | Informs Signal 3 (high volume) |
| 4.6 | Review Length by Star Rating | Cross-signal analysis |
| 4.7 | Reviews Per Reviewer Distribution | Reviewer activity baseline |
| 4.8 | Helpfulness Distribution | Informs Signal 6 (zero helpfulness) |
| 4.9 | Burst Review Behaviour | Informs Signal 5 (burst posting) |

### EDA Charts - Power BI version

Some charts have been created using Power BI and has been included in .pbix file.
---

## Setup

### Prerequisites

- Python 3.9+
- Java 17 (macOS: `brew install openjdk@17`)
- PySpark 3.5.1
- The dataset file `reviews_Electronics_5.json`

```bash
pip install pyspark==3.5.1 matplotlib seaborn numpy jupyter
```

### Running Locally

```bash
# Clone the repo
git clone https://github.com/Vaibhav1511/amazon-fraud-detection.git
cd amazon-fraud-detection

# Place reviews_Electronics_5.json in your home directory
# (or update the path in Cell 5 of the notebook)

# Launch Jupyter
jupyter notebook CS6502_FraudDetection_Final.ipynb
```

---

## Platform Compatibility

This notebook was developed and tested on **macOS**. A Windows-compatible configuration has also been verified. See the platform-specific setup instructions below.

### macOS (developed and tested on)

**System:** MacBook Air, Apple M-series chip, macOS, Anaconda, Python 3.13
**Java:** Java 17 via Homebrew (`brew install openjdk@17`)

Cells 1 and 2 as written in the notebook work as-is on macOS. The SparkSession is configured with:
- `JAVA_HOME` set to `/opt/homebrew/opt/openjdk@17`
- `spark.driver.memory = 6g`
- `spark.sql.shuffle.partitions = 4`
- `spark.local.dir = /tmp/spark-temp`

### Windows

**Requirements:** Python 3.9+, Java 11 or 17 (added to system PATH), Anaconda, `findspark` package

Replace Cells 1 and 2 of the notebook with the following:

**Cell 1:**
```python
!pip install findspark
import findspark
findspark.init()
import pyspark
print(pyspark.__version__)
```

**Cell 2:**
```python
import os
import sys
from pyspark.sql import SparkSession

os.makedirs("/tmp/spark-temp", exist_ok=True)

spark = SparkSession.builder \
    .appName("CS6502_FraudDetection") \
    .master("local[*]") \
    .config("spark.sql.shuffle.partitions", "4") \
    .config("spark.driver.bindAddress",  "127.0.0.1") \
    .config("spark.driver.host",         "127.0.0.1") \
    .config("spark.local.dir",           "/tmp/spark-temp") \
    .config("spark.driver.memory",       "6g") \
    .config("spark.memory.fraction",     "0.6") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print("Spark started! Version:", spark.version)
```

The key differences from the macOS setup are:
- `findspark` is required on Windows to locate the Spark installation
- The `JAVA_HOME`, `PYSPARK_PYTHON`, and `PYSPARK_DRIVER_PYTHON` environment variables do not need to be set manually if Java is correctly added to the system PATH during installation
- All other cells from Section 2 onward run identically on both platforms

### Google Colab

Google Colab was attempted but could not be used for the full pipeline — the runtime repeatedly disconnected during computationally intensive stages (GBT training, Word2Vec fitting) before execution could complete. All results in this project were produced on a local Jupyter environment.

---

## Fraud Labelling Strategy

A review is labelled suspicious (label = 1) if it triggers **4 or more** of the following signals:

| Signal | Condition | Source |
|---|---|---|
| Extreme rating | overall = 1.0 or 5.0 | Luca & Zervas (2015) |
| Short review | word_count < 20 | Mukherjee et al. (2013) |
| High volume | total_reviews > 50 | Mukherjee et al. (2013) |
| Mostly positive | avg_rating > 4.5 | Mukherjee et al. (2013) |
| Burst posting | max_reviews_per_day ≥ 3 | Mukherjee et al. (2013) |
| Zero helpfulness | helpful[1] == 0 | Luca & Zervas (2015) |

Threshold 4 was selected by sensitivity analysis — it produces a 15.31% fraud rate, closely matching the 16% real-world estimate reported by Luca & Zervas (2015).

---

## Crash Recovery

If Spark crashes mid-run, reload from the saved checkpoints:

```python
train_data = spark.read.parquet("/tmp/spark-temp/train_data_saved")
test_data  = spark.read.parquet("/tmp/spark-temp/test_data_saved")
train_data.cache()
test_data.cache()
```

---

## Key Numbers

| Fact | Value |
|---|---|
| Reviews loaded | 1,689,188 |
| After cleaning | 1,676,061 |
| Fraud rate | 15.31% |
| Feature dimensions | 10,055 |
| Training set | 1,340,773 |
| Test set | 335,288 |
| Best AUC-ROC | 0.9914 (GBT) |
| Caching speedup | 15× |
| Top fraud signal | avg_rating |

---

## References

[1] Spiegel Research Center, "How online reviews influence sales," Northwestern University, Tech. Rep., 2017.

[2] M. Ott, Y. Choi, C. Cardie, and J. T. Hancock, "Finding deceptive opinion spam by any stretch of the imagination," in *Proc. ACL*, Portland, OR, Jun. 2011, pp. 309–319.

[3] U. Refaeli and P. Hajek, "Fake review detection using deep learning," *Neural Computing and Applications*, vol. 33, no. 14, pp. 8261–8272, 2021.

[4] A. Mukherjee, V. Venkataraman, B. Liu, and N. Glance, "What Yelp fake review filter might be doing?" in *Proc. ICWSM*, Cambridge, MA, Jul. 2013, pp. 409–418.

[5] M. Luca and G. Zervas, "Fake it till you make it: Reputation, competition, and Yelp review fraud," *Management Science*, vol. 62, no. 12, pp. 3412–3427, 2015.

[6] N. Jindal and B. Liu, "Opinion spam and analysis," in *Proc. WSDM*, Stanford, CA, Feb. 2008, pp. 219–230.

[7] J. McAuley and J. Leskovec, "Hidden factors and hidden topics," in *Proc. RecSys*, Hong Kong, Oct. 2013, pp. 165–172.

[8] M. Crawford et al., "Survey of review spam detection using machine learning techniques," *Journal of Big Data*, vol. 2, no. 1, Art. no. 23, 2015.

---

*CS6502 Applied Big Data | April 2026*
