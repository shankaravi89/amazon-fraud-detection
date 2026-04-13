# 🕵️ CS6502 — Fraudulent Review Detection
### Large-Scale Fake Review Detection using Apache Spark + SparkML

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![PySpark](https://img.shields.io/badge/PySpark-3.5.1-orange?logo=apache-spark)](https://spark.apache.org/)
[![Java](https://img.shields.io/badge/Java-17%20%7C%2011-red?logo=openjdk)](https://openjdk.org/)
[![Platform](https://img.shields.io/badge/Platform-Jupyter%20%7C%20Colab-lightgrey?logo=jupyter)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-Academic-green)](./LICENSE)

---

## 📋 Overview

A complete machine learning pipeline for detecting fraudulent product reviews in the **Amazon Electronics Reviews dataset** (1.69M reviews). The system combines NLP feature extraction (TF-IDF, Word2Vec) with reviewer behavioural signals in a distributed Apache Spark environment, achieving **AUC-ROC of 0.9920** using Gradient Boosted Trees — surpassing published benchmarks from Cornell, Yelp, and Microsoft Research studies.

**Key challenge:** No ground-truth labels exist. A six-signal heuristic labelling strategy grounded in five peer-reviewed papers was designed to construct proxy fraud labels, producing a 15.31% suspicious review rate consistent with real-world estimates.

---

## 🏆 Results

| Model | AUC-ROC | F1-Score | Accuracy | Training Time |
|-------|---------|----------|----------|---------------|
| Logistic Regression | 0.9475 | 0.8941 | 0.9025 | 22.8s |
| Linear SVC | 0.9441 | 0.8306 | 0.8679 | 20.2s |
| Random Forest | 0.9126 | 0.7769 | 0.8471 | 312.9s |
| **GBT (Best)** | **0.9920** | **0.9679** | **0.9673** | 2971.9s |
| Ott et al. (2011) benchmark | — | 0.898 | 0.898 | — |
| Mukherjee et al. (2013) benchmark | — | 0.857 | 0.861 | — |

---

## 📁 Project Structure

```
CS6502_FraudDetection/
│
├── 📓 CS6502_FraudDetection_Final.ipynb     # Local Jupyter notebook
├── 📓 CS6502_FraudDetection_Colab.ipynb     # Google Colab version
├── 📄 README.md                              # This file
│
├── 📊 outputs/                               # Generated visualisations
│   ├── rating_distribution.png
│   ├── yearly_trend.png
│   ├── length_distribution.png
│   ├── top_reviewers.png
│   ├── model_comparison.png
│   ├── confusion_matrix_gradient_boosted_trees.png
│   ├── roc_curves.png
│   └── feature_importance.png
│
└── 📦 checkpoints/                           # Auto-created at runtime
    ├── cleaned_data/
    ├── labelled_data/
    ├── train_data_saved/
    ├── test_data_saved/
    └── model_gbt/
```

---

## ⚡ Quick Start

### Local (Jupyter Notebook)

**1. Clone the repository**
```bash
git clone https://github.com/username/CS6502_FraudDetection.git
cd CS6502_FraudDetection
```

**2. Install Java 17 (macOS)**
```bash
brew install openjdk@17
echo 'export JAVA_HOME=/opt/homebrew/opt/openjdk@17' >> ~/.zshrc
source ~/.zshrc
java -version  # verify: openjdk 17.x.x
```

**3. Install Python dependencies**
```bash
pip install pyspark==3.5.1 pandas matplotlib seaborn numpy scikit-learn
```

**4. Download the dataset**

Download `reviews_Electronics_5.json` from the [Amazon Review Dataset](https://jmcauley.ucsd.edu/data/amazon/) and move to home directory:
```bash
mv ~/Downloads/reviews_Electronics_5.json ~/reviews_Electronics_5.json
```

**5. Launch Jupyter and run**
```bash
jupyter notebook
```
Open `CS6502_FraudDetection_Final.ipynb` and run cells top to bottom.

---

### Google Colab

**1.** Upload `CS6502_FraudDetection_Colab.ipynb` to [Google Colab](https://colab.research.google.com)

**2.** Change runtime: `Runtime → Change runtime type → T4 GPU`

**3.** Upload dataset to Google Drive at `My Drive/reviews_Electronics_5.json`

**4.** Run **Cell 1** (environment setup — installs Java 11 + PySpark) and proceed top to bottom

> ⚠️ Cell 1 must run every session — Colab resets on disconnect

---

## 🏗️ Pipeline Architecture

```
Raw JSON (1.69M reviews)
         │
         ▼
┌─────────────────────┐
│  1. Data Ingestion  │  spark.read.json() + RDD operations + caching
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  2. Data Cleaning   │  Null filling + length filtering + date extraction
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  3. EDA             │  SparkSQL queries + 4 visualisations
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  4. Fraud Labelling │  6-signal heuristic scoring (threshold = 4)
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  5. Feature Eng.    │  TF-IDF (10K) + Word2Vec (50) + Behavioural (5)
└─────────┬───────────┘      = 10,055 dimensions per review
          │
          ▼
┌─────────────────────┐
│  6. Model Training  │  LR + SVC + Random Forest + GBT
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  7. Evaluation      │  AUC-ROC + F1 + Confusion Matrix + ROC curves
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  8. Hyperparameter  │  CrossValidator + ParamGridBuilder
│     Tuning          │
└─────────────────────┘
```

---

## 🔬 Fraud Labelling Strategy

Because no ground-truth labels exist, fraud labels are constructed from six behavioural signals validated in peer-reviewed literature. A review scoring ≥ 4 signals is labelled suspicious.

| # | Signal | Threshold | Source |
|---|--------|-----------|--------|
| 1 | Extreme rating | overall = 1.0 or 5.0 | Luca & Zervas (2015) |
| 2 | Short review | word_count < 20 | Mukherjee et al. (2013) |
| 3 | High volume reviewer | total_reviews > 50 | Mukherjee et al. (2013) |
| 4 | Mostly positive reviewer | avg_rating > 4.5 | Mukherjee et al. (2013) |
| 5 | Burst posting | max_reviews_per_day ≥ 3 | Mukherjee et al. (2013) |
| 6 | Zero helpfulness votes | helpful[1] == 0 | Luca & Zervas (2015) |

**Threshold selection:** Sensitivity analysis across thresholds 2–5 showed threshold 4 produces a 15.31% suspicious rate, matching the 16% real-world estimate from Luca & Zervas (2015).

---

## 🧠 Feature Engineering

```python
Pipeline stages:
  Tokenizer          →  "I love this battery" → ["i", "love", "this", "battery"]
  StopWordsRemover   →  ["i", "love", "this", "battery"] → ["love", "battery"]
  HashingTF          →  tokens → SparseVector(10000)
  IDF                →  raw TF → weighted TF-IDF
  Word2Vec           →  tokens → DenseVector(50)
  VectorAssembler    →  TF-IDF + Word2Vec + 5 behavioural → DenseVector(10055)
```

**Final feature vector:** 10,055 dimensions per review (sparse — avg 71 non-zero)

---

## ⚙️ Configuration

### SparkSession (Local)

```python
spark = SparkSession.builder \
    .appName("CS6502_FraudDetection") \
    .master("local[*]") \
    .config("spark.sql.shuffle.partitions", "4") \
    .config("spark.driver.memory",          "6g") \
    .config("spark.memory.fraction",        "0.8") \
    .config("spark.local.dir",              "/tmp/spark-temp") \
    .getOrCreate()
```

### SparkSession (Colab)

```python
spark = SparkSession.builder \
    .master("local[*]") \
    .config("spark.driver.host",        "127.0.0.1") \
    .config("spark.driver.bindAddress", "127.0.0.1") \
    .config("spark.driver.memory",      "6g") \
    .config("spark.jars",               all_spark_jars) \
    .getOrCreate()
```

---

## 💡 Big Data Concepts Demonstrated

| Concept | Implementation | Impact |
|---------|---------------|--------|
| **Parallelisation** | `local[*]` — all CPU cores, 12 partitions | Parallel processing of 1.67M reviews |
| **Lazy Evaluation** | Transformations build DAG; actions trigger execution | Optimised query planning |
| **Caching** | `df.cache()` after cleaning and labelling | **15× speedup** (30s → 2s) |
| **Memory Management** | `df.unpersist()` after each major stage | Prevents OutOfMemoryError |
| **Partition Tuning** | `shuffle.partitions=4` matched to cores | Reduces shuffle overhead |
| **RDD Operations** | `.map()` for parallel word counting | Demonstrates low-level API |
| **SparkSQL** | `createOrReplaceTempView()` + `spark.sql()` | SQL interface for EDA |
| **Checkpointing** | Parquet saves at each pipeline stage | Crash recovery without reprocessing |

---

## 🛠️ Crash Recovery

If Spark crashes mid-session (common during GBT training), recover using checkpoints:

```python
# After restarting kernel and recreating SparkSession:
train_data = spark.read.parquet("/tmp/spark-temp/train_data_saved")
test_data  = spark.read.parquet("/tmp/spark-temp/test_data_saved")
train_data.cache()
test_data.cache()
# Skip directly to model training cells
```

---

## 🔧 Troubleshooting

<details>
<summary><b>Java not found / Unable to locate Java Runtime</b></summary>

Jupyter started before Java was added to PATH. The SparkSession cell sets `JAVA_HOME` explicitly:
```python
os.environ["JAVA_HOME"] = "/opt/homebrew/opt/openjdk@17"  # macOS
```
Ensure this line is present and Java 17 is installed via `brew install openjdk@17`.
</details>

<details>
<summary><b>Operation not permitted (macOS)</b></summary>

macOS blocks Java processes from accessing the Downloads folder. Move the dataset:
```bash
mv ~/Downloads/reviews_Electronics_5.json ~/reviews_Electronics_5.json
```
</details>

<details>
<summary><b>No space left on device</b></summary>

Spark shuffle files fill the disk. Clear temp files and ensure 5+ GB free:
```bash
rm -rf /private/var/folders/*/T/blockmgr-*
```
Then add to SparkSession: `.config("spark.local.dir", "/tmp/spark-temp")`
</details>

<details>
<summary><b>OutOfMemoryError: Java heap space</b></summary>

Increase driver memory in SparkSession:
```python
.config("spark.driver.memory", "6g")
.config("spark.memory.fraction", "0.8")
```
For cross-validation, reduce sample size and use `parallelism=1`.
</details>

<details>
<summary><b>ConnectionRefusedError (Spark JVM crashed)</b></summary>

The JVM has stopped. This always follows an OutOfMemoryError.
1. Kernel → Restart Kernel
2. Re-run SparkSession cell
3. Load from checkpoint (see Crash Recovery above)
</details>

<details>
<summary><b>Word2Vec takes too long / Colab disconnects</b></summary>

Reduce vector size or remove Word2Vec entirely:
```python
word2vec = Word2Vec(..., vectorSize=25)  # reduced from 50
```
TF-IDF alone achieves competitive performance. Update VectorAssembler to exclude `word2vec_features`.
</details>

---

## 📦 Requirements

### System
| Requirement | Local (macOS) | Google Colab |
|-------------|--------------|--------------|
| Java | 17 (Homebrew) | 11 (auto-installed) |
| RAM | 8 GB minimum | ~15 GB (T4 GPU runtime) |
| Disk | 10 GB free | N/A (cloud) |

### Python Packages
```
pyspark==3.5.1
pandas>=1.5.0
matplotlib>=3.6.0
seaborn>=0.12.0
numpy>=1.23.0
scikit-learn>=1.1.0
```

Install all:
```bash
pip install pyspark==3.5.1 pandas matplotlib seaborn numpy scikit-learn
```

---

## 📊 Dataset

**Amazon Electronics Reviews (5-core)**
- **Source:** [UCSD Amazon Review Dataset](https://jmcauley.ucsd.edu/data/amazon/)
- **Size:** ~1.5 GB (JSON)
- **Records:** 1,689,188 reviews
- **Period:** 1999–2014
- **Products:** ~63,000 electronics items
- **Reviewers:** ~192,000 unique users

> The 5-core version contains only reviewers and products with ≥5 interactions. The `verified_purchase` field is not included in this version.

---

## 📚 References

| # | Paper | Key Contribution |
|---|-------|-----------------|
| [1] | Ott et al., ACL 2011 | First gold-standard fake review dataset; 89.8% SVM benchmark |
| [2] | Mukherjee et al., ICWSM 2013 | Behavioural features; real-world domain gap discovery |
| [3] | Luca & Zervas, Management Science 2015 | 16% real-world fraud rate; economic signals |
| [4] | Crawford et al., Journal of Big Data 2015 | Survey of ML techniques for review spam |
| [5] | Refaeli & Hajek, Neural Computing 2021 | BERT achieves 91% (crowdsourced), 73% (real-world) |
| [6] | Jindal & Liu, WSDM 2008 | First automated review spam detection |
| [7] | McAuley & Leskovec, RecSys 2013 | Amazon dataset construction |

---

## 🤖 GenAI Declaration

Claude (Anthropic, claude.ai) was used to assist with project framework design, code structure, debugging, and documentation. All machine learning implementations, analytical decisions, model evaluation, and conclusions are the original work of the project team.

---

## 📄 License

This project is submitted as academic coursework for CS6502 Applied Big Data. All rights reserved.

---

<div align="center">
  <sub>CS6502 Applied Big Data | April 2026</sub>
</div>
