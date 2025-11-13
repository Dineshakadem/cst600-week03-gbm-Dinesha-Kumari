# Week 3 — Disease Diagnosis with Gradient Boosting (GBM)

**Course:** CST600  
**Student:** Dinesha Kumari  
**Repository:** `cst600-week03-gbm-DineshaKumari`  
**Toolchain:** Python (3.10+), VS Code, GitHub, GitHub Copilot  

---

## 🩺 Project Overview
This project applies **Gradient Boosting Machines (GBM)** using **scikit-learn** to build a predictive model for **disease diagnosis**.  
The dataset used is the **Breast Cancer Wisconsin Diagnostic Dataset**, available directly from `sklearn.datasets.load_breast_cancer()`.

The goal is to accurately classify whether a tumor is *malignant* or *benign* based on cell-nuclei features.

---

## ⚙️ Environment Setup
### 1. Clone the Repository
```bash
git clone https://github.com/Dineshakadem/cst600-week03-gbm-DineshaKumari.git
cd cst600-week03-gbm-DineshaKumari
2. Create and Activate a Virtual Environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\activate

3. Install Dependencies
pip install -r requirements.txt

▶️ How to Run
python src/main.py


This will:

Load and save the raw dataset to data/raw/breast_cancer_raw.csv.

Run EDA (plots shown interactively and saved in figures/).

Split data into train/test sets (stratified 80/20) and save to data/processed/.

Train a Gradient Boosting Classifier with justified hyperparameters.

Evaluate performance (metrics + plots).

📊 Key Results
Metric	Score
Accuracy	0.956
Precision	0.947
Recall	0.986
F1-Score	0.966
ROC-AUC	0.987

5-Fold Stratified CV ROC-AUC: ≈ 0.991

✅ The model generalizes well with strong sensitivity (recall) and ROC-AUC — suitable for diagnostic use where minimizing false negatives is critical.

🧩 Project Structure
cst600-week03-gbm-DineshaKumari/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/               # raw dataset (CSV)
│   └── processed/         # train/test splits
│
├── figures/               # saved plots (EDA, CM, ROC, importance)
│
└── src/
    ├── main.py            # main execution pipeline
    ├── eda.py             # exploratory data analysis
    ├── preprocessing.py   # train/test split + preprocessing
    ├── model_gbm.py       # GBM model training, eval, plots
    └── utils.py           # helper functions (optional)

🧠 Model & Hyperparameters

Gradient Boosting Classifier configuration:

Parameter	Value	Reason
n_estimators	200	balances bias & variance
learning_rate	0.1	standard shrinkage value
max_depth	3	shallow trees improve generalization
subsample	0.8	stochastic boosting to reduce overfitting
random_state	42	reproducibility
n_iter_no_change	10	early stopping
validation_fraction	0.1	internal validation

📈 Figures (saved in /figures)

feature_histograms.png — distributions of selected features

correlation_heatmap.png — simple feature correlation view

confusion_matrix.png — classification performance overview

roc_curve.png — ROC-AUC visualization

feature_importance.png — top 10 predictors

💡 Interpretation (for stakeholders)

Top predictors of malignancy include:

Worst Perimeter, Worst Area, Mean Concave Points, Worst Concavity
→ Tumors with larger, more irregular shapes are highly indicative of malignancy.

These features are consistent with clinical knowledge of tumor morphology.

🧩 Responsible Modeling

No sensitive attributes used (dataset includes only medical image-derived features).

Stratified splitting prevents class imbalance bias.

Avoided data leakage by using only features available at prediction time.

Tree-based GBM requires no feature scaling — preserves interpretability.

