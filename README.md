# 💳 Loan Prediction with Various ML Models

A Jupyter notebook that explores the classic **Loan Prediction Problem** dataset and compares seven machine-learning classifiers on one question: *should this loan application be approved?*

📓 **Kaggle notebook:** https://www.kaggle.com/code/mahdy225/loan-prediction-w-various-ml-models

---

## 🎯 Problem

A finance company wants to **automate loan eligibility** using the details customers enter in an online application form. Given an applicant's profile, the model predicts whether the loan will be approved (`Y`) or rejected (`N`), which speeds up decision-making.

## 🧾 Dataset

Kaggle's *Loan Prediction Problem* dataset (`train_u6lujuX_CVtuZ9i.csv`): **614 applications × 13 columns**.

| Column | Description |
|---|---|
| `Loan_ID` | Unique loan reference (dropped before modelling) |
| `Gender`, `Married`, `Dependents` | Applicant demographics |
| `Education` | Graduate / Not Graduate |
| `Self_Employed` | Yes / No |
| `ApplicantIncome`, `CoapplicantIncome` | Monthly income of applicant / co-applicant |
| `LoanAmount`, `Loan_Amount_Term` | Amount requested and repayment term |
| `Credit_History` | 1 = meets guidelines, 0 = does not |
| `Property_Area` | Urban / Semiurban / Rural |
| `Loan_Status` | **Target**: Y (approved) / N (rejected) |

The data is **not** included in this repo. Download it from Kaggle (search for *Loan Prediction Problem Dataset*) and place the CSV in a `data/` folder.

## 🔍 What the notebook does

1. **Exploratory data analysis**
   - Count plots and percentages for every categorical column, missing-value checks
   - Histograms, violin plots and box plots for the income and loan-amount columns
   - Correlation heatmap and bivariate plots (e.g. Property Area vs Loan Status, Self-Employed vs Credit History)
2. **Preprocessing**
   - Drop `Loan_ID`
   - Impute missing values: **mode** for categorical columns, **mean** for `LoanAmount`
   - One-hot encode categorical features
   - Remove outliers with the **IQR rule**
   - **Square-root transform** the skewed income and loan-amount columns
   - 80/20 train/test split (`random_state=0`)
   - **SMOTE** oversampling and **MinMax scaling**, both applied to the training data only
3. **Modelling:** seven algorithms, with a few light hyperparameter sweeps
   - Logistic Regression
   - K-Nearest Neighbours (k = 1–20)
   - Support Vector Machine (RBF kernel)
   - Naive Bayes (Categorical and Gaussian)
   - Decision Tree (`max_leaf_nodes` 2–20)
   - Random Forest (1000 trees, `max_leaf_nodes` 2–24)
   - Gradient Boosting (`RandomizedSearchCV`)
4. **Model comparison:** accuracy table, plus classification reports and confusion matrices for several models

## 📊 Results

Test-set accuracy as shown in the notebook's saved outputs:

| Model | Accuracy |
|---|---|
| **SVM (RBF)** | **89.29%** |
| Logistic Regression | 85.71% |
| K-Nearest Neighbours (best k) | 85.71% |
| Categorical Naive Bayes | 85.71% |
| Decision Tree (best leaf count) | 85.71% |
| Random Forest (best leaf count) | 85.71% |
| Gaussian Naive Bayes | 82.14% |
| Gradient Boosting | 78.57% |

## ⚠️ Things to keep in mind when reading these numbers

- **The test set is tiny:** 28 samples, and only **2** of them are rejected loans. One extra correct prediction moves accuracy by about 3.6 points, so the gaps between models are not statistically meaningful.
- **Outlier removal shrinks the data a lot.** The IQR filter runs on every column, including the binary ones, so rare categories (like `Credit_History = 0`) are probably removed too. This likely explains why so few rejected loans remain.
- **KNN, Decision Tree and Random Forest scores are the best value from a sweep evaluated on the test set**, so they are somewhat optimistic. A validation split or cross-validation would be fairer.
- The closing markdown cell mentions a highest accuracy of 93%, but the saved outputs top out at **89.29%**; the table above reflects the outputs.
- `XGBClassifier` is imported but never used.

Ideas for next steps: cross-validation, a less aggressive outlier strategy, and reporting precision, recall and F1 for the rejected class rather than accuracy alone.

## 🚀 Run it yourself

```bash
git clone https://github.com/<your-username>/loan-prediction-ml-models.git
cd loan-prediction-ml-models
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Download the dataset from Kaggle and save it as `data/train_u6lujuX_CVtuZ9i.csv`.
2. In the notebook, change the data-loading line (it currently points to Kaggle's `../input/...` path) to `pd.read_csv("data/train_u6lujuX_CVtuZ9i.csv")`.
3. Run `jupyter notebook` and open `loan-prediction-w-various-ml-models.ipynb`.

The notebook was originally run on **Python 3.7** on Kaggle. On newer pandas versions, `df.corr()` may need `numeric_only=True`.

## 🛠 Tech stack

Python · pandas · NumPy · Matplotlib · Seaborn · missingno · SciPy · scikit-learn · imbalanced-learn

## 🙌 Credits

The notebook's own text credits **Mario Caesar** (linktr.ee/caesarmario_) as its author. Dataset: *Loan Prediction Problem Dataset* on Kaggle.
