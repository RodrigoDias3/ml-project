# Everything & Then Some – Predicting 90-Day Repeat Purchases with Machine Learning

## Project Context

This project was developed for the **Machine Learning** course at NOVA IMS (2026/2027). The goal is to support **Everything & Then Some**, a wholesale company, by building a **machine learning model that predicts whether a customer buys again within 90 days** of the current purchase (`repeat_purchase_90d`).

The data covers past purchase occasions, the customer's history and a customer table. The test set holds later purchases, so the split is temporal. The project follows a complete **end-to-end Machine Learning pipeline**, delivered in a single notebook, and the predictions are submitted to a Kaggle competition.

---

## Objectives

1. **Classification Benchmarking** – Train and compare at least five classifiers covered in class.
2. **Model Optimization** – Improve performance through preprocessing, feature selection, hyperparameter tuning and the choice of decision threshold.
3. **Open-Ended Insights** – Measure how much each group of features adds and where the model makes its mistakes.
4. **Deployment** – Build a pipeline that applies every step to new data and writes the Kaggle submission file.

---

## Repository Structure

```
ml-project/
├── notebooks/
│   ├── final/
│   │   ├── ML_Group_16_final.ipynb      # Single notebook with the full pipeline (final delivery)
│   │   ├── functions_group16.py         # Preprocessing, feature selection, modelling and plotting functions
│   │   ├── extra_experiments/           # Experiments not in the clean notebook (separate form), Kaggle V11-V15
│   │   ├── data/raw/                    # train.csv, test.csv, clientes.csv, sample_submission.csv
│   │   └── results/
│   │       ├── figures/                 # Figures used in the notebook and in this README
│   │       └── submissions/             # Kaggle submission files
│   ├── handout/                         # First delivery (homework)
│   ├── development/                     # Experiments
│   ├── archive/                         # Older notebooks kept for reference
├── docs/                                # Project brief, homework brief, Kaggle guide
├── environment.yml                      # Conda environment
└── README.md
```

> The notebook must be run from the **`notebooks/final/`** folder, so that the relative paths to `data/raw/`, `results/` and `functions_group16.py` work.

---

## Machine Learning Pipeline

All reusable logic is in `functions_group16.py` and is imported into the notebook, so the same steps are used for validation and for the test set. The flowchart of the pipeline is shown below:

<p align="center">
  <img src="notebooks/final/results/figures/flowchart.png" width="100%" alt="Machine Learning Pipeline Flowchart">
</p>

### 1. Data Exploration and Cleaning

* Statistical summary and anomaly detection
* Fixed rules: impossible values set to missing, structural missing values set to 0
* Two ratio features built from the transaction columns
* Check of the `random_noise` column and of the customer table

### 2. Preprocessing

* Done inside a scikit-learn `Pipeline`, fitted on the training part of each fold only
* Median imputation with missing indicators
* `RobustScaler` for numeric features
* One-hot encoding for categorical features

### 3. Feature Selection

* ANOVA F-test (`SelectKBest`)
* L1 (Lasso) logistic regression
* Tree-based feature importance
* Recursive Feature Elimination (RFE)

### 4. Modelling

Tested models include:

* Logistic Regression
* Gaussian Naive Bayes
* K-Nearest Neighbours
* Decision Tree
* Random Forest
* AdaBoost
* Gradient Boosting
* MLP (neural network)
* SVC
* Hard voting, soft voting and stacking ensembles

### 5. Evaluation

* Strategy: **time-ordered cross-validation** (`TimeSeriesSplit`, 4 folds, 90-day gap) plus a **sealed temporal holdout** (latest 20% of the training period)
* Main metric: **F1 of the repeat class**, with **ROC-AUC** as a second metric
* Every score is compared with the "always predict repeat" floor

### 6. Optimization

* Hyperparameter tuning with `GridSearchCV` on the time-ordered folds
* Decision threshold chosen on the validation folds
* Comparison between baseline and tuned models

---

## Results

* **Final model: Random Forest** (300 trees, `min_samples_leaf=20`, `max_features="sqrt"`, threshold 0.45), refit on all clean training rows
* Cross-validation F1: **0.745** (tied with five other tuned models and ensembles, 0.745-0.750)
* Holdout F1: **0.782**, holdout ROC-AUC: **0.799** (always-repeat floor: 0.753)
* **Final Kaggle submission: V05, public F1 0.79900**

### Why this model

1. **Cross-validation could not separate the candidates.** Six tuned candidates (Logistic Regression, Random Forest, SVC, MLP, soft voting, stacking) were within 2 SEM of the best F1 (Logistic Regression, 0.7497).
2. **The most recent period broke the tie.** Among the tied candidates, the Random Forest had the best F1 on the holdout, the purchases closest to the Kaggle test period (0.782, against 0.778 for stacking and 0.756 for Logistic Regression). It is also simpler than stacking.
3. **Kaggle agreed with the holdout.** Random Forest files score 0.797-0.806 and Logistic Regression files 0.772-0.792. For V11-V15 the Kaggle order was the same as the holdout order, while cross-validation had ranked Logistic Regression first.
4. **We did not pick the file by its public score.** V03 and V08 score slightly higher (0.806 and 0.803), but they are also Random Forests and the gap is within the noise of the public leaderboard (70% of the test rows, about 690). V05 is the file the notebook reproduces exactly.

| Version | Model | Role | Public F1 |
|---|---|---|---|
| V01 | Logistic Regression (handout) | handout | 0.77283 |
| V02 | Random Forest (handout) | handout | 0.79713 |
| V03 | Random Forest, 2000 trees, threshold 0.42 (handout) | handout | 0.80582 |
| V04 | Logistic Regression, C = 0.01, threshold 0.50 | control | 0.79234 |
| **V05** | **Random Forest, min_samples_leaf = 20, threshold 0.45** | **FINAL** | **0.79900** |
| V06 | Always predict 1 (do-nothing floor) | control | 0.76409 |
| V07 | Soft voting, Logistic Regression + Random Forest | development | 0.78728 |
| V08 | Random Forest, min_samples_leaf = 10, threshold 0.42 | development | 0.80291 |
| V09 | Logistic Regression, threshold 0.37 | development | 0.78672 |
| V10 | Random Forest + 17 extra ratio features | development | 0.79606 |
| V11 | Logistic Regression, C = 0.01, log1p amounts | development | 0.77165 |
| V12 | Random Forest, min_samples_leaf = 20, 1000 trees, threshold 0.44 | development | 0.79802 |
| V13 | SVC, C = 1, log1p amounts, threshold 0.42 | development | 0.79207 |
| V14 | Soft voting, Random Forest + Extra Trees + Logistic Regression | development | 0.78865 |
| V15 | Stacking, Random Forest + Logistic Regression + HistGradientBoosting | development | 0.79404 |

The code of V11-V15 and of the other experiments that are not in the clean notebook is in `notebooks/final/extra_experiments/`.

---

## Deployment

The final solution includes a deployment pipeline that:

* Takes new data in the original format (`test.csv` and `clientes.csv`)
* Applies the same cleaning rules and the fitted preprocessing steps
* Uses the final model, refitted on all training rows, with the chosen threshold
* Writes a `.csv` file in the `ID,repeat_purchase_90d` format, ready for Kaggle

---

## Open-Ended Section

The open-ended part looks at **what drives the predictions and where they fail**:

- Ablation by feature group: A (current transaction), B (customer history), C (recent activity and time) and D (commercial profile)
- Error analysis by customer segment
- Robustness of these findings across different models

These results were used to support the final modelling decisions.

---

## Reproducibility

To run the project end-to-end:

1. Clone the repository
2. Create and activate the environment:
   ```
   conda env create -f environment.yml
   conda activate ml-project-g16
   ```
3. Open `notebooks/final/ML_Group_16_final.ipynb` from the `notebooks/final/` folder
4. Run the notebook from top to bottom

---

## Main Libraries

* numpy
* pandas
* scikit-learn
* scipy
* matplotlib
* seaborn
* category-encoders
* joblib

---

## Group 16

- Rodrigo Dias (20260558)
- Guilherme Almeida (20260556)
- Pedro Guedes (20260510)
- João Fahid (20250437)

---

## Final Notes

This project was developed strictly for academic purposes. All preprocessing, modelling and evaluation decisions are justified in the notebook, in line with the course rules.
