"""Helper functions for the ML Group 16 notebook (90-day repeat purchase prediction).

The notebook ML_Group_16_final.ipynb imports everything from this file, so its
cells stay short. Each block below matches one part of the notebook:

1. Data loading and cleaning (fixed, row-by-row rules and exploration tables)
2. Splitting and folds (temporal holdout and time-ordered folds)
3. Preprocessing pipeline (imputation, scaling, one-hot encoding)
4. Evaluation (fold scores, paired differences, model comparison)
5. Plots
6. Feature selection
7. Ensembles
8. Open-ended analysis (feature-group ablation and error analysis)
9. Deployment (final pipeline and submission files)

Functions that need data (development rows, folds, ...) receive it as
arguments: nothing here reads a variable of the notebook.
"""

# Standard library
import json
import warnings
from pathlib import Path

# Data, statistics and plots
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from scipy.stats import pointbiserialr

# scikit-learn: preprocessing and pipelines
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

# scikit-learn: models used inside helpers
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier

# scikit-learn: feature selection, validation and metrics
from sklearn.feature_selection import SelectKBest, f_classif, SelectFromModel, RFE
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (f1_score, roc_auc_score, confusion_matrix, roc_curve,
                             precision_recall_curve)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RANDOM_STATE = 42
PLOT_BLUE = "#1779A8"
PLOT_ORANGE = "#C96A00"

DATA_DIR = Path("data/raw")
RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"
SUBMISSIONS_DIR = RESULTS_DIR / "submissions"

TARGET = "repeat_purchase_90d"

# The four feature groups found in the exploration (A-D)
FEATURE_GROUPS = {
    "A": ["Total a Pagar", "Total Bruto", "Total Liquido", "Total Imp_", "Total Portes",
          "Total Desc_ Global", "Total Desc_ Linha", "Custo", "N_ Detalhes",
          "invoice_count_current_purchase"],
    "B": ["customer_tenure_days", "prior_purchase_count", "prior_total_spend",
          "prior_mean_purchase_value", "prior_std_purchase_value", "prior_min_purchase_value",
          "prior_max_purchase_value", "days_since_previous_purchase"],
    "C": ["purchase_count_30d", "purchase_count_90d", "purchase_count_180d", "purchase_count_365d",
          "spend_30d", "spend_90d", "spend_180d", "spend_365d",
          "prior_mean_gap_days", "prior_std_gap_days"],
    "D": ["payment_type", "salesperson", "commercial_zone", "transport_method",
          "warehouse", "document_series", "customer_since_year"],
}
GROUP_NAMES = {"A": "Current transaction", "B": "Customer history",
               "C": "Recent activity", "D": "Commercial profile"}
# From clientes.csv only customer_since_year is kept (in group D).
# Every other column of clientes.csv is placeholder text (e.g. "#REF!") and is not used.

# Columns created by clean_raw, and the group each one comes from
ENGINEERED = ["is_first_purchase", "purchase_rhythm_ratio", "recent_annual_share"]
ENGINEERED_GROUP = {"is_first_purchase": "B", "purchase_rhythm_ratio": "B", "recent_annual_share": "C"}
RATIOS = ["purchase_rhythm_ratio", "recent_annual_share"]

# Minimum number of earlier purchases needed for each history column to exist
MIN_PRIOR_PURCHASES = {
    "days_since_previous_purchase": 1, "prior_mean_purchase_value": 1,
    "prior_min_purchase_value": 1, "prior_max_purchase_value": 1,
    "prior_std_purchase_value": 2, "prior_mean_gap_days": 2, "prior_std_gap_days": 3,
}
PLACEHOLDER_VALUE = 1_000_000_000

# Thresholds searched on the pooled out-of-fold probabilities
THRESHOLDS = np.round(np.arange(0.20, 0.81, 0.01), 2)

# Number of columns kept by the filter selector
K_VALUES = [10, 20, 30, 40]

# Selector names -> the settings written in shortlist.json
SELECTOR_TEXT = {"none": "none (all columns)",
                 "embedded L1": "SelectFromModel(LogisticRegression(l1_ratio=1, solver='liblinear', C=0.1), threshold=1e-8)",
                 "tree importance": "SelectFromModel(RandomForestClassifier(n_estimators=100, min_samples_leaf=10), threshold='median')",
                 "wrapper RFE k=20": "RFE(LogisticRegression(max_iter=2000), n_features_to_select=20)"}
SELECTOR_TEXT.update({f"filter k={k}": f"SelectKBest(f_classif, k={k})" for k in K_VALUES})

# Hyperparameter grids of the shortlisted models (declared before any search)
GRIDS = {
    "Random Forest": {"model__min_samples_leaf": [5, 10, 20, 40], "model__max_features": ["sqrt", 0.3]},
    "Logistic Regression": {"model__C": [0.001, 0.01, 0.1, 1, 10]},
    "MLP": {"model__hidden_layer_sizes": [(16,), (32,), (64,), (128,)], "model__alpha": [0.001, 0.1, 1.0, 10.0]},
    "SVC": {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.001]},
}

# Model names written in the saved choices -> scikit-learn classes
MODEL_CLASSES = {"Logistic Regression": LogisticRegression, "Random Forest": RandomForestClassifier}


def predictor_columns(include_noise=False):
    """Return the numeric and categorical predictor names (groups A-D plus the engineered columns)."""
    numeric = FEATURE_GROUPS["A"] + FEATURE_GROUPS["B"] + FEATURE_GROUPS["C"] + ENGINEERED
    if include_noise:
        numeric = numeric + ["random_noise"]
    return numeric, list(FEATURE_GROUPS["D"])


NUMERIC, CATEGORICAL = predictor_columns()
FEATURES = NUMERIC + CATEGORICAL

# Columns of each group, with the engineered columns added to their source group
GROUP_COLUMNS = {g: cols + [c for c, src in ENGINEERED_GROUP.items() if src == g]
                 for g, cols in FEATURE_GROUPS.items()}


def setup_notebook():
    """Fix the random seed, hide library FutureWarnings, set the plot style and create the output folders."""
    # A one-hot level can be constant inside an early training fold: SelectKBest then warns,
    # gives it no score and ranks it last, which is what we want.
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", module="sklearn.feature_selection")
    np.random.seed(RANDOM_STATE)
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.dpi"] = 110
    pd.set_option("display.max_columns", 50)
    for folder in [FIGURES_DIR, SUBMISSIONS_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def feature_group_table():
    """Name, size and columns of each feature group."""
    return pd.DataFrame({"name": GROUP_NAMES,
                         "n_columns": {g: len(cols) for g, cols in FEATURE_GROUPS.items()},
                         "columns": {g: ", ".join(cols) for g, cols in FEATURE_GROUPS.items()}})


def save_json(obj, path):
    """Write a dictionary to a JSON file and print it."""
    Path(path).write_text(json.dumps(obj, indent=2))
    print(json.dumps(obj, indent=2))


# ---------------------------------------------------------------------------
# 1. Data loading and cleaning
# ---------------------------------------------------------------------------

def load_data(data_dir=DATA_DIR):
    """Return train and test with the customer table joined, and the sample submission."""
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    customers = pd.read_csv(data_dir / "clientes.csv")
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    train = train.merge(customers, on="customer_id", how="left", validate="many_to_one")
    test = test.merge(customers, on="customer_id", how="left", validate="many_to_one")
    for frame in [train, test]:
        frame["purchase_date"] = pd.to_datetime(frame["purchase_date"], errors="coerce")
    return train, test, sample


def find_empty_rows(raw):
    """Rows with no transaction data: no date and no amount."""
    return raw["purchase_date"].isna() & raw["Total a Pagar"].isna()


def clean_raw(frame):
    """Apply the fixed cleaning rules from Section II and return a new frame."""
    df = frame.copy()

    # 1. Impossible values become missing: negative day gaps and the 1e9 placeholder
    for col in ["days_since_previous_purchase", "prior_mean_gap_days"]:
        df.loc[df[col] < 0, col] = np.nan
    for col in ["prior_mean_purchase_value", "spend_365d"]:
        df.loc[(df[col] == PLACEHOLDER_VALUE) | (df[col] < 0), col] = np.nan

    # 2. Structural missing values: the history does not exist yet, so the value is 0
    df["is_first_purchase"] = (df["prior_purchase_count"] == 0).astype(int)
    for col, needed in MIN_PRIOR_PURCHASES.items():
        structural = df[col].isna() & (df["prior_purchase_count"] < needed)
        df.loc[structural, col] = 0.0
    no_purchases_last_year = df["spend_365d"].isna() & (df["purchase_count_365d"] == 0)
    df.loc[no_purchases_last_year, "spend_365d"] = 0.0

    # 3. Two ratio features that describe the purchase rhythm
    mean_gap = df["prior_mean_gap_days"].where(df["prior_mean_gap_days"] > 0)
    df["purchase_rhythm_ratio"] = (df["days_since_previous_purchase"] / mean_gap).fillna(0.0)
    count_365 = df["purchase_count_365d"].where(df["purchase_count_365d"] > 0)
    df["recent_annual_share"] = (df["purchase_count_90d"] / count_365).fillna(0.0)

    # 4. Categories: blank text becomes its own "Missing" level; the year is a category
    df["customer_since_year"] = df["customer_since_year"].astype("string")
    for col in FEATURE_GROUPS["D"]:
        df[col] = df[col].astype("string").fillna("Missing")
    return df


def clean_train(train_raw):
    """Drop the empty rows, apply clean_raw and sort the rows by date."""
    empty = find_empty_rows(train_raw)
    return clean_raw(train_raw[~empty]).sort_values("purchase_date").reset_index(drop=True)


def data_overview(train_raw, test_raw, customers):
    """Rows, customers and date range of each table."""
    return pd.DataFrame({
        "Rows": [len(train_raw), len(test_raw), len(customers)],
        "Customers": [train_raw.customer_id.nunique(), test_raw.customer_id.nunique(), customers.customer_id.nunique()],
        "First date": [train_raw.purchase_date.min().date(), test_raw.purchase_date.min().date(), "-"],
        "Last date": [train_raw.purchase_date.max().date(), test_raw.purchase_date.max().date(), "-"],
    }, index=["train.csv", "test.csv", "clientes.csv"])


def quality_issues(df):
    """Count each data problem in one table."""
    first = df["prior_purchase_count"] == 0
    no_data = find_empty_rows(df)
    return {
        "Rows with no transaction data (date and amounts empty)": no_data.sum(),
        "First purchases (no history yet)": first.sum(),
        "Negative days_since_previous_purchase": (df["days_since_previous_purchase"] < 0).sum(),
        "Negative prior_mean_gap_days": (df["prior_mean_gap_days"] < 0).sum(),
        "prior_mean_purchase_value = 1e9": (df["prior_mean_purchase_value"] == PLACEHOLDER_VALUE).sum(),
        "spend_365d = 1e9": (df["spend_365d"] == PLACEHOLDER_VALUE).sum(),
        "Negative prior_mean_purchase_value": (df["prior_mean_purchase_value"] < 0).sum(),
        "Negative spend_365d": (df["spend_365d"] < 0).sum(),
        "days_since_previous_purchase missing, not a first purchase": (df["days_since_previous_purchase"].isna() & ~first & ~no_data).sum(),
        "customer_type missing": df["customer_type"].isna().sum(),
    }


def missing_by_cause(raw):
    """Missing cells of each column split into empty rows, structural (history too short) and other."""
    empty = find_empty_rows(raw)
    # Columns with missing values beyond the empty rows
    missing_cols = [c for c in NUMERIC + CATEGORICAL if c in raw and raw.loc[~empty, c].isna().any()]
    parts = {}
    for col in missing_cols:
        na = raw[col].isna()
        structural = na & ~empty & (raw["prior_purchase_count"] < MIN_PRIOR_PURCHASES.get(col, 0))
        parts[col] = {"Empty row": (na & empty).sum(), "Structural (history too short)": structural.sum(),
                      "Other": (na & ~empty & ~structural).sum()}
    parts = pd.DataFrame(parts).T
    return parts.loc[parts.sum(axis=1).sort_values().index]


def categorical_summary(train_raw, test_raw):
    """Levels, top-level share, rare levels and unseen test levels of each categorical column."""
    return pd.DataFrame({
        "Levels": {c: train_raw[c].nunique() for c in CATEGORICAL},
        "Top level share": {c: train_raw[c].value_counts(normalize=True).iloc[0] for c in CATEGORICAL},
        "Levels with < 10 rows": {c: (train_raw[c].value_counts() < 10).sum() for c in CATEGORICAL},
        "Test levels unseen in train": {c: len(set(test_raw[c].dropna()) - set(train_raw[c].dropna())) for c in CATEGORICAL},
    })


def customer_table_summary(customers):
    """Distinct values, missing share and one example value per column of the customer table."""
    cols = [c for c in customers.columns if c != "customer_id"]
    return pd.DataFrame({
        "Distinct values": customers[cols].nunique(),
        "Missing share": customers[cols].isna().mean(),
        "Example value": customers[cols].apply(lambda s: s.dropna().iloc[0] if s.notna().any() else "-"),
    })


def correlated_pairs(frame, columns, limit=0.8):
    """Pairs of columns with absolute correlation above `limit`, strongest first."""
    corr = frame[columns].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    return (upper.stack().loc[lambda s: s > limit].sort_values(ascending=False)
            .rename("|r|").to_frame())


def target_correlations(dev):
    """Point-biserial correlation of each numeric predictor (and the noise) with the target."""
    group_of = {col: g for g, cols in FEATURE_GROUPS.items() for col in cols}
    rows = []
    for col in NUMERIC + ["random_noise"]:
        valid = dev[col].notna()
        r = pointbiserialr(dev.loc[valid, TARGET], dev.loc[valid, col]).statistic
        rows.append({"feature": col, "group": group_of.get(col, "Engineered" if col in ENGINEERED else "Noise"), "r": r})
    return pd.DataFrame(rows).sort_values("r", key=abs, ascending=False).reset_index(drop=True)


def rate_by(frame, series):
    """Repeat rate and row count of `frame`, grouped by `series`."""
    return frame.groupby(series, observed=True)[TARGET].agg(["mean", "size"])


def key_variable_rates(dev):
    """Repeat rate across one key variable of each group (A-D)."""
    return {
        "A · Total a Pagar (decile)": rate_by(dev, pd.qcut(dev["Total a Pagar"], 10, labels=range(1, 11))),
        "B · prior_purchase_count": rate_by(dev, pd.cut(dev["prior_purchase_count"], [-1, 0, 2, 5, 20, np.inf],
                                                        labels=["0", "1-2", "3-5", "6-20", "21+"])),
        "C · purchase_count_90d": rate_by(dev, pd.cut(dev["purchase_count_90d"], [-1, 0, 1, 2, 4, np.inf],
                                                      labels=["0", "1", "2", "3-4", "5+"])),
        "D · payment_type (≥ 30 rows)": rate_by(dev, dev["payment_type"]).query("size >= 30").sort_values("mean"),
    }


def print_rate_ranges(panels):
    """Print the lowest and highest repeat rate of each panel, with its row count."""
    for title, rate in panels.items():
        print(f"{title:32s} min {rate['mean'].min():.0%} (n={rate.loc[rate['mean'].idxmin(), 'size']}) | "
              f"max {rate['mean'].max():.0%} (n={rate.loc[rate['mean'].idxmax(), 'size']})")


def drift_table(train_clean, test_clean):
    """Share of first purchases and medians of a few history columns: all train, last train year, test."""
    last_year = train_clean[train_clean.purchase_date >= train_clean.purchase_date.max() - pd.Timedelta(days=365)]
    drift_cols = ["is_first_purchase", "prior_purchase_count", "customer_tenure_days", "purchase_count_90d", "Total a Pagar"]
    drift = pd.DataFrame({"train (all)": train_clean[drift_cols].median(),
                          "train (last 365 days)": last_year[drift_cols].median(),
                          "test": test_clean[drift_cols].median()})
    drift.loc["is_first_purchase"] = [train_clean.is_first_purchase.mean(), last_year.is_first_purchase.mean(),
                                      test_clean.is_first_purchase.mean()]
    drift.index = ["share of first purchases"] + [f"median {c}" for c in drift_cols[1:]]
    return drift


def cleaning_effect(before, after):
    """Missing cells before clean_raw, impossible values turned missing, and missing cells after."""
    changed_cols = ["days_since_previous_purchase", "prior_mean_gap_days", "prior_std_gap_days",
                    "prior_mean_purchase_value", "prior_std_purchase_value", "spend_365d"]
    return pd.DataFrame({
        "Missing before": before[changed_cols].isna().sum(),
        "Impossible -> missing": [(before[c] < 0).sum() + (before[c] == PLACEHOLDER_VALUE).sum() for c in changed_cols],
        "Missing after": after[changed_cols].isna().sum(),
    })


def skew_table(frame):
    """Skew, median and maximum of the money columns, most skewed first."""
    money = FEATURE_GROUPS["A"][:8] + ["prior_total_spend", "spend_365d"]
    return pd.DataFrame({"skew": frame[money].skew(),
                         "median": frame[money].median(),
                         "max": frame[money].max()}).sort_values("skew", ascending=False)


def eda_key_numbers(train_raw, test_raw, train_clean, quality, n_inputs):
    """Key numbers of Section II, saved for the Abstract."""
    return {
        "train_rows": int(len(train_raw)), "test_rows": int(len(test_raw)),
        "train_customers": int(train_raw.customer_id.nunique()), "test_customers": int(test_raw.customer_id.nunique()),
        "test_rows_known_customer": round(float(test_raw.customer_id.isin(train_raw.customer_id).mean()), 4),
        "positive_rate": round(float(train_raw[TARGET].mean()), 4),
        "always_one_f1_train": round(float(2 * train_raw[TARGET].mean() / (1 + train_raw[TARGET].mean())), 4),
        "empty_rows_dropped": int(find_empty_rows(train_raw).sum()),
        "first_purchases_train": int(quality.loc["First purchases (no history yet)", "train"]),
        "negative_gaps": int(quality.iloc[2:4]["train"].sum()), "placeholder_1e9": int(quality.iloc[4:6]["train"].sum()),
        "negative_money_history": int(quality.iloc[6:8]["train"].sum()),
        "missing_gap_returning_customers": int(quality.iloc[8]["train"]),
        "train_dates": [str(train_raw.purchase_date.min().date()), str(train_raw.purchase_date.max().date())],
        "test_dates": [str(test_raw.purchase_date.min().date()), str(test_raw.purchase_date.max().date())],
        "rows_after_cleaning": int(len(train_clean)), "model_inputs": int(n_inputs),
    }


# ---------------------------------------------------------------------------
# 2. Splitting and folds
# ---------------------------------------------------------------------------

def temporal_split(rows, holdout_share=0.20, gap_days=90):
    """Split rows by date: development rows, a discarded 90-day gap, and the latest rows as holdout."""
    holdout_start = rows["purchase_date"].quantile(1 - holdout_share).normalize()
    gap_start = holdout_start - pd.Timedelta(days=gap_days)
    dev = rows[rows["purchase_date"] < gap_start]
    holdout = rows[rows["purchase_date"] >= holdout_start]
    return dev, holdout, holdout_start


def features_and_target(frame):
    """Predictors (plus random_noise, used in Section IV) and the target as integers."""
    return frame[FEATURES + ["random_noise"]], frame[TARGET].astype(int)


def print_split_summary(n_dropped, train_clean, dev, holdout, holdout_start):
    """Print the size and dates of the development rows and the holdout."""
    print(f"Rows dropped (no transaction data): {n_dropped}")
    print(f"Development: {len(dev):,} rows, {dev.purchase_date.min():%Y-%m-%d} to {dev.purchase_date.max():%Y-%m-%d}")
    print(f"Holdout:     {len(holdout):,} rows, from {holdout_start:%Y-%m-%d}  (gap rows discarded: {len(train_clean) - len(dev) - len(holdout)})")
    print(f"Predictors:  {len(NUMERIC)} numeric + {len(CATEGORICAL)} categorical")


def rows_in_90_days(dates):
    """Largest number of purchases that fall inside any 90-day window."""
    counts = pd.Series(1, index=pd.DatetimeIndex(dates)).sort_index().rolling("90D").sum()
    return int(counts.max())


def print_folds(cv, dev, y):
    """Print the size, dates and positive rate of each time-ordered fold."""
    for k, (tr, va) in enumerate(cv.split(dev), start=1):
        print(f"Fold {k}: train {len(tr):>4} rows (to {dev.purchase_date.iloc[tr[-1]]:%Y-%m}) | "
              f"validate {len(va):>4} rows ({dev.purchase_date.iloc[va[0]]:%Y-%m} to {dev.purchase_date.iloc[va[-1]]:%Y-%m}) | "
              f"positive rate {y.iloc[va].mean():.2f}")
    print(f"Gap between train and validation: {cv.gap} rows")


def data_spans(blocks):
    """Rows, first and last date and customers of each named data block."""
    return pd.DataFrame({
        name: {"rows": len(frame), "first date": f"{frame.purchase_date.min():%Y-%m-%d}",
               "last date": f"{frame.purchase_date.max():%Y-%m-%d}", "customers": frame.customer_id.nunique()}
        for name, frame in blocks.items()
    }).T


def fold_balance(cv, X, y):
    """Validation rows and positive rate of each fold."""
    return pd.DataFrame({
        "fold": range(1, cv.n_splits + 1),
        "validation rows": [len(va) for _, va in cv.split(X)],
        "positive rate": [y.iloc[va].mean() for _, va in cv.split(X)],
    })


# ---------------------------------------------------------------------------
# 3. Preprocessing pipeline
# ---------------------------------------------------------------------------

def signed_log1p(x):
    """log1p that keeps the sign, for skewed money amounts."""
    return np.sign(x) * np.log1p(np.abs(x))


def make_preprocessor(numeric=None, categorical=None, log_amounts=False):
    """Median imputation (+ missing indicators) and robust scaling for numbers; one-hot for categories."""
    numeric = NUMERIC if numeric is None else numeric
    categorical = CATEGORICAL if categorical is None else categorical
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if log_amounts:
        numeric_steps.append(("log", FunctionTransformer(signed_log1p)))
    numeric_steps.append(("scale", RobustScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), categorical),
    ])


def make_pipeline(model, numeric=None, categorical=None, selector=None, log_amounts=False):
    """Chain preprocessing, an optional feature selector and the model."""
    steps = [("prep", make_preprocessor(numeric, categorical, log_amounts))]
    if selector is not None:
        steps.append(("select", selector))
    steps.append(("model", model))
    return Pipeline(steps)


def describe_preprocessor(prep, X):
    """Print the columns produced by a fitted preprocessor and return their total number."""
    n_inputs = prep.transform(X).shape[1]
    n_indicators = len(prep.named_transformers_["num"].named_steps["impute"].indicator_.features_)
    onehot_names = pd.Series(prep.named_transformers_["cat"].get_feature_names_out())
    print(f"Numeric columns: {len(NUMERIC)} + {n_indicators} missing indicators")
    print(f"One-hot columns: {onehot_names.size} (from {len(CATEGORICAL)} categorical columns)")
    print("One-hot columns per variable:", {c: int(onehot_names.str.startswith(c + "_").sum()) for c in CATEGORICAL})
    print(f"Total model inputs: {n_inputs}")
    return n_inputs


# ---------------------------------------------------------------------------
# 4. Evaluation
# ---------------------------------------------------------------------------

def evaluate(pipe, X, y, cv, name=None):
    """Score a pipeline on the time-ordered folds.

    Returns a one-row summary (F1 at 0.5, ROC-AUC, best threshold on the pooled
    out-of-fold probabilities and its F1), the per-fold table and the out-of-fold probabilities.
    """
    folds, oof = [], pd.Series(np.nan, index=y.index)
    for k, (tr, va) in enumerate(cv.split(X), start=1):
        fitted = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        proba = fitted.predict_proba(X.iloc[va])[:, 1]
        oof.iloc[va] = proba
        folds.append({"fold": k, "f1": f1_score(y.iloc[va], proba >= 0.5),
                      "auc": roc_auc_score(y.iloc[va], proba)})
    folds = pd.DataFrame(folds)
    scored = oof.notna()
    f1_by_t = [f1_score(y[scored], oof[scored] >= t) for t in THRESHOLDS]
    best = int(np.argmax(f1_by_t))
    summary = {"model": name, "f1_mean": folds.f1.mean(), "f1_std": folds.f1.std(),
               "auc_mean": folds.auc.mean(), "best_threshold": THRESHOLDS[best],
               "f1_at_best_threshold": f1_by_t[best]}
    return summary, folds, oof


def paired_difference(folds_a, folds_b, metric="f1"):
    """Mean fold-by-fold difference (a - b), its standard error, and how many folds a wins."""
    diff = folds_a[metric].values - folds_b[metric].values
    return {"mean_diff": diff.mean(), "sem": diff.std(ddof=1) / np.sqrt(len(diff)),
            "wins": f"{(diff > 0).sum()}/{len(diff)}"}


def print_paired(diff, text, winner):
    """Print a paired difference as 'text: mean ± sem (SEM), winner wins k/n folds'."""
    print(f"{text}: {diff['mean_diff']:+.4f} ± {diff['sem']:.4f} (SEM), {winner} {diff['wins']} folds")


def summary_table(summaries):
    """Stack the one-row summaries of several runs into a table indexed by model."""
    return pd.DataFrame(summaries).set_index("model").round(4)


def benchmark_models(models, X, y, cv, floor_f1):
    """Score every model with the same preprocessing and folds; return the table and the fold scores."""
    rows, fold_scores = [], {}
    for name, model in models.items():
        summary, folds, _ = evaluate(make_pipeline(model), X, y, cv, name=name)
        rows.append(summary)
        fold_scores[name] = folds
    benchmark = pd.DataFrame(rows).set_index("model").sort_values("f1_mean", ascending=False)
    benchmark["gap_to_floor"] = benchmark["f1_mean"] - floor_f1
    return benchmark, fold_scores


def rank_models(benchmark):
    """Rank the models by F1 and by ROC-AUC and sort them by their mean rank."""
    # F1 at 0.5 depends on the threshold, ROC-AUC does not, so both count
    ranks = pd.DataFrame({"f1_rank": benchmark["f1_mean"].rank(ascending=False),
                          "auc_rank": benchmark["auc_mean"].rank(ascending=False)})
    ranks["mean_rank"] = ranks.mean(axis=1)
    return ranks.sort_values(["mean_rank", "f1_rank"])


def best_vs_others(benchmark, fold_scores, n_others=4):
    """Paired difference between the best model and the next `n_others` models."""
    best_name = benchmark.index[0]
    pairs = pd.DataFrame({other: paired_difference(fold_scores[best_name], fold_scores[other])
                          for other in benchmark.index[1:n_others + 1]}).T
    pairs.index.name = f"{best_name} minus"
    return pairs


def tuning_gain_table(tuned_results, reference_folds):
    """Benchmark F1, tuned F1 and their paired difference for each tuned model."""
    return pd.DataFrame({
        name: {"benchmark_f1": reference_folds[name].f1.mean(), "tuned_f1": tuned_results[name][0]["f1_mean"],
               **paired_difference(tuned_results[name][1], reference_folds[name])}
        for name in tuned_results}).T


def fold_f1_at(oof, threshold, y, cv):
    """F1 of each validation fold when the out-of-fold probabilities are cut at one threshold."""
    return np.array([f1_score(y.iloc[va], oof.iloc[va] >= threshold) for _, va in cv.split(y)])


def comparison_table(floor_folds, results, hard_folds, y, cv):
    """One row per candidate: floor, tuned models, soft voting and stacking, hard voting."""
    floor_f1 = floor_folds.f1.mean()
    rows = [{"model": "Always 1 (floor)", "f1_mean": floor_f1, "f1_std": floor_folds.f1.std(), "auc_mean": 0.5,
             "best_threshold": np.nan, "f1_at_best_threshold": floor_f1,
             "sem_at_threshold": floor_folds.f1.std() / np.sqrt(len(floor_folds))}]
    for name, (summary, folds, oof) in results.items():
        per_fold = fold_f1_at(oof, summary["best_threshold"], y, cv)
        rows.append({**summary, "sem_at_threshold": per_fold.std(ddof=1) / np.sqrt(len(per_fold))})
    rows.append({"model": "Hard voting", "f1_mean": hard_folds.f1.mean(), "f1_std": hard_folds.f1.std(),
                 "auc_mean": np.nan, "best_threshold": np.nan, "f1_at_best_threshold": hard_folds.f1.mean(),
                 "sem_at_threshold": hard_folds.f1.std() / np.sqrt(len(hard_folds))})
    return pd.DataFrame(rows).set_index("model")


def tied_candidates(comparison):
    """Selection rule, step 1: every candidate (with probabilities) whose F1 is within 2 SEM of the best one."""
    candidates = comparison.drop("Always 1 (floor)").dropna(subset=["best_threshold"])
    best = candidates["f1_at_best_threshold"].idxmax()
    cutoff = candidates.loc[best, "f1_at_best_threshold"] - 2 * candidates.loc[best, "sem_at_threshold"]
    tied = candidates.index[candidates["f1_at_best_threshold"] >= cutoff].tolist()
    print(f"Highest F1: {best} ({candidates.loc[best, 'f1_at_best_threshold']:.4f}); "
          f"within 2 SEM (>= {cutoff:.4f}): {tied}")
    return tied


def holdout_tiebreak(names, pipes, comparison, X_dev, y_dev, X_holdout, y_holdout):
    """Selection rule, step 2: refit each tied candidate on the development rows and score it on the holdout
    with its own out-of-fold threshold. Sorted from best to worst holdout F1."""
    rows = []
    for name in names:
        threshold = float(comparison.loc[name, "best_threshold"])
        proba = clone(pipes[name]).fit(X_dev, y_dev).predict_proba(X_holdout)[:, 1]
        rows.append({"model": name, "threshold": threshold,
                     "cv_f1": comparison.loc[name, "f1_at_best_threshold"],
                     "holdout_f1": f1_score(y_holdout, proba >= threshold),
                     "holdout_auc": roc_auc_score(y_holdout, proba)})
    return pd.DataFrame(rows).set_index("model").sort_values("holdout_f1", ascending=False)


def holdout_gap_table(comparison, name, threshold, floor_f1, holdout_f1, holdout_auc, holdout_floor):
    """Cross-validation scores next to the holdout scores, and their gap."""
    gap_table = pd.DataFrame({
        "cross-validation": [comparison.loc[name, "f1_at_best_threshold"], comparison.loc[name, "auc_mean"], floor_f1],
        "holdout": [holdout_f1, holdout_auc, holdout_floor]},
        index=[f"F1 at {threshold:.2f} (CV: pooled out-of-fold)", "ROC-AUC (CV: mean of folds)",
               "Floor F1 (always 1; CV: mean of folds)"])
    gap_table["gap (cv - holdout)"] = gap_table["cross-validation"] - gap_table["holdout"]
    return gap_table


def top_effects(fitted_pipe, n=15):
    """The n strongest coefficients (or impurity importances) of a fitted pipeline, and the axis label."""
    feature_names = fitted_pipe[:-1].get_feature_names_out()
    model = fitted_pipe.named_steps["model"]
    if hasattr(model, "coef_"):
        effects = pd.Series(model.coef_[0], index=feature_names)
        label = "Coefficient (change in log-odds)"
    else:
        effects = pd.Series(model.feature_importances_, index=feature_names)
        label = "Impurity importance"
    return effects.reindex(effects.abs().sort_values().index[-n:]), label


def model_choice(name, model, selector, threshold, cv_f1, **holdout_scores):
    """Dictionary with a model's simple parameters, selector, threshold and scores, ready for JSON."""
    params = {k: v for k, v in model.get_params().items()
              if isinstance(v, (int, float, str, bool, type(None)))}
    choice = {"model": name, "params": params,
              "selector": None if selector is None else {"k": selector.k},
              "threshold": threshold, "cv_f1": round(float(cv_f1), 4)}
    choice.update({k: round(float(v), 4) for k, v in holdout_scores.items()})
    return choice


# ---------------------------------------------------------------------------
# 5. Plots
# ---------------------------------------------------------------------------

def finish_plot(path=None):
    """Tighten the layout, save the figure if a path is given and show it."""
    plt.tight_layout()
    if path is not None:
        plt.savefig(path, bbox_inches="tight")
    plt.show()


def plot_class_balance(target):
    """Bar plot of the two target classes with counts and shares."""
    counts = target.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.bar(["No repeat (0)", "Repeat (1)"], counts.values, color=[PLOT_BLUE, PLOT_ORANGE])
    for i, n in enumerate(counts.values):
        ax.text(i, n, f"{n:,} ({n / counts.sum():.0%})", ha="center", va="bottom")
    ax.set(title="Target balance in train", ylabel="Purchases", ylim=(0, counts.max() * 1.15))
    finish_plot()


def plot_missing_by_cause(parts):
    """Stacked horizontal bars of missing cells per column, by cause."""
    fig, ax = plt.subplots(figsize=(8, 4))
    parts.plot.barh(stacked=True, ax=ax, color=["lightgrey", PLOT_BLUE, PLOT_ORANGE], width=0.75)
    ax.set(title="Missing values in train, by cause", xlabel="Missing cells (out of 6,534 rows)")
    ax.legend(loc="lower right")
    finish_plot()


def plot_target_correlations(target_corr):
    """Horizontal bars of the correlation with the target, coloured by feature group."""
    group_colors = {"A": "#9BB7D4", "B": PLOT_BLUE, "C": PLOT_ORANGE, "Engineered": "#5E9C5E", "Noise": "black"}
    fig, ax = plt.subplots(figsize=(8, 7.5))
    ax.barh(target_corr["feature"], target_corr["r"], color=target_corr["group"].map(group_colors))
    ax.invert_yaxis()
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.legend(handles=[Patch(color=c, label=GROUP_NAMES.get(g, g)) for g, c in group_colors.items()], loc="lower right")
    ax.set(title="Point-biserial correlation with repeat_purchase_90d", xlabel="r")
    finish_plot()


def plot_rate_panels(panels, overall):
    """One bar panel of repeat rate per key variable, with the overall rate as a dashed line."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    for ax, (title, rate) in zip(axes.ravel(), panels.items()):
        labels = [str(i).replace("Maybe Tomorrow Payment ", "P") for i in rate.index]
        ax.bar(labels, rate["mean"], color=PLOT_BLUE)
        ax.axhline(overall, color=PLOT_ORANGE, linestyle="--", label=f"overall {overall:.0%}")
        ax.set(title=title, ylim=(0, 1.05))
        ax.tick_params(axis="x", rotation=45 if len(labels) > 10 else 0)
    axes[0, 0].set_ylabel("Repeat rate")
    axes[1, 0].set_ylabel("Repeat rate")
    axes[0, 0].legend(loc="lower right")
    finish_plot()


def plot_noise_rate(noise_rate, overall, noise_r):
    """Line plot of the repeat rate by decile of random_noise."""
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(noise_rate.index.astype(int), noise_rate["mean"], marker="o", color=PLOT_BLUE)
    ax.axhline(overall, color=PLOT_ORANGE, linestyle="--", label=f"overall {overall:.0%}")
    ax.set(ylim=(0, 1), title=f"Repeat rate by random_noise decile (r = {noise_r:+.3f})",
           xlabel="random_noise decile", ylabel="Repeat rate")
    ax.legend()
    finish_plot()


def plot_yearly(yearly, test_years, overall, holdout_start):
    """Purchases per year (train and test) and the yearly repeat rate in train."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    axes[0].bar(yearly.index, yearly["size"], color=PLOT_BLUE, label="train")
    # 2025 has train rows (Jan-Feb) and test rows (from May), so the test bar is stacked on top
    axes[0].bar(test_years.index, test_years.values, bottom=yearly["size"].reindex(test_years.index, fill_value=0),
                color=PLOT_ORANGE, label="test")
    axes[0].set(title="Purchases per year", ylabel="Purchases")
    axes[0].legend()
    axes[1].plot(yearly.index, yearly["mean"], marker="o", color=PLOT_BLUE)
    axes[1].axhline(overall, color="grey", linestyle=":", label=f"overall {overall:.0%}")
    axes[1].axvline(holdout_start.year + holdout_start.dayofyear / 365, color=PLOT_ORANGE, linestyle="--",
                    label="holdout starts")
    axes[1].set(ylim=(0, 1), title="Repeat rate per year (train)", ylabel="Repeat rate")
    axes[1].legend(loc="lower left")
    finish_plot()


def plot_scores_vs_floor(values, errors, floor_f1, floor_label, xlim, xlabel, title,
                         legend=None, capsize=0, figsize=(8, 4), path=None):
    """Horizontal bars of model scores with error bars and the floor as a dashed line."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(values.index, values, xerr=errors, color=PLOT_BLUE, capsize=capsize)
    ax.axvline(floor_f1, color=PLOT_ORANGE, linestyle="--", label=floor_label)
    ax.set(xlim=xlim, xlabel=xlabel, title=title)
    ax.legend(**(legend or {}))
    finish_plot(path)


def plot_filter_curves(feature_selection, model_names, n_inputs, path=None):
    """F1 against k for SelectKBest, next to the score with all columns, one panel per model."""
    fig, axes = plt.subplots(1, len(model_names), figsize=(14, 3.8), sharey=True)
    for ax, model_name in zip(axes, model_names):
        rows = feature_selection[feature_selection["model"] == model_name].set_index("selector")
        curve = rows.loc[[f"filter k={k}" for k in K_VALUES]]
        ax.errorbar(K_VALUES, curve["f1_mean"], yerr=curve["f1_std"], marker="o", capsize=3,
                    color=PLOT_BLUE, label="SelectKBest")
        ax.axhline(rows.loc["none", "f1_mean"], color=PLOT_ORANGE, linestyle="--", label=f"all {n_inputs} columns")
        ax.set(title=model_name, xlabel="k (columns kept)", xticks=K_VALUES)
    axes[0].set_ylabel("F1 (mean of 4 folds)")
    axes[0].legend(loc="lower right")
    fig.suptitle("Filter selection: F1 against k")
    finish_plot(path)


def plot_holdout_evaluation(y, pred, proba, name, threshold, path=None):
    """Confusion matrix, ROC curve and precision-recall curve on the holdout."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.heatmap(confusion_matrix(y, pred), annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["No repeat", "Repeat"], yticklabels=["No repeat", "Repeat"])
    axes[0].set(xlabel="Predicted", ylabel="Actual", title=f"Confusion matrix (threshold {threshold:.2f})")
    fpr, tpr, _ = roc_curve(y, proba)
    axes[1].plot(fpr, tpr, color=PLOT_BLUE, lw=2, label=f"{name} (AUC = {roc_auc_score(y, proba):.3f})")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random (AUC = 0.50)")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve")
    axes[1].legend(loc="lower right")
    precision, recall, _ = precision_recall_curve(y, proba)
    axes[2].plot(recall, precision, color=PLOT_BLUE, lw=2, label=name)
    axes[2].axhline(y.mean(), color=PLOT_ORANGE, linestyle="--", label=f"Positive rate = {y.mean():.2f}")
    axes[2].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve", ylim=(0, 1.05))
    axes[2].legend(loc="lower left")
    finish_plot(path)


def plot_top_effects(top, label, name):
    """Horizontal bars of the strongest effects: blue raises, orange lowers the prediction."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index.str.replace("num__", "").str.replace("cat__", ""), top,
            color=np.where(top > 0, PLOT_BLUE, PLOT_ORANGE))
    ax.axvline(0, color="gray", lw=1)
    ax.set(xlabel=label, title=f"{name}: {len(top)} strongest features")
    finish_plot()


def plot_ablation(ablation, reference, path=None):
    """Paired F1 and AUC differences of each feature set against the reference, with ±2·SEM bars."""
    # A bar whose error bar crosses 0 means "no difference"
    plot_data = ablation.drop(index=reference).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, metric, color in [(axes[0], "f1", PLOT_BLUE), (axes[1], "auc", PLOT_ORANGE)]:
        ax.barh(plot_data.index, plot_data[f"delta_{metric}"], xerr=2 * plot_data[f"sem_{metric}"],
                color=color, capsize=3)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set(title=f"Change in {metric.upper()} vs all features (±2·SEM)",
               xlabel=f"Δ {metric.upper()} (mean over 4 folds)")
    finish_plot(path)


def plot_error_segments(segments, path=None):
    """Stacked false-positive and false-negative rates for each segment type."""
    segment_types = segments["segment_type"].unique()
    fig, axes = plt.subplots(1, len(segment_types), figsize=(15, 4), sharey=True)
    for ax, seg in zip(axes, segment_types):
        part = segments[segments.segment_type == seg]
        ax.bar(part["segment"], part["fp_rate"], color=PLOT_ORANGE, label="False positive")
        ax.bar(part["segment"], part["fn_rate"], bottom=part["fp_rate"], color=PLOT_BLUE, label="False negative")
        ax.set(title=seg, xlabel="")
        ax.tick_params(axis="x", rotation=30)
        plt.setp(ax.get_xticklabels(), ha="right")
    axes[0].set_ylabel("Share of rows misclassified")
    axes[0].legend()
    plt.suptitle("Where the reference model makes its out-of-fold errors")
    finish_plot(path)


def plot_reliability(deciles, threshold, path=None):
    """Predicted against observed repeat rate per decile, and the error rate per decile."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
    axes[0].plot(deciles["mean_proba"], deciles["repeat_rate"], marker="o", color=PLOT_BLUE, label="Reference model")
    axes[0].set(title="Reliability: predicted vs observed", xlabel="Mean predicted probability",
                ylabel="Observed repeat rate")
    axes[0].legend()
    axes[1].bar(deciles["segment"], deciles["error_rate"], color=PLOT_ORANGE)
    axes[1].set(title=f"Error rate by probability decile (threshold {threshold:.2f})",
                xlabel="Decile of predicted probability (1 = lowest)", ylabel="Error rate")
    finish_plot(path)


# ---------------------------------------------------------------------------
# 6. Feature selection
# ---------------------------------------------------------------------------

def make_selectors(model_name):
    """Return the candidate selectors (fresh, unfitted) for one model."""
    selectors = {"none": None}
    for k in K_VALUES:
        selectors[f"filter k={k}"] = SelectKBest(f_classif, k=k)
    selectors["embedded L1"] = SelectFromModel(
        LogisticRegression(l1_ratio=1, solver="liblinear", C=0.1, max_iter=1000,
                           random_state=RANDOM_STATE), threshold=1e-8)
    selectors["tree importance"] = SelectFromModel(
        RandomForestClassifier(n_estimators=100, min_samples_leaf=10, n_jobs=-1,
                               random_state=RANDOM_STATE), threshold="median")
    if model_name == "Logistic Regression":
        selectors["wrapper RFE k=20"] = RFE(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                                            n_features_to_select=20)
    return selectors


def run_feature_selection(model_names, models, X, y, cv, n_inputs):
    """Score every model with every selector; return the table and the fold scores."""
    rows, fold_scores = [], {}
    for model_name in model_names:
        for sel_name, selector in make_selectors(model_name).items():
            pipe = make_pipeline(models[model_name], selector=selector)
            summary, folds, _ = evaluate(pipe, X, y, cv, name=model_name)
            # Width kept, measured once on all development rows (for reporting only)
            width = n_inputs if selector is None else pipe[:-1].fit(X, y).transform(X).shape[1]
            rows.append({**summary, "selector": sel_name, "n_features": width})
            fold_scores[(model_name, sel_name)] = folds
    table = pd.DataFrame(rows)[["model", "selector", "n_features", "f1_mean", "f1_std",
                                "auc_mean", "best_threshold", "f1_at_best_threshold"]]
    return table, fold_scores


def selector_decisions(feature_selection, fold_scores, model_names):
    """Keep a model's best selector only if it beats no selection by more than 2 SEM on 3+ folds."""
    decisions = []
    for model_name in model_names:
        rows = feature_selection[(feature_selection["model"] == model_name) & (feature_selection["selector"] != "none")]
        best_sel = rows.sort_values("f1_mean", ascending=False)["selector"].iloc[0]
        diff = paired_difference(fold_scores[(model_name, best_sel)], fold_scores[(model_name, "none")])
        keep = diff["mean_diff"] > 2 * diff["sem"] and int(diff["wins"][0]) >= 3
        decisions.append({"model": model_name, "best selector": best_sel, **diff,
                          "choice": best_sel if keep else "none"})
    return pd.DataFrame(decisions).set_index("model")


# ---------------------------------------------------------------------------
# 7. Ensembles
# ---------------------------------------------------------------------------

def build_ensembles(pipes):
    """Hard voting, soft voting and stacking built from the same member pipelines."""
    members = list(pipes.items())
    hard_vote = VotingClassifier(members, voting="hard")
    soft_vote = VotingClassifier(members, voting="soft")
    stacking = StackingClassifier(members, final_estimator=LogisticRegression(max_iter=2000),
                                  cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE))
    return hard_vote, soft_vote, stacking


def evaluate_labels(pipe, X, y, cv):
    """Per-fold F1 of a model that only predicts labels (no probabilities)."""
    rows = []
    for k, (tr, va) in enumerate(cv.split(X), start=1):
        fitted = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        rows.append({"fold": k, "f1": f1_score(y.iloc[va], fitted.predict(X.iloc[va]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 8. Open-ended analysis
# ---------------------------------------------------------------------------

def split_types(columns):
    """Split a column list into the numeric and categorical lists expected by make_pipeline."""
    return [c for c in columns if c not in CATEGORICAL], [c for c in columns if c in CATEGORICAL]


def build_feature_sets():
    """All features, all without one group, one group alone, and all plus random_noise."""
    all_columns = [c for g in "ABCD" for c in GROUP_COLUMNS[g]]
    feature_sets = {"All features": all_columns}
    for g in "ABCD":
        feature_sets[f"Without {g} ({GROUP_NAMES[g]})"] = [c for c in all_columns if c not in GROUP_COLUMNS[g]]
    for g in "ABCD":
        feature_sets[f"Only {g} ({GROUP_NAMES[g]})"] = GROUP_COLUMNS[g]
    feature_sets["All + random_noise"] = all_columns + ["random_noise"]
    return feature_sets


def run_ablation(feature_sets, model, X, y, cv):
    """Score the same model on every feature set; return summaries, fold scores and out-of-fold probabilities."""
    summaries, fold_scores, oof_scores = {}, {}, {}
    for name, columns in feature_sets.items():
        numeric, categorical = split_types(columns)
        pipe = make_pipeline(clone(model), numeric=numeric, categorical=categorical)
        summaries[name], fold_scores[name], oof_scores[name] = evaluate(pipe, X, y, cv, name=name)
        print(f"{name:<34} F1 {summaries[name]['f1_mean']:.4f}   AUC {summaries[name]['auc_mean']:.4f}")
    return summaries, fold_scores, oof_scores


def verdict(diff, sem):
    """Label a paired difference: smaller than 2 SEM means no difference."""
    if abs(diff) < 2 * sem:
        return "no difference"
    return "better" if diff > 0 else "worse"


def ablation_table(feature_sets, summaries, fold_scores, reference):
    """Scores of each feature set and its paired F1 and AUC difference against the reference."""
    rows = []
    for name in feature_sets:
        f1_gap = paired_difference(fold_scores[name], fold_scores[reference], "f1")
        auc_gap = paired_difference(fold_scores[name], fold_scores[reference], "auc")
        rows.append({"feature_set": name, "n_columns": len(feature_sets[name]),
                     "f1_mean": summaries[name]["f1_mean"], "auc_mean": summaries[name]["auc_mean"],
                     "delta_f1": f1_gap["mean_diff"], "sem_f1": f1_gap["sem"], "wins_f1": f1_gap["wins"],
                     "verdict_f1": verdict(f1_gap["mean_diff"], f1_gap["sem"]),
                     "delta_auc": auc_gap["mean_diff"], "sem_auc": auc_gap["sem"], "wins_auc": auc_gap["wins"],
                     "verdict_auc": verdict(auc_gap["mean_diff"], auc_gap["sem"])})
    ablation = pd.DataFrame(rows).set_index("feature_set")
    ablation.loc[reference, ["sem_f1", "sem_auc", "wins_f1", "wins_auc", "verdict_f1", "verdict_auc"]] = np.nan
    return ablation


def robustness_table(ablation_rf, ablation_lr, reference):
    """F1 and AUC changes of the two ablations side by side, with the AUC rank of each feature set."""
    robustness = pd.DataFrame({"delta_f1_rf": ablation_rf["delta_f1"], "delta_f1_lr": ablation_lr["delta_f1"],
                               "delta_auc_rf": ablation_rf["delta_auc"], "delta_auc_lr": ablation_lr["delta_auc"]}
                              ).drop(index=reference)
    robustness["auc_rank_rf"] = robustness["delta_auc_rf"].rank(ascending=False).astype(int)
    robustness["auc_rank_lr"] = robustness["delta_auc_lr"].rank(ascending=False).astype(int)
    return robustness


def label_outcomes(dev, y, proba, threshold, cv):
    """Label every out-of-fold prediction as TP, FP, FN or TN and record its fold."""
    scored = proba.notna()
    errors = dev.loc[scored, ["purchase_date", "is_first_purchase", "prior_purchase_count",
                              "days_since_previous_purchase"]].copy()
    errors["actual"] = y[scored]
    errors["proba"] = proba[scored]
    errors["predicted"] = (errors["proba"] >= threshold).astype(int)
    errors["outcome"] = np.select(
        [(errors.actual == 1) & (errors.predicted == 1), (errors.actual == 0) & (errors.predicted == 1),
         (errors.actual == 1) & (errors.predicted == 0)], ["TP", "FP", "FN"], default="TN")
    errors["fold"] = 0
    for k, (_, va) in enumerate(cv.split(dev), start=1):
        errors.loc[dev.index[va], "fold"] = k
    return errors


def add_segment_columns(errors):
    """Add the customer-type, prior-purchase, recency and period segments to the error table."""
    errors["customer"] = errors["is_first_purchase"].map({1: "First purchase", 0: "Returning"})
    errors["prior_purchases"] = pd.cut(errors["prior_purchase_count"], [-1, 0, 2, 9, 29, np.inf],
                                       labels=["0", "1-2", "3-9", "10-29", "30+"])
    errors["days_since_last"] = pd.cut(errors["days_since_previous_purchase"].where(errors.is_first_purchase == 0),
                                       [-1, 30, 90, 365, np.inf], labels=["0-30", "31-90", "91-365", "365+"])
    errors["period"] = errors["fold"].map(
        lambda k: f"Fold {k} ({errors.loc[errors.fold == k, 'purchase_date'].min():%Y}-"
                  f"{errors.loc[errors.fold == k, 'purchase_date'].max():%Y})")
    return errors


def segment_table(frame, column, segment_type):
    """Rows, observed repeat rate, error rate and FP/FN rates for each value of a segment column."""
    table = frame.groupby(column, observed=True).agg(
        rows=("actual", "size"), repeat_rate=("actual", "mean"), mean_proba=("proba", "mean"),
        error_rate=("outcome", lambda s: s.isin(["FP", "FN"]).mean()),
        fp_rate=("outcome", lambda s: (s == "FP").mean()),
        fn_rate=("outcome", lambda s: (s == "FN").mean()))
    table.index = table.index.astype(str)
    return table.assign(segment_type=segment_type).rename_axis("segment").reset_index()


def error_segments(errors):
    """Segment tables for customer type, prior purchases, recency and validation period."""
    return pd.concat([segment_table(errors, "customer", "Customer type"),
                      segment_table(errors, "prior_purchases", "Prior purchases"),
                      segment_table(errors, "days_since_last", "Days since last purchase"),
                      segment_table(errors, "period", "Validation period")], ignore_index=True)


# ---------------------------------------------------------------------------
# 9. Deployment
# ---------------------------------------------------------------------------

def pipeline_from_json(path):
    """Rebuild the pipeline (preprocessing, optional SelectKBest, model) and its threshold from a saved choice."""
    choice = json.loads(Path(path).read_text())
    model = MODEL_CLASSES[choice["model"]](**choice["params"])
    selector = None
    if choice["selector"] is not None:
        selector = SelectKBest(f_classif, k=int(choice["selector"]["k"]))
    return make_pipeline(model, selector=selector), choice


def cleaning_counts(raw):
    """Count the rows touched by each fixed cleaning rule."""
    return {
        "Negative day gaps -> missing": int(((raw["days_since_previous_purchase"] < 0) | (raw["prior_mean_gap_days"] < 0)).sum()),
        "1e9 placeholder -> missing": int(((raw["prior_mean_purchase_value"] == PLACEHOLDER_VALUE) | (raw["spend_365d"] == PLACEHOLDER_VALUE)).sum()),
        "First purchases (history set to 0)": int((raw["prior_purchase_count"] == 0).sum()),
        "Missing values left for the imputer": int(clean_raw(raw)[NUMERIC].isna().any(axis=1).sum()),
    }


def build_submission(ids, predictions, sample):
    """Return the submission frame in sample_submission order and check its format."""
    pred_by_id = pd.Series(predictions, index=ids.values)
    submission = pd.DataFrame({"ID": sample["ID"],
                               TARGET: pred_by_id.reindex(sample["ID"]).values})
    assert len(submission) == 986 and submission["ID"].is_unique
    assert submission["ID"].equals(sample["ID"])
    assert submission[TARGET].notna().all() and set(submission[TARGET].unique()) <= {0, 1}
    submission[TARGET] = submission[TARGET].astype(int)
    return submission


def save_submission(ids, predictions, sample, version):
    """Build, check and save one submission file; return it."""
    submission = build_submission(ids, predictions, sample)
    submission.to_csv(SUBMISSIONS_DIR / f"ML_Group_16_Version{version}.csv", index=False)
    return submission


# Every file uploaded to Kaggle: version, model, role and public score (filled in after each upload)
KAGGLE_SUBMISSIONS = [
    ("V01", "Handout: Logistic Regression", "handout", 0.77283),
    ("V02", "Handout: Random Forest", "handout", 0.79713),
    ("V03", "Handout: Random Forest, 2000 trees, threshold 0.42", "handout", 0.80582),
    ("V04", "Logistic Regression (C = 0.01), threshold 0.50", "control", 0.79234),
    ("V05", "Random Forest (min_samples_leaf = 20), threshold 0.45", "FINAL", 0.79900),
    ("V06", "Always predict 1 (floor)", "control", 0.76409),
    ("V07", "Soft voting, Logistic Regression + Random Forest", "development", 0.78728),
    ("V08", "Random Forest (min_samples_leaf = 10), threshold 0.42", "development", 0.80291),
    ("V09", "Logistic Regression, threshold 0.37", "development", 0.78672),
    ("V10", "Random Forest + 17 extra ratio features", "development", 0.79606),
    ("V11", "Logistic Regression (C = 0.01) with log1p amounts", "development", 0.77165),
    ("V12", "Random Forest (min_samples_leaf = 20), 1000 trees, threshold 0.44", "development", 0.79802),
    ("V13", "SVC (C = 1) with log1p amounts, threshold 0.42", "development", 0.79207),
    ("V14", "Soft voting, Random Forest + Extra Trees + Logistic Regression", "development", 0.78865),
    ("V15", "Stacking, Random Forest + Logistic Regression + HistGradientBoosting", "development", 0.79404),
]


def submissions_table():
    """Every Kaggle submission with its role and public score."""
    return pd.DataFrame(KAGGLE_SUBMISSIONS, columns=["Version", "Model", "Role", "Kaggle public F1"]).set_index("Version")
