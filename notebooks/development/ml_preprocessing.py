"""Shared preprocessing for the original group baseline and controlled experiments.

Data-dependent medians, encoder and scaler are fitted on fitting_rows only.
The supplied customer profile is assumed available at prediction time; its
historical provenance is not established by this module.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, RobustScaler

TARGET = "repeat_purchase_90d"
SEED = 42
GAP = pd.Timedelta(days=90)


def project_paths(start=None):
    """Find the repository from its root or any notebook subdirectory."""
    start = Path.cwd() if start is None else Path(start).resolve()
    required = ("train.csv", "test.csv", "clientes.csv", "sample_submission.csv")
    for root in (start, *start.parents):
        raw = root / "notebooks" / "handout" / "data" / "raw"
        if all((raw / name).is_file() for name in required):
            development = root / "notebooks" / "development"
            return raw, development / "data" / "processed", development / "results"
    raise FileNotFoundError(f"Cannot locate the ml-project raw CSVs from {start}")


def load_raw_data(raw_dir):
    train = pd.read_csv(raw_dir / "train.csv")
    test = pd.read_csv(raw_dir / "test.csv")
    customers = pd.read_csv(raw_dir / "clientes.csv")
    assert customers.customer_id.is_unique
    train_merged = train.merge(customers, on="customer_id", how="left", validate="many_to_one")
    test_merged = test.merge(customers, on="customer_id", how="left", validate="many_to_one")
    assert train_merged.ID.equals(train.ID) and test_merged.ID.equals(test.ID)
    return train, test, customers, train_merged, test_merged


def prepare_raw_rows(train, test, customers, train_merged, test_merged):
    # A row is severely incomplete if it lacks every original transaction predictor.
    transaction_features = [
        c for c in train.columns if c not in {"ID", "customer_id", TARGET}
    ]
    incomplete_mask = train[transaction_features].isna().all(axis=1)
    incomplete_ids = set(train.loc[incomplete_mask, "ID"])

    train_work = train_merged.loc[~train_merged["ID"].isin(incomplete_ids)].copy()
    test_work = test_merged.copy()

    # The customer_type column contains no observed information in the source table.
    assert customers["customer_type"].isna().all()
    train_work.drop(columns="customer_type", inplace=True)
    test_work.drop(columns="customer_type", inplace=True)

    # Parse dates for reliable chronological comparisons, without changing original files.
    for frame in [train_work, test_work]:
        frame["purchase_date"] = pd.to_datetime(frame["purchase_date"], errors="coerce")

    assert train_work["purchase_date"].notna().all()
    assert test_work["purchase_date"].notna().all()
    assert train_work["ID"].is_unique and test_work["ID"].is_unique
    assert len(train_work) == len(train) - incomplete_mask.sum()
    assert len(test_work) == len(test)
    return train_work, test_work, incomplete_mask

"""Shared preprocessing for the original group baseline and controlled experiments.

Data-dependent medians, encoder and scaler are fitted on fitting_rows only.
The supplied customer profile is assumed available at prediction time; its
historical provenance is not established by this module.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, RobustScaler

TARGET = "repeat_purchase_90d"
SEED = 42
GAP = pd.Timedelta(days=90)


def project_paths(start=None):
    """Find the repository from its root or any notebook subdirectory."""
    start = Path.cwd() if start is None else Path(start).resolve()
    required = ("train.csv", "test.csv", "clientes.csv", "sample_submission.csv")
    for root in (start, *start.parents):
        raw = root / "notebooks" / "handout" / "data" / "raw"
        if all((raw / name).is_file() for name in required):
            development = root / "notebooks" / "development"
            return raw, development / "data" / "processed", development / "results"
    raise FileNotFoundError(f"Cannot locate the ml-project raw CSVs from {start}")


def load_raw_data(raw_dir):
    train = pd.read_csv(raw_dir / "train.csv")
    test = pd.read_csv(raw_dir / "test.csv")
    customers = pd.read_csv(raw_dir / "clientes.csv")
    assert customers.customer_id.is_unique
    train_merged = train.merge(customers, on="customer_id", how="left", validate="many_to_one")
    test_merged = test.merge(customers, on="customer_id", how="left", validate="many_to_one")
    assert train_merged.ID.equals(train.ID) and test_merged.ID.equals(test.ID)
    return train, test, customers, train_merged, test_merged


def prepare_raw_rows(train, test, customers, train_merged, test_merged):
    # A row is severely incomplete if it lacks every original transaction predictor.
    transaction_features = [
        c for c in train.columns if c not in {"ID", "customer_id", TARGET}
    ]
    incomplete_mask = train[transaction_features].isna().all(axis=1)
    incomplete_ids = set(train.loc[incomplete_mask, "ID"])

    train_work = train_merged.loc[~train_merged["ID"].isin(incomplete_ids)].copy()
    test_work = test_merged.copy()

    # The customer_type column contains no observed information in the source table.
    assert customers["customer_type"].isna().all()
    train_work.drop(columns="customer_type", inplace=True)
    test_work.drop(columns="customer_type", inplace=True)

    # Parse dates for reliable chronological comparisons, without changing original files.
    for frame in [train_work, test_work]:
        frame["purchase_date"] = pd.to_datetime(frame["purchase_date"], errors="coerce")

    assert train_work["purchase_date"].notna().all()
    assert test_work["purchase_date"].notna().all()
    assert train_work["ID"].is_unique and test_work["ID"].is_unique
    assert len(train_work) == len(train) - incomplete_mask.sum()
    assert len(test_work) == len(test)
    return train_work, test_work, incomplete_mask

def chronological_split(rows):
    dates = rows.purchase_date
    holdout_start = dates.quantile(.80).normalize()
    gap_start = holdout_start - GAP
    dev = rows.loc[dates < gap_start].copy()
    val = rows.loc[dates >= holdout_start].copy()
    gap = rows.loc[dates.ge(gap_start) & dates.lt(holdout_start)].copy()
    assert len(dev) + len(val) + len(gap) == len(rows)
    assert dev.purchase_date.max() < gap_start
    assert val.purchase_date.min() >= holdout_start
    return dev, val, gap, holdout_start


def annual_spend_bounds(frame):
    count = frame["purchase_count_365d"]
    minimum = frame["prior_min_purchase_value"]
    maximum = frame["prior_max_purchase_value"]

    lower = count * minimum
    upper = count * maximum

    nonnegative = minimum.ge(0)

    lower.loc[nonnegative] = pd.concat(
        [lower, frame["spend_180d"]], axis=1
    ).max(axis=1).loc[nonnegative]

    upper.loc[nonnegative] = pd.concat(
        [upper, frame["prior_total_spend"]], axis=1
    ).min(axis=1).loc[nonnegative]

    lower = lower.round(2)
    upper = upper.round(2)

    valid = (
        count.gt(0)
        & count.le(frame["prior_purchase_count"])
        & minimum.notna()
        & maximum.notna()
        & minimum.le(maximum)
        & np.isfinite(lower)
        & np.isfinite(upper)
        & lower.le(upper)
    )

    return lower.where(valid), upper.where(valid)

def clean_known_anomalies(frame):
    result = frame.copy()

    for col in ["days_since_previous_purchase", "prior_mean_gap_days"]:
        invalid = result[col].lt(0)
        result[f"{col}_invalid_negative_flag"] = invalid.astype("int8")
        result.loc[invalid, col] = np.nan

    # Record original anomalies before correcting values.
    for col in ["prior_mean_purchase_value", "spend_365d"]:
        result[f"{col}_billion_flag"] = (
            result[col].eq(1_000_000_000).astype("int8")
        )
        result[f"{col}_negative_financial_flag"] = (
            result[col].lt(0).astype("int8")
        )

    # Recover historical means when total, count and extremes agree.
    count = result["prior_purchase_count"]
    expected_mean = result["prior_total_spend"].div(
        count.where(count.gt(0))
    )

    minimum = result["prior_min_purchase_value"]
    maximum = result["prior_max_purchase_value"]

    recoverable = (
        count.gt(0)
        & np.isfinite(expected_mean)
        & minimum.notna()
        & maximum.notna()
        & minimum.le(maximum)
        & expected_mean.ge(minimum - 0.02)
        & expected_mean.le(maximum + 0.02)
    )

    inconsistent = (
        result["prior_mean_purchase_value"].notna()
        & recoverable
        & ~np.isclose(
            result["prior_mean_purchase_value"],
            expected_mean,
            atol=0.02,
            rtol=1e-6
        )
    )

    result["prior_mean_purchase_value_inconsistent_flag"] = (
        inconsistent.astype("int8")
    )

    sentinel = result["prior_mean_purchase_value_billion_flag"].eq(1)
    result.loc[inconsistent | sentinel, "prior_mean_purchase_value"] = np.nan

    reconstruct = (
        recoverable
        & result["prior_mean_purchase_value"].isna()
    )

    result.loc[reconstruct, "prior_mean_purchase_value"] = (
        expected_mean.loc[reconstruct]
    )

    result["prior_mean_purchase_value_reconstructed_flag"] = (
        reconstruct.astype("int8")
    )

    # Check annual spending against historical bounds.
    lower, upper = annual_spend_bounds(result)
    spending = result["spend_365d"]

    inconsistent = (
        spending.notna()
        & lower.notna()
        & (
            spending.lt(lower - 0.02)
            | spending.gt(upper + 0.02)
        )
    )

    result["spend_365d_inconsistent_flag"] = inconsistent.astype("int8")

    sentinel = result["spend_365d_billion_flag"].eq(1)
    result.loc[inconsistent | sentinel, "spend_365d"] = np.nan

    # Recover annual spending when all prior purchases are within 365 days.
    reconstruct = (
        result["spend_365d"].isna()
        & lower.notna()
        & result["purchase_count_365d"].eq(count)
        & result["prior_total_spend"].ge(lower - 0.02)
        & result["prior_total_spend"].le(upper + 0.02)
    )

    result.loc[reconstruct, "spend_365d"] = (
        result.loc[reconstruct, "prior_total_spend"]
    )

    result["spend_365d_reconstructed_flag"] = reconstruct.astype("int8")

    return result

minimum_previous_purchases = {
    "days_since_previous_purchase": 1,
    "prior_mean_purchase_value": 1,
    "prior_min_purchase_value": 1,
    "prior_max_purchase_value": 1,
    "prior_std_purchase_value": 2,
    "prior_mean_gap_days": 2,
    "prior_std_gap_days": 3
}

def fill_structural_missingness(frame):
    result = frame.copy()
    count = result["prior_purchase_count"]
    result["is_first_purchase"] = count.eq(0).astype("int8")

    for col, n_required in minimum_previous_purchases.items():
        structural = result[col].isna() & count.lt(n_required)
        result[f"{col}_structural_missing"] = structural.astype("int8")
        result.loc[structural, col] = 0.0  # Technical placeholder, not an observed value.

    # If there were no purchases in the previous year, annual purchase spending
    # is structurally zero under the provided purchase-count interpretation.
    annual_no_purchases = (
        result["spend_365d"].isna()
        & result["purchase_count_365d"].eq(0)
    )
    result["spend_365d_no_purchases_flag"] = annual_no_purchases.astype("int8")
    result.loc[annual_no_purchases, "spend_365d"] = 0.0
    return result

remaining_expected = [
    "days_since_previous_purchase",
    "prior_mean_purchase_value",
    "prior_mean_gap_days",
    "spend_365d"
]

def fit_unavailable_medians(fitting_data):
    medians = {}
    for col in remaining_expected:
        observed = fitting_data[col]
        if col == "spend_365d":
            # All remaining annual-spend missing values have positive annual counts.
            # Use observed spend from transactions with positive annual counts.
            observed = observed.where(fitting_data["purchase_count_365d"].gt(0))
        value = observed.median(skipna=True)
        if pd.isna(value):
            raise ValueError(f"No valid training observations to impute {col}")
        medians[col] = float(value)
    return medians

def finish_missing_values(frame, medians):
    result = fill_structural_missingness(frame)
    lower, upper = annual_spend_bounds(result)

    # Identify remaining unknown values separately from structural missingness.
    for col, median in medians.items():
        missing = result[col].isna()
        result[f"{col}_missing_unavailable"] = missing.astype("int8")
        result[col] = result[col].fillna(median)

        if col == "spend_365d":
            bounded = missing & lower.notna() & upper.notna()

            result.loc[bounded, col] = result.loc[bounded, col].clip(
                lower=lower.loc[bounded],
                upper=upper.loc[bounded]
            )

    # String categories use an explicit label rather than a learned mode.
    category_cols = result.select_dtypes(include=["object", "string", "category"]).columns
    for col in category_cols:
        result[col] = result[col].replace(r"^\s*$", np.nan, regex=True).fillna("Missing")

    # If an unexpected numeric field remains missing, stop rather than hide it.
    unfinished_numeric = result.select_dtypes(include="number").isna().sum()
    if unfinished_numeric.any():
        raise ValueError(f"Unexpected remaining numeric missing values: {unfinished_numeric[unfinished_numeric.gt(0)].to_dict()}")
    return result

def add_activity_features(frame):
    result = frame.copy()

    result["purchase_rhythm_ratio"] = (
        result["days_since_previous_purchase"]
        .div(
            result["prior_mean_gap_days"].where(
                result["prior_mean_gap_days"].gt(0)
            )
        )
        .fillna(0.0)
    )

    result["recent_annual_share"] = (
        result["purchase_count_90d"]
        .div(
            result["purchase_count_365d"].where(
                result["purchase_count_365d"].gt(0)
            )
        )
        .fillna(0.0)
    )

    new_features = [
        "purchase_rhythm_ratio",
        "recent_annual_share"
    ]

    assert np.isfinite(result[new_features].to_numpy()).all()
    assert result["purchase_rhythm_ratio"].ge(0).all()
    assert result["recent_annual_share"].between(0, 1).all()

    return result

excluded_columns = [
    TARGET,
    "ID",
    "customer_id",
    "purchase_date",
    "customer_type",
    "company_name",
    "address",
    "street",
    "postal_code",
    "postal_area",
    "city",
    "municipality"
]

def prepare_matrices(fitting_rows, other_rows):
    features = [c for c in fitting_rows.columns if c not in excluded_columns]
    cats = fitting_rows[features].select_dtypes(include=["object", "string", "category"]).columns.tolist()
    if "customer_since_year" not in cats:
        cats.append("customer_since_year")
    nums = [c for c in features if c not in cats]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    scaler = RobustScaler()
    cat_fit = encoder.fit_transform(fitting_rows[cats].astype(str))
    cat_val = encoder.transform(other_rows[cats].astype(str))
    num_fit = scaler.fit_transform(fitting_rows[nums])
    num_val = scaler.transform(other_rows[nums])
    names = encoder.get_feature_names_out(cats).tolist() + nums
    fitting_matrix = pd.DataFrame(np.hstack([cat_fit, num_fit]), index=fitting_rows.index, columns=names)
    other_matrix = pd.DataFrame(np.hstack([cat_val, num_val]), index=other_rows.index, columns=names)
    return fitting_matrix, other_matrix, encoder, scaler

def safe_ratio(numerator, denominator):
    return numerator.div(denominator.where(denominator.gt(0))).fillna(0.0)


def add_extended_features(frame):
    x = frame.copy()
    count = x["prior_purchase_count"]
    value = x["Total a Pagar"]
    historical = x["prior_mean_purchase_value"]
    # Group A: current transaction
    x["fe_discount_ratio"] = safe_ratio(x["Total Desc_ Linha"] + x["Total Desc_ Global"], x["Total Bruto"])
    x["fe_has_line_discount"] = x["Total Desc_ Linha"].gt(0).astype(int)
    x["fe_log_current_value"] = np.log1p(value.clip(lower=0))
    x["fe_value_per_detail"] = safe_ratio(value, x["N_ Detalhes"])
    x["fe_cost_share"] = safe_ratio(x["Custo"], x["Total Liquido"])
    # Group B: historical behavior
    x["fe_lifetime_purchase_frequency"] = safe_ratio(365.25 * count, x["customer_tenure_days"])
    valid = count.gt(0) & historical.gt(0) & x["prior_mean_purchase_value_missing_unavailable"].eq(0)
    x["fe_current_vs_history_log"] = (np.log1p(value.clip(lower=0)) - np.log1p(historical.clip(lower=0))).where(valid, 0.0)
    x["fe_history_value_comparable"] = valid.astype(int)
    x["fe_value_variability"] = safe_ratio(x["prior_std_purchase_value"], historical).where(count.ge(2) & valid, 0.0)
    x["fe_gap_variability"] = safe_ratio(x["prior_std_gap_days"], x["prior_mean_gap_days"]).where(count.ge(3) & x["prior_mean_gap_days_missing_unavailable"].eq(0), 0.0)
    # Group C: recent activity, expressed per 30-day window
    x["fe_purchase_acceleration"] = x["purchase_count_30d"] - (x["purchase_count_90d"] - x["purchase_count_30d"]) / 2
    x["fe_spending_acceleration"] = x["spend_30d"] - (x["spend_90d"] - x["spend_30d"]) / 2
    x["fe_average_recent_purchase_value"] = safe_ratio(x["spend_90d"], x["purchase_count_90d"])
    # Cyclical calendar encoding
    for name, pos, period in [("month", x.purchase_date.dt.month-1, 12), ("weekday", x.purchase_date.dt.dayofweek, 7)]:
        x[f"fe_{name}_sin"] = np.sin(2*np.pi*pos/period)
        x[f"fe_{name}_cos"] = np.cos(2*np.pi*pos/period)
    assert np.isfinite(x.filter(regex="^fe_").to_numpy()).all()
    return x

def prepare_representation(fit, val, extended):
    y_fit, y_val = fit[TARGET].astype(int).copy(), val[TARGET].astype(int).copy()
    fit, val = clean_known_anomalies(fit), clean_known_anomalies(val)
    medians = fit_unavailable_medians(fit)
    fit = add_activity_features(finish_missing_values(fit, medians))
    val = add_activity_features(finish_missing_values(val, medians))
    if extended:
        fit, val = add_extended_features(fit), add_extended_features(val)
    X, V, _, _ = prepare_matrices(fit, val)
    assert X.columns.equals(V.columns) and X.index.equals(y_fit.index) and V.index.equals(y_val.index)
    assert np.isfinite(X.to_numpy()).all() and np.isfinite(V.to_numpy()).all()
    return X, V, y_fit, y_val
