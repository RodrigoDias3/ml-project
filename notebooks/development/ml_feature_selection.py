"""Shared fold-local feature selectors (Lecture 3).

The original L1 selection is preserved. No supervised selection is performed
for the variance-only reference. Never fit a selector on validation labels.
"""
from sklearn.feature_selection import VarianceThreshold, SelectFromModel
from sklearn.linear_model import LogisticRegression
from ml_preprocessing import prepare_representation
import numpy as np

def select_features(fitting_X, fitting_y, other_X):
    assert fitting_X.columns.equals(other_X.columns)
    assert fitting_X.index.equals(fitting_y.index)

    # Remove constant columns.
    variance_selector = VarianceThreshold(threshold=0.0)
    variance_selector.fit(fitting_X)

    nonconstant = fitting_X.columns[
        variance_selector.get_support()
    ]

    # Embedded selection using L1 regularisation.
    l1_selector = SelectFromModel(
        LogisticRegression(
            l1_ratio=1,
            solver="liblinear",
            C=0.1,
            max_iter=1000,
            random_state=42
        ),
        threshold=1e-8
    )

    l1_selector.fit(fitting_X[nonconstant], fitting_y)

    selected = nonconstant[
        l1_selector.get_support()
    ].tolist()

    if not selected:
        raise ValueError(
            "No features selected: review the selection settings."
        )

    return (
        fitting_X[selected].copy(),
        other_X[selected].copy(),
        variance_selector,
        l1_selector,
        selected
    )

def nonconstant_features(fitting_X):
    """Filter fitted on the training matrix only."""
    return fitting_X.columns[VarianceThreshold().fit(fitting_X).get_support()]

def prepare_fold(fitting, validation, selection="l1", extended=False):
    X_fit, X_val, y_fit, y_val = prepare_representation(fitting, validation, extended)
    if selection == "l1":
        X_fit, X_val, _, _, _ = select_features(X_fit, y_fit, X_val)
    elif selection == "variance":
        names = nonconstant_features(X_fit)
        X_fit, X_val = X_fit[names], X_val[names]
    else:
        raise ValueError(f"Unknown selection: {selection}")
    return X_fit, X_val, y_fit, y_val


def select_candidate_features(fitting_X, fitting_y, other_X, method, k=50):
    """Fit one candidate selector on training data and transform both sets.

    All methods share a constant-column filter; k is fixed in advance for
    the ranked selectors. The original L1 rule is unchanged.
    """
    from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
    from sklearn.ensemble import RandomForestClassifier
    from ml_preprocessing import SEED

    assert fitting_X.columns.equals(other_X.columns)
    assert fitting_X.index.equals(fitting_y.index)
    if method == "L1":
        X, V, _, _, names = select_features(fitting_X, fitting_y, other_X)
        return X, V, names

    names = nonconstant_features(fitting_X)
    X, V = fitting_X[names], other_X[names]
    k = min(k, X.shape[1])
    if method == "Variance only":
        return X.copy(), V.copy(), names.tolist()
    if method == "ANOVA":
        selector = SelectKBest(f_classif, k=k)
    elif method == "Mutual Information":
        # One-hot and binary columns are discrete even after numeric scaling.
        discrete = X.nunique().le(2).to_numpy()
        def score(X_array, y_array):
            return mutual_info_classif(X_array, y_array,
                                       discrete_features=discrete, random_state=SEED)
        selector = SelectKBest(score, k=k)
    elif method == "RFE":
        selector = RFE(LogisticRegression(C=1.0, solver="liblinear", max_iter=1000,
                                          random_state=SEED),
                       n_features_to_select=k, step=0.25)
    elif method == "Tree importance":
        # Embedded ranking by mean decrease in impurity, not validation importance.
        selector = SelectFromModel(RandomForestClassifier(n_estimators=200,
                                   min_samples_leaf=10, max_features="sqrt",
                                   random_state=SEED, n_jobs=2),
                                   threshold=-np.inf, max_features=k)
    else:
        raise ValueError(f"Unknown selector: {method}")
    selector.fit(X, fitting_y)
    selected = X.columns[selector.get_support()].tolist()
    assert len(selected) == k and len(set(selected)) == k
    return X[selected].copy(), V[selected].copy(), selected
