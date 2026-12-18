import sys, warnings, time, json
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import os; os.chdir(Path(__file__).resolve().parents[1]); os.makedirs("data/processed", exist_ok=True)
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from functions_group16 import *
from functions_group16 import clean_train, clean_raw, temporal_split, features_and_target, rows_in_90_days, make_pipeline, NUMERIC, CATEGORICAL, FEATURES

train_raw, test_raw, sample = load_data()
train_clean = clean_train(train_raw)
test_clean = clean_raw(test_raw)
dev, holdout, hs = temporal_split(train_clean)
X_dev, y_dev = features_and_target(dev)
X_ho, y_ho = features_and_target(holdout)
X_all, y_all = train_clean[FEATURES + ["random_noise"]], train_clean[TARGET].astype(int)
X_test = test_clean[FEATURES + ["random_noise"]]
TSCV = TimeSeriesSplit(n_splits=4, gap=rows_in_90_days(dev["purchase_date"]))
TH = np.round(np.arange(0.20, 0.81, 0.01), 2)

def decay_weights(dates, half_life_years):
    if half_life_years is None: return None
    age = (dates.max() - dates).dt.days / 365.25
    return (0.5 ** (age / half_life_years)).values

def fit(pipe, X, y, dates, hl):
    w = decay_weights(dates, hl)
    return clone(pipe).fit(X, y, **({"model__sample_weight": w} if w is not None else {}))

def run(name, pipe, hl=None, fit_test=True):
    t = time.time()
    oof = pd.Series(np.nan, index=y_dev.index); f05, aucs = [], []
    for tr, va in TSCV.split(X_dev):
        m = fit(pipe, X_dev.iloc[tr], y_dev.iloc[tr], dev.purchase_date.iloc[tr], hl)
        p = m.predict_proba(X_dev.iloc[va])[:, 1]; oof.iloc[va] = p
        f05.append(f1_score(y_dev.iloc[va], p >= .5)); aucs.append(roc_auc_score(y_dev.iloc[va], p))
    s = oof.notna(); f1t = [f1_score(y_dev[s], oof[s] >= t) for t in TH]; bt = TH[int(np.argmax(f1t))]
    m = fit(pipe, X_dev, y_dev, dev.purchase_date, hl); ph = m.predict_proba(X_ho)[:, 1]
    # threshold matched to the OOF predicted positive rate (rank-based)
    row = dict(name=name, cv_f1_05=np.mean(f05), cv_auc=np.mean(aucs), cv_thr=bt, cv_f1_thr=max(f1t),
               ho_auc=roc_auc_score(y_ho, ph), ho_f1_05=f1_score(y_ho, ph >= .5), ho_f1_thr=f1_score(y_ho, ph >= bt),
               ho_prec=precision_score(y_ho, ph >= bt), ho_rec=recall_score(y_ho, ph >= bt), ho_pos=(ph >= bt).mean(),
               ho_f1_best=max(f1_score(y_ho, ph >= t) for t in TH))
    pt = None
    if fit_test:
        mf = fit(pipe, X_all, y_all, train_clean.purchase_date, hl); pt = mf.predict_proba(X_test)[:, 1]
        row["test_pos"] = (pt >= bt).mean()
    row["sec"] = round(time.time() - t, 1)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row, oof, ph, pt
