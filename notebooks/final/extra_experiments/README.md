# Extra experiments (not in the clean notebook)

Code for the separate submission form: experiments that informed the final choice but are not part of the delivered notebook.
They reuse `functions_group16.py` and the same development rows, time-ordered folds (`TimeSeriesSplit(4, gap)`) and holdout as the notebook.

Run from this folder with the `ml-project-g16` environment:

```
python grid.py            # ~55 settings: LR, RF, Extra Trees, GB, HistGB, AdaBoost, SVC, MLP, KNN, recency weights, soft voting
python robust.py          # 9 finalists: dev CV + holdout + 5 time-ordered folds on all clean rows, RF seed check
python make_submissions.py  # Kaggle files V11-V15 (results/submissions/candidates/)
```

Columns of `results/*.csv`:
- `cv_f1_05`, `cv_auc`: mean over the 4 folds at threshold 0.5.
- `cv_thr`, `cv_f1_thr`: threshold with the best F1 on the pooled out-of-fold probabilities, and that F1.
- `ho_*`: model fitted on the development rows, scored on the holdout with `cv_thr` (`ho_f1_best` is the best threshold on the holdout, for reference only).
- `cv5_all_*` (robust only): 5 time-ordered folds on all clean training rows with `cv_thr` fixed.

| Version | Setting | CV F1 | Holdout F1 | Kaggle public |
|---|---|---|---|---|
| V11 | LR C=0.01, log1p amounts | 0.7507 | 0.7728 | 0.77165 |
| V12 | RF min_samples_leaf=20, 1000 trees | 0.7444 | 0.7869 | 0.79802 |
| V13 | SVC C=1, log1p amounts | 0.7474 | 0.7851 | 0.79207 |
| V14 | Soft voting RF + ET + LR | 0.7488 | 0.7766 | 0.78865 |
| V15 | Stacking RF + LR + HGB | 0.7476 | 0.7849 | 0.79404 |

Main findings: all settings are within about 1 SEM in cross-validation (F1 0.735-0.751). The holdout ranking matched the Kaggle ranking of V11-V15, and the Random Forest family was the best on the holdout, on the two most recent folds and on Kaggle. Recency weights, `class_weight="balanced"`, fewer categories and boosting did not help.
