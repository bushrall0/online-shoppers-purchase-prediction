# Predicting Online Shoppers' Purchasing Intention (C3)

Binary classification: does a web session end in a purchase (`Revenue` = 1)?
Dataset: UCI Online Shoppers Purchasing Intention (ID 468), 12,330 sessions, 17 features, about 15% purchases.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook   # open the notebooks in order, run each top to bottom
```
The data downloads automatically through `ucimlrepo` (see `data/README.md`). Seed is 42 everywhere.

## Folder structure
```
data/          download note (data is fetched by src/common.py)
notebooks/     01_eda_preprocessing, 02_models, 03_ensembles_evaluation, 04_extension
src/           common.py (shared split, folds, preprocessing, metrics), evaluate.py
results/       CSV outputs (cv_core, cv_ensembles, tuning, test_metrics, extension_pca)
models/        final_model.joblib (pipeline + threshold)
report/        final PDF and figures/
```

## Fixed decisions
| # | Topic | Decision |
|---|---|---|
| 1 | Target | Revenue: 1 = purchase, 0 = no purchase |
| 2 | Primary metric | F1 of class 1 (purchase); used for every comparison, tuning and the final choice |
| 3 | Secondary metrics | ROC-AUC, PR-AUC (average precision), precision, recall; reported, never used to choose |
| 4 | Seed | SEED = 42 on every split, fold, model and search |
| 5 | Duplicates | Drop exact duplicate rows before the split |
| 6 | Split | 80/20, stratified on Revenue, made once inside get_split() |
| 7 | Categorical encoding | One-hot for Month, VisitorType, OperatingSystems, Browser, Region, TrafficType; Weekend as 0/1 |
| 8 | Numeric scaling | log1p then StandardScaler for the six count/duration columns and PageValues; StandardScaler for BounceRates, ExitRates, SpecialDay, Weekend |
| 9 | Validation | StratifiedKFold(5, shuffle=True, random_state=42), return_train_score=True |
| 10 | Imbalance | class_weight='balanced' for LR, DT, RF and HistGradientBoosting; KNN has no weights; no SMOTE |
| 11 | Core models | Dummy (most frequent), Logistic Regression, Decision Tree, KNN |
| 12 | Ensembles | Random Forest, HistGradientBoosting |
| 13 | Selection rule | The 2 models with the highest mean CV F1 are tuned; the higher tuned CV F1 is final; a tie goes to the simpler model |
| 14 | Tuning | GridSearchCV for LR, DT, KNN; RandomizedSearchCV(n_iter=20) for RF, HGB; scoring='f1', same CV, training data only |
| 15 | Decision threshold | Chosen on cross-validated probabilities of the final model (0.10–0.90, step 0.01, max F1); saved with the model |
| 16 | PageValues | Final model keeps it; CV F1 without it is also reported |
| 17 | Extension | PCA: explained-variance plot, 2-D scatter, LR on components covering 95% variance vs plain LR (CV F1) |
| 18 | Tools | GitHub, Python 3, scikit-learn ≥ 1.2, ucimlrepo, Colab or Jupyter |

## Main results
_Filled in by Student 2 in T12 after the test evaluation (H4)._

| Model | CV F1 (mean ± std) | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|
| Random Forest (tuned, threshold 0.53) | 0.685 ± 0.013 | 0.673 | 0.925 | 0.727 |

## Team
| Student # | Name | Role | 
|---|---|---|
| Student 1 | Sumaya | Data lead: EDA, cleaning, split, preprocessing, shared code |
| Student 2 | Bushra | Modelling lead (core): baseline, LR, DT, KNN, learning curves |
| Student 3 | Danah | Modelling lead (ensembles): RF, gradient boosting, tuning, final model |
| Student 4 | Roda | Evaluation lead and coordinator: test evaluation, error analysis, PCA extension, repo, report |

See `contribution_log.md` for who did what and when.
Work was shared through files before the repository was created; see contribution_log.md for who did what.
