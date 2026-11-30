# Contribution log
One line after every task: date, task ID, name, what was done.

| Date | Task | Student | What |
|---|---|---|---|
| 2026-11-23 | T2 | Sumaiya | src/common.py written and checked (12,330 rows, 125 duplicates dropped, 12,205 left) → H1 |
| 2026-11-23 | T6 | Sumaiya  | Six EDA figures in report/figures/; Introduction, Data, Preprocessing, References drafted |
| 2026-11-24 | T1 | Roda | Repo, folders, README, requirements.txt, .gitignore, contribution log |
| 2026-11-24 | T3 | Roda | src/evaluate.py (metrics, confusion matrix, ROC, PR, error table), tested on synthetic data |
| 2026-11-24 | T7 | Roda | notebooks/04_extension.ipynb (PCA) written |
| 2026-11-24 | T4 | Bushra | Baseline and core models (Dummy, Logistic Regression, Decision Tree, KNN) with 5-fold CV; results saved to results/cv_core.csv |
| 2026-11-24 | T8 | Bushra | Training vs validation F1 table and learning curves (report/figures/learning_curves_core.png) |
| 2026-11-24 | T13 | Bushra | Report Section 5.1–5.4: validation protocol, core models, results, over-fitting diagnostics |
| 2026-11-26 | T5, T9 | Danah | Ensembles CV, selection, tuning, threshold (0.53), final_model.joblib, no-PageValues CV; report sections 5.5, 6.1–6.4 |
| 2026-11-26 | T10 (prep) | Roda | Part B (test evaluation + error analysis) added to notebooks/03_ensembles_evaluation.ipynb; S2 and S3 files merged |
| 2026-11-27 | T10 | Roda | One-time test evaluation (F1 0.673, ROC-AUC 0.925, PR-AUC 0.727), confusion matrix, ROC/PR curves, error analysis; results/test_metrics.csv |
| 2026-11-27 | T13 | Roda | Report sections 6.5–6.6, 7 Limitations and ethics, 8 Team contributions |
| 2026-11-27 | T7 | Roda | PCA extension run on the real data: 27 components for 95% variance; PCA + LogReg CV F1 0.648 vs 0.647; figures and results/extension_pca.csv |
| 2026-11-30 | T12 | Bushra | All four notebooks re-run top to bottom on a fresh kernel with scikit-learn 1.9.1 (as in requirements.txt); results match the report; README main results and model note added; models/*.joblib added to .gitignore (final model is 81 MB) |
| 2026-11-30 | T13 | Bushra | Report shortened to the 8–12 page limit; supplementary tables and figures moved to Appendices A and B; tables and figures renumbered |
| 2026-11-30 | T12 | Bushra | Fixed CV column of the test comparison: precision and recall now pooled out-of-fold at threshold 0.53 (0.665 / 0.710), same as F1; threshold.csv updated; notebook 03 re-run top to bottom |
| 2026-11-30 | T13 | Bushra | Report corrected after review: leakage wording, core-model settings, learning-curve interpretation, final-model selection rule, Table 6 values, F1 and generalisation wording, AP definition, RF gap 0.313 |
