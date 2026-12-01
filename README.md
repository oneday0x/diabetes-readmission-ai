# Interpretable Model versus Explained Black Box in Hospital Readmission Prediction

Advanced Topics in Artificial Intelligence, Wrocław University of Science and Technology (PWr). Solo course project, supervised by Prof. Maciej Huk.

## Research question

Is an inherently interpretable model good enough to predict 30-day hospital readmission, or do we need a black-box model plus post-hoc explanations? How big is the performance gap, is it statistically reliable, and does it matter in practice?

## Dataset

[Diabetes 130-US Hospitals for years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI repository, id 296). The target is whether a patient was readmitted within 30 days.

The raw files are not stored in this repo. Download the dataset and place `diabetic_data.csv` and `IDS_mapping.csv` in the `data/` folder.

## Models

| Model | Type |
|---|---|
| Logistic Regression | interpretable (linear) |
| EBM (Explainable Boosting Machine) | interpretable (glass-box additive model) |
| HistGradientBoosting | black box |
| Random Forest | black box |

## Method (Experiment 1)

- **Patient-wise cross-validation:** 5-fold `StratifiedGroupKFold`, repeated 20 times with different shuffles. All encounters of one patient stay in the same fold, so no patient appears in both training and test data.
- **Blocks:** the 5 fold scores of one repeat are averaged, which gives 20 blocks per model.
- **Measures:** AUROC, AUPRC, PPV, TPR and F1 (macro, micro and weighted versions) and the Brier score, 16 in total. The decision threshold for PPV, TPR and F1 is the training prevalence.
- **Tests:** Friedman ANOVA (the rank-based, non-parametric version of repeated-measures ANOVA), then paired Wilcoxon signed-rank tests for every model pair.
- **Multiple-comparison corrections:** Holm, Hochberg, Hommel, Finner, Shaffer and Bergmann–Hommel were all implemented and compared.
- **Effect sizes:** raw mean difference with bootstrap 95% CI, paired Cohen's d, rank-biserial correlation, Kendall's W, and eta squared and partial eta squared (with bootstrap 95% CIs).
- **Confidence intervals:** (a) a plain t-interval over the 20 blocks, which only captures reshuffling noise, and (b) the Nadeau–Bengio corrected interval, which accounts for overlapping training sets and is much wider.
- **Verification:** the statistics were recomputed independently in R (`scripts/`).

## Main results (Experiment 1)

Mean ± standard deviation over the 20 blocks:

| Model | AUROC | Brier score (lower is better) |
|---|---|---|
| Logistic Regression | 0.6634 ± 0.0005 | 0.09683 ± 0.00003 |
| EBM | 0.6672 ± 0.0005 | 0.09666 ± 0.00002 |
| HistGradientBoosting | 0.6741 ± 0.0007 | 0.09569 ± 0.00005 |
| Random Forest | 0.6724 ± 0.0008 | 0.09641 ± 0.00003 |

![Violin plots of AUROC and AUPRC](results/experiment1/violin_auroc_auprc.png)

![Violin plots of F1 and Brier score](results/experiment1/violin_f1_brier.png)

![Calibration curves of the four models](results/experiment1/calibration_4models.png)

Key points:

- With 20 blocks the p-values are tiny, so statistical significance alone says little. The effect sizes matter: the best AUROC gap between the interpretable Logistic Regression and the best black box is about 0.011.
- Under the Nadeau–Bengio interval (half-width about ±0.005 for AUROC), HistGradientBoosting and Random Forest cannot be separated.
- All six correction methods give the same decisions on these tests.
- Eta squared and partial eta squared are between 0.90 and 0.999 for all 16 measures. This means the choice of model explains most of the variance compared with the reshuffling noise, so the ranking of the models is stable. It does not say that the gap is large in practice.
- Whether a difference of this size is clinically relevant is an open question. There is no agreed minimal clinically important difference for this task.


## Experiment 2: feature importance

Which features does each model rely on, do the interpretable models and the black boxes agree, and are the explanations correct?

- **Design:** 20 blocks (fold 0 of each of the 20 repeats from Experiment 1, the same patient-wise splits). Importance is measured per original column (44 features).
- **Methods:** SHAP (200 test rows per block; for LogReg and EBM it equals the model's own explanation) and permutation importance (AUROC drop, 5,000 test rows, 5 shuffles).
- **Statistics:** mean share ± 95% CI over the 20 blocks, Spearman correlation and Kendall's W for agreement, stability between blocks, Friedman ANOVA with Holm correction.
- **Truth check (remove and retrain):** each model retrained without its top 2 or top 5 features, against 2 or 5 random features; Wilcoxon test with Holm correction.

Key results:

- All four models rely on the same two features: `number_inpatient` (earlier inpatient stays) and `discharge_disposition_id` (where the patient was discharged to).
- Under SHAP the four models rank the features almost identically: Kendall's W = 0.926 ± 0.004 (EBM vs GradBoost 0.945).
- SHAP rankings are very stable between blocks (0.97–0.99); permutation importance is stable only for the top features (0.56–0.67 overall).
- The models agree on the order but differ in how much weight they give each feature (Friedman ANOVA significant for all top features).
- Removing the top 2 features costs 0.055–0.063 AUROC; removing 2 random features costs about 0.0004, in 20 of 20 blocks for every model.

![Top 3 features by SHAP, 20 blocks per model](results/experiment2/violin_top3_SHAP.png)

## Repository structure

```
README.md
pyproject.toml, poetry.lock   Python environment (Poetry)
data/                         raw dataset (not uploaded)
src/                          shared code: data, models, cross-validation, statistics, importance
experiments/                  one runnable script per experiment
notebooks/                    01_, 02_: read the results and show tables and figures
notebooks/archive/            00_full_development_log.ipynb: the original working notebook
scripts/                      R scripts that verify the Python statistics
results/experiment1/          Experiment 1: performance, statistics, figures
results/experiment2/          Experiment 2: feature importance, agreement, truth check
```

## How to reproduce

1. Install the Python environment: `poetry install`
2. Put `diabetic_data.csv` and `IDS_mapping.csv` in `data/`.
3. From the repository root, run each experiment:

```
python -m experiments.exp1_performance run        # 20 x 5 patient-wise CV (several hours)
python -m experiments.exp1_performance all        # statistics and figures (seconds)
python -m experiments.exp2_feature_importance run    # SHAP + permutation (about 3.5 h)
python -m experiments.exp2_feature_importance truth  # remove and retrain (about 1.5 h)
python -m experiments.exp2_feature_importance all    # statistics and figures (seconds)
```

4. Open `notebooks/01_exp1_performance.ipynb` and `notebooks/02_exp2_feature_importance.ipynb` to see the results.
5. Run the R checks from the repository root, for example: `Rscript scripts/effect_check.R`

## Status

Experiment 1 (predictive performance and statistics) and Experiment 2 (feature importance, agreement and truth check) are done. Next: Experiment 3 (surrogate decision tree explaining the black box).