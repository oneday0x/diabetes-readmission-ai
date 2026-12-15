# Interpretable Model versus Explained Black Box in Hospital Readmission Prediction

Advanced Topics in Artificial Intelligence, Wrocław University of Science and Technology (PWr). Solo course project, supervised by Prof. Maciej Huk.

## Research question

Is an inherently interpretable model good enough to predict 30-day hospital readmission, or do we need a black-box model plus post-hoc explanations? The project answers this in three experiments:

| Experiment | Question | Status |
|---|---|---|
| 1. Predictive performance | How much more accurate are the black boxes, and is the gap statistically reliable? | Done |
| 2. Feature importance | Do the models rely on the same features, and are the explanations correct? | Done |
| 3. Surrogate decision tree | Can a small, readable tree imitate a black box faithfully? | Done |

**Overall answer:** the black boxes are better in every repeat, but only by 0.004–0.011 AUROC; all four models rely on the same two features; and a tree small enough to read copies only about 69% of the black box's risk and stays below the interpretable EBM. On this task an interpretable model is the better choice.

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
- **Effect sizes:** raw mean difference with bootstrap 95% CI, Wilcoxon r = Z/√N and rank-biserial correlation (rank-based, so they fit the Wilcoxon test), Kendall's W, and eta squared and partial eta squared (with bootstrap 95% CIs). Cohen's d is kept in the CSV files for reference only: it assumes normal data and becomes very large when the variance between blocks is tiny.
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
- **Statistics:** mean share ± 95% CI over the 20 blocks; Spearman correlation and Kendall's W for agreement; Friedman ANOVA per top feature with eta squared, then Wilcoxon tests for every model pair (Holm correction) with Wilcoxon r and rank-biserial correlation; a paired Wilcoxon test of SHAP vs permutation stability.
- **Truth check (remove and retrain):** each model retrained without its top 2 or top 5 features, against 2 or 5 random features; Wilcoxon test with Holm correction.

Key results:

- All four models rely on the same two features: `number_inpatient` (earlier inpatient stays) and `discharge_disposition_id` (where the patient was discharged to).
- Under SHAP the four models rank the features almost identically: Kendall's W = 0.926 ± 0.004 (EBM vs GradBoost 0.945).
- SHAP rankings are very stable between blocks (0.97–0.99); permutation importance is stable only for the top features (0.56–0.67 overall).
- The models agree on the order but differ in how much weight they give each feature: 50 of 54 model pairs differ under SHAP (37 of 54 under permutation), all with a large Wilcoxon r (≥ 0.5). The model explains 56–93% of the variance of a feature's SHAP importance (eta squared).
- SHAP rankings are significantly more stable than permutation rankings for every model (20 of 20 blocks, Holm p = 7.6 × 10⁻⁶).
- Removing the top 2 features costs 0.055–0.063 AUROC; removing 2 random features costs about 0.0004, in 20 of 20 blocks for every model.

![Top 10 features by SHAP importance](results/experiment2/top10_SHAP.png)

## Experiment 3: surrogate decision tree

Can a small decision tree imitate a black box well enough to explain it?

- **Design:** the same 20 blocks as Experiment 2. For GradBoost and RandomForest, a regression tree of depth 1–6 or 8 is trained to reproduce the black box's predicted risk (a global surrogate). Baseline: a tree of the same depth trained directly on the true outcome.
- **Measures:** fidelity on the test visits (R² between tree and black-box risk, and share of visits given the same high-risk label) and the tree's own AUROC.
- **Statistics:** Friedman ANOVA and eta squared across depths; Wilcoxon tests (Holm correction) with Wilcoxon r for surrogate vs black box and surrogate vs direct tree.

Key results (mean ± 95% CI over the 20 blocks):

| Model | R² with black box | AUROC |
|---|---|---|
| GradBoost (black box) | – | 0.674 ± 0.002 |
| EBM (interpretable) | – | 0.667 ± 0.002 |
| Surrogate of GradBoost, depth 3 (readable) | 0.687 ± 0.012 | 0.639 ± 0.002 |
| Surrogate of GradBoost, depth 8 | 0.843 ± 0.011 | 0.660 ± 0.002 |

- A readable tree (depth 3) copies only about 69% of the black box's risk and loses 0.035 AUROC, five times the gap between GradBoost and EBM.
- Every surrogate is below its black box in 20 of 20 blocks, and even at depth 8 it stays below EBM.
- Learning from the black box helps only trees that are already too deep to read (depth ≥ 4).
- The readable tree splits on the same two features found in Experiment 2.

![Fidelity and AUROC of the surrogate trees against depth](results/experiment3/fidelity_vs_depth.png)

![Depth-3 surrogate tree of GradBoost](results/experiment3/surrogate_tree_depth3.png)

## Figures

All figures use the Okabe–Ito colour-blind-safe palette, with one fixed colour per model (set in `src/config.py`): LogReg blue, EBM bluish green, GradBoost vermillion, RandomForest orange. Every interval shown is a 95% confidence interval.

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
results/experiment2/          Experiment 2: feature importance, agreement, truth check, post-hoc tests
results/experiment3/          Experiment 3: surrogate trees, fidelity, statistics
results/results*.csv          early results used by the archived development notebook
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
python -m experiments.exp2_feature_importance all    # statistics, post-hoc tests and figures (seconds)
python -m experiments.exp3_surrogate run             # black boxes + surrogate trees (about 30 min, resumable)
python -m experiments.exp3_surrogate all             # statistics and figures (about 1 min)
```

4. Open `notebooks/01_exp1_performance.ipynb` and `notebooks/02_exp2_feature_importance.ipynb` to see the results of Experiments 1 and 2; Experiment 3 prints its tables and writes its figures to `results/experiment3/`.
5. Run the R checks from the repository root, for example: `Rscript scripts/effect_check.R`

## Status

All three experiments are done. The final paper is being written.