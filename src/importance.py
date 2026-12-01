"""Feature importance tools for Experiment 2: SHAP, permutation importance, remove-and-retrain."""
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score


def owner_of_columns(pre, numeric_cols):
    """For every one-hot column of a fitted preprocessor, the index of its original column."""
    owner = list(range(len(numeric_cols)))
    for j, cats in enumerate(pre.named_transformers_["cat"].categories_):
        owner += [len(numeric_cols) + j] * len(cats)
    return np.array(owner)


def grouped_mean_abs(S, owner, names):
    """Add up the SHAP values of the 0/1 columns of each original column,
    then take the mean absolute value over the rows."""
    G = np.zeros((S.shape[0], len(names)))
    for j in range(S.shape[1]):
        G[:, owner[j]] += S[:, j]
    return pd.Series(np.abs(G).mean(axis=0), index=names)


def shap_importance(name, model, X_train, X_rows, numeric_cols, categorical_cols):
    """Global SHAP importance (mean |SHAP|) per original column for one fitted model.
    LogReg and EBM: exact own explanation; trees: TreeExplainer."""
    if name == "EBM":
        return pd.Series(np.abs(model.eval_terms(X_rows)).mean(axis=0), index=model.term_names_)
    pre, clf = model.named_steps["prep"], model.named_steps["clf"]
    owner = owner_of_columns(pre, numeric_cols)
    names = numeric_cols + categorical_cols
    Z = pre.transform(X_rows)
    if name == "LogReg":
        Ztr = pre.transform(X_train.iloc[:2000])
        S = shap.LinearExplainer(clf, shap.maskers.Independent(Ztr, max_samples=2000)).shap_values(Z)
    else:
        S = shap.TreeExplainer(clf).shap_values(Z)
        S = S[..., 1] if (isinstance(S, np.ndarray) and S.ndim == 3) else (S[1] if isinstance(S, list) else S)
    return grouped_mean_abs(S, owner, names)


def perm_importance(model, X_rows, y_rows, seed, n_repeats=5):
    """Mean drop in AUROC when each original column is shuffled."""
    r = permutation_importance(model, X_rows, y_rows, scoring="roc_auc",
                               n_repeats=n_repeats, random_state=seed, n_jobs=-1)
    return pd.Series(r.importances_mean, index=X_rows.columns)


def shares(imp):
    """Importance as a share of the model's total (negative permutation values count as 0)."""
    v = imp.clip(lower=0)
    return v / v.sum()


def kendalls_w_rankings(R):
    """Kendall's W for m raters (rows) ranking p items (columns); R holds the ranks."""
    m, p = R.shape
    Rs = R.sum(axis=0)
    return 12 * ((Rs - Rs.mean()) ** 2).sum() / (m ** 2 * (p ** 3 - p))


def fit_auc(model, keep, Xtr, ytr, Xte, yte):
    """Retrain `model` on the columns in `keep` only and return the test AUROC."""
    model.fit(Xtr[keep], ytr)
    return roc_auc_score(yte, model.predict_proba(Xte[keep])[:, 1])
