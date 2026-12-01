"""Patient-wise repeated cross-validation and the 16 performance measures."""
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

from .config import N_FOLDS


def splits(X, y, groups, repeat):
    """The 5 (train, test) index pairs of one repeat. Same seed rule as the notebook:
    random_state = repeat number. No patient is ever in both train and test."""
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=repeat)
    return list(cv.split(X, y, groups))


def fold_measures(y_true, p, thr):
    """AUROC, AUPRC, PPV, TPR, F1 (macro, micro, weighted) and Brier for one fold.
    thr = decision threshold for PPV/TPR/F1 (the training prevalence)."""
    y_true = np.asarray(y_true)
    Y = np.column_stack([1 - y_true, y_true])
    P = np.column_stack([1 - p, p])
    pred = (p >= thr).astype(int)
    out = {}
    for avg in ["macro", "micro", "weighted"]:
        out["auroc_" + avg] = roc_auc_score(Y, P, average=avg)
        out["auprc_" + avg] = average_precision_score(Y, P, average=avg)
        pr, rc, f1, _ = precision_recall_fscore_support(y_true, pred, average=avg, zero_division=0)
        out["ppv_" + avg], out["tpr_" + avg], out["f1_" + avg] = pr, rc, f1
    out["brier"] = brier_score_loss(y_true, p)
    return out
