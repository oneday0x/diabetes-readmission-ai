"""The four models, exactly as configured in Experiments 1 and 2."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from interpret.glassbox import ExplainableBoostingClassifier


def preprocessor(numeric_cols, categorical_cols, sparse=False):
    """Scale numeric columns, one-hot encode categorical columns."""
    return ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=sparse), categorical_cols),
    ])


def make_models(columns, numeric_cols, categorical_cols, sparse_logreg=True):
    """Return a fresh dict of the 4 untrained models. `columns` = list(X.columns).

    sparse_logreg=True reproduces Experiment 1 (LogReg on a sparse one-hot matrix).
    sparse_logreg=False reproduces Experiment 2, where SHAP needs a dense matrix.
    The two give the same model up to the 4th decimal of AUROC (solver detail).
    """
    # EBM gets the columns in the same order as X, so the types must follow that order
    feature_types = ["continuous" if c in numeric_cols else "nominal" for c in columns]
    return {
        "LogReg": Pipeline([("prep", preprocessor(numeric_cols, categorical_cols, sparse=sparse_logreg)),
                            ("clf", LogisticRegression(max_iter=1000))]),
        "EBM": ExplainableBoostingClassifier(feature_types=feature_types, interactions=0, random_state=0),
        "GradBoost": Pipeline([("prep", preprocessor(numeric_cols, categorical_cols)),
                               ("clf", HistGradientBoostingClassifier(random_state=0))]),
        "RandomForest": Pipeline([("prep", preprocessor(numeric_cols, categorical_cols)),
                                  ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                                 n_jobs=-1, random_state=0))]),
    }
