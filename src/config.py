"""Paths and constants shared by all experiments."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # the repository folder
DATA = ROOT / "data" / "diabetic_data.csv"
RESULTS = ROOT / "results"
EXP1 = RESULTS / "experiment1"
EXP2 = RESULTS / "experiment2"
EXP3 = RESULTS / "experiment3"

MODELS = ["LogReg", "EBM", "GradBoost", "RandomForest"]
# Okabe-Ito colour-blind-safe palette (Okabe & Ito, 2008): one fixed colour per model in every figure
COLORS = {"LogReg": "#0072B2", "EBM": "#009E73", "GradBoost": "#D55E00", "RandomForest": "#E69F00"}
N_REPEATS, N_FOLDS = 20, 5
