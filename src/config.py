"""Paths and constants shared by all experiments."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # the repository folder
DATA = ROOT / "data" / "diabetic_data.csv"
RESULTS = ROOT / "results"
EXP1 = RESULTS / "experiment1"
EXP2 = RESULTS / "experiment2"
EXP3 = RESULTS / "experiment3"

MODELS = ["LogReg", "EBM", "GradBoost", "RandomForest"]
COLORS = {"LogReg": "#2a78d6", "EBM": "#1baf7a", "GradBoost": "#eb6834", "RandomForest": "#eda100"}
N_REPEATS, N_FOLDS = 20, 5
