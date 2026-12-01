"""Load the Diabetes 130-US Hospitals data and build X, y and the patient groups.

Same steps as in the development notebook (cells 2-19):
target = readmitted within 30 days; drop encounters that ended in death or hospice;
drop 4 unusable columns; fill missing values; group the ICD-9 diagnosis codes.
"""
import numpy as np
import pandas as pd

from .config import DATA

NUMERIC_COLS = ["time_in_hospital", "num_lab_procedures", "num_procedures",
                "num_medications", "number_outpatient", "number_emergency",
                "number_inpatient", "number_diagnoses"]
ID_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
REMOVE_DISCHARGE = [11, 13, 14, 19, 20, 21]          # death or hospice
DROP_COLS = ["encounter_id", "weight", "examide", "citoglipton"]


def icd_group(code):
    """Map one ICD-9 code (as text) to one of 10 groups."""
    if code == "Unknown":
        return "Unknown"
    if code.startswith(("V", "E")):
        return "Other"
    n = int(float(code))
    if n == 250:
        return "Diabetes"
    if 390 <= n <= 459 or n == 785:
        return "Circulatory"
    if 460 <= n <= 519 or n == 786:
        return "Respiratory"
    if 520 <= n <= 579 or n == 787:
        return "Digestive"
    if 580 <= n <= 629 or n == 788:
        return "Genitourinary"
    if 710 <= n <= 739:
        return "Musculoskeletal"
    if 800 <= n <= 999:
        return "Injury"
    if 140 <= n <= 239:
        return "Neoplasms"
    return "Other"


def load_data(path=DATA):
    """Return X (44 feature columns), y (0/1 target), groups (patient id),
    numeric_cols and categorical_cols."""
    df = pd.read_csv(path).replace("?", np.nan)
    df["target"] = (df["readmitted"] == "<30").astype(int)
    df = df[~df["discharge_disposition_id"].isin(REMOVE_DISCHARGE)]
    df = df.drop(columns=DROP_COLS)
    for c in ["max_glu_serum", "A1Cresult"]:
        df[c] = df[c].fillna("NotTested")
    for c in ["race", "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3"]:
        df[c] = df[c].fillna("Unknown")
    for c in ["diag_1", "diag_2", "diag_3"]:
        df[c + "_group"] = df[c].apply(icd_group)
    df = df.drop(columns=["diag_1", "diag_2", "diag_3"])

    y = df["target"]
    groups = df["patient_nbr"]
    X = df.drop(columns=["target", "readmitted", "patient_nbr"])
    X[ID_COLS] = X[ID_COLS].astype(str)
    categorical_cols = [c for c in X.columns if c not in NUMERIC_COLS]
    return X, y, groups, list(NUMERIC_COLS), categorical_cols
