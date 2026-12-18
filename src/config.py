"""Paths, constants and the random seed shared by every step."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
EXPECTED_DIR = ROOT / "expected"

SEED = 42
TEST_SIZE = 0.20
MAX_MISSING_SHARE = 0.30  # midterm rule (D3), still used for the midterm reference model

BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
SITE_FILES = {
    "Cleveland": "processed.cleveland.data",
    "Hungary": "processed.hungarian.data",
    "Switzerland": "processed.switzerland.data",
    "VA Long Beach": "processed.va.data",
}

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

# Clinically impossible zeros that stand for "not measured".
ZERO_MEANS_MISSING = ["chol", "trestbps"]

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BINARY = ["sex", "fbs", "exang"]
CATEGORICAL = ["cp", "restecg", "slope", "ca", "thal"]
FEATURES = NUMERIC + BINARY + CATEGORICAL
RECOVERED = ["slope", "ca", "thal"]  # the three variables the midterm had to drop

# Codebook (data/raw/heart-disease.names). Nominal variables become one-hot blocks
# in the completion matrix; ca is a count (0-3); binary variables are 0/1.
CODEBOOK = {
    "cp": [1, 2, 3, 4],        # typical angina, atypical angina, non-anginal pain, asymptomatic
    "restecg": [0, 1, 2],      # normal, ST-T abnormality, left ventricular hypertrophy
    "slope": [1, 2, 3],        # upsloping, flat, downsloping
    "thal": [3, 6, 7],         # normal, fixed defect, reversible defect
}
COUNT = {"ca": (0, 3)}         # number of major vessels coloured by fluoroscopy
CONTINUOUS = NUMERIC

# Low-rank matrix completion (D8)
RANK_GRID = [1, 2, 3, 4, 5, 6, 8, 10]
COMPLETION_MAX_ITER = 500
COMPLETION_TOL = 1e-6
PROJECTION_RIDGE = 0.1   # lambda in the ridge projection of a patient onto the frozen basis
RANK_MASK_SHARE = 0.10   # share of observed training values hidden per repeat
RANK_MASK_REPEATS = 5    # repeats used to choose the rank (seeds 0-4)
ASSESS_SEEDS = [100, 101, 102, 103, 104]  # separate masks for reporting reconstruction quality

# Models
LR_PARAMS = dict(C=1.0, max_iter=3000)
RF_PARAMS = dict(n_estimators=500, min_samples_leaf=3, random_state=SEED, n_jobs=-1)
CV_FOLDS = 5
N_BOOTSTRAP = 2000
