"""Settings of the Model Selection Agent: feature sets, experiment grids, the selection rule and the budget."""
from pathlib import Path
import os

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

PROCESSED = ROOT / "data" / "processed"
DATASET = PROCESSED / "model_dataset.parquet"
RAW_PRICES = ROOT / "data" / "raw" / "prices_tiingo.parquet"
AGENT_SET = PROCESSED / "factor_agent" / "pool_test.json"     # the frozen output of the Factor Research Agent
OUT_DIR = PROCESSED / "model_selection"                        # frozen results of the selection and the test
MODEL_DIR = ROOT / "models"                                    # the saved final model

SEED = 42

# --- feature sets: the 24 factors of Task 2a, and those plus the agent's frozen factor set
FEATURE_SETS = ("benchmark", "enhanced")

# --- model families and their grids. "base" grids are the ones of the benchmark (notebook section 10);
# "extended" grids continue a base grid beyond its edge and are only run when the agent asks for them.
FAMILIES = ("ridge", "lgbm", "mlp")
LGB_FIXED = dict(learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8)
LGB_SPACE = {"num_leaves": [3, 7, 15, 31, 63], "min_child_samples": [200, 1000, 3000],
             "n_estimators": [75, 150, 400], "reg_lambda": [0, 10]}
LGB_BASE_TRIALS = 12                     # random draws from LGB_SPACE with SEED, as in the notebook
GRIDS = {
    ("ridge", "base"): [{"alpha": a} for a in [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000]],
    ("ridge", "extended"): [{"alpha": a} for a in [3_000_000, 10_000_000, 30_000_000]],
    ("lgbm", "base"): None,              # drawn from LGB_SPACE (see experiments.lgb_base_trials)
    ("lgbm", "extended"): [{"num_leaves": nl, "min_child_samples": m, "n_estimators": n, "reg_lambda": 0}
                           for nl in (2, 3) for m in (1000, 3000, 6000) for n in (150, 300)],
    ("mlp", "base"): [{"hidden_layer_sizes": h, "alpha": a} for h in [(32,), (64, 32)]
                      for a in [0.01, 0.1, 1.0, 3.0, 10.0]],
    ("mlp", "extended"): [{"hidden_layer_sizes": h, "alpha": a} for h in [(32,), (64, 32)] for a in [30.0, 100.0]],
}
REQUIRED_GRID = "base"                   # every family's base grid must be run on both feature sets

# --- the fixed selection rule (code, never the LLM)
#  1. a candidate is the best setting of a family on a feature set (by mean 5-fold Rank IC), or the ensemble
#     (average of the three best family models) on a feature set;
#  2. the candidate with the highest mean Rank IC wins, unless a simpler candidate is tied with it: tied means
#     the mean of the per-fold Rank IC differences is smaller than its standard error ("one-standard-error"
#     rule, Hastie et al.), because 5 folds cannot separate smaller differences;
#  3. simpler = earlier in this order: model first, then the feature set.
MODEL_ORDER = ("ridge", "lgbm", "mlp", "ensemble")
FEATURE_ORDER = ("benchmark", "enhanced")

# --- run budget of the LLM scheduler
MAX_EXPERIMENTS = int(os.getenv("MODEL_AGENT_MAX_EXPERIMENTS", 12))
MAX_PER_ROUND = 3
MAX_ROUNDS = 8
