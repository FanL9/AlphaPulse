"""Settings of the Factor Research Agent (paths, acceptance gates, run budget)."""
from pathlib import Path
import os

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DATASET = PROCESSED / "model_dataset.parquet"
OUT_DIR = PROCESSED / "factor_agent"          # frozen results of the research runs

SEED = 42
HORIZON = 5
AGENT_VERSION = os.getenv("FACTOR_AGENT_VERSION", "v5")
                             # v1: plain loop; v2: repair loop, planning, mutation/crossover, FSA;
                             # v3: v2 plus the seed-robustness condition of the increment gate;
                             # v4: v3 plus derived price fields and point-in-time SEC filing fields;
                             # v5: v4 plus point-in-time SEC XBRL fundamental fields, mining on top of the
                             #     model in production: the judge is the served ridge on the 32 enhanced factors
                             #     (24 benchmark + the 8-factor set of run v4), and the known fundamental factors
                             #     of the factor library count as existing factors
assert AGENT_VERSION in ("v4", "v5"), "only versions 4 and 5 can be run with this code"
V5 = AGENT_VERSION == "v5"
RUN_DIR = OUT_DIR / "v5" if V5 else OUT_DIR   # outputs of this version's runs (v4 files stay where they are)
V4_SET = OUT_DIR / "pool_test.json"           # the frozen 8-factor set of run v4 (enhanced feature set)

# --- acceptance gates (applied in this order; all use the 5 CV folds, never the test set)
MIN_COVERAGE = 0.90          # share of development-period rows where the factor is defined
MAX_SIMILARITY = 0.80        # subtree similarity to the library, accepted factors and earlier candidates
MAX_ABS_CORR = 0.70          # mean daily cross-sectional |Spearman| with any existing factor
MIN_SIGN_FOLDS = 4           # validation IC must have the same sign in at least 4 of 5 folds
MIN_ABS_IC = 0.005           # mean validation |IC| over the 5 folds
# the minimum gain of the judge's 5-fold mean Rank IC is calibrated on random formulas: the larger of 0 and
# the 95th percentile of the gains of random factors (stored in OUT_DIR/null_distribution.json)
NULL_QUANTILE = 0.95
MIN_GAIN_FOLDS = 3           # the judge must also improve in at least 3 of the 5 folds

# --- the judge (fixed, never re-tuned here)
if V5:
    # the served final model (research/model_selection, selection.json): ridge with alpha 1000 on the 32
    # enhanced factors. It is deterministic, so there is no seed noise and a single "seed".
    JUDGE_MODEL, JUDGE_BASE = "ridge", "enhanced"
    JUDGE_PARAMS = dict(alpha=1000.0)
    JUDGE_SEEDS = (0,)
    MIN_GAIN_SEEDS = 1
else:
    # the tuned benchmark LightGBM from notebook section 10.3 on the 24 benchmark factors.
    # Row and column subsampling make one fit noisy: the 5-fold mean Rank IC of the same model moves by about
    # 0.0013 (std) across random seeds, as much as the gains being measured. The judge therefore averages
    # its per-fold IC over several seeds (same parameters); the seed-42 member equals the notebook model.
    JUDGE_MODEL, JUDGE_BASE = "lgbm", "benchmark"
    JUDGE_PARAMS = dict(num_leaves=3, min_child_samples=1000, n_estimators=150, reg_lambda=0,
                        learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8)
    JUDGE_SEEDS = (42, 43, 44, 45, 46)
    MIN_GAIN_SEEDS = 4       # the 5-fold gain must be positive for at least 4 of the 5 judge seeds,
                             # so that a gain within the judge's own seed noise is not accepted

# --- run budget of the LLM loop
MAX_ROUNDS = int(os.getenv("FACTOR_AGENT_MAX_ROUNDS", 20))
FORMULAS_PER_ROUND = int(os.getenv("FACTOR_AGENT_FORMULAS_PER_ROUND", 4))
TARGET_ACCEPTED = int(os.getenv("FACTOR_AGENT_TARGET_ACCEPTED", 5))
MAX_TOKENS = int(os.getenv("FACTOR_AGENT_MAX_TOKENS", 1_500_000))
MAX_REPAIRS = 2              # times a draft failing the data-free checks is sent back to the LLM to fix
PLAN_SIZE = 8                # research directions per planning step (diversified initialisation)
FSA_TOP_K, FSA_MIN_COUNT = 5, 4   # frequent subtree avoidance: the most common root genes become off-limits
