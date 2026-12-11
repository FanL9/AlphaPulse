"""Validation and evaluation of candidate factors (pure code, no LLM).

Every candidate goes through the same gates, cheapest first:

1. syntax      the formula parses in the factor language (dsl.py)
2. originality subtree similarity to the factor library, accepted factors and earlier candidates
   (1 and 2 need no data: precheck() runs them so the agent can repair a draft before evaluation)
3. coverage    the factor is defined on enough development-period rows
4. redundancy  mean daily cross-sectional |Spearman| with every existing factor
5. stability   validation Rank IC has the same sign in at least 4 of the 5 CV folds
6. increment   adding the factor to the fixed judge raises its 5-fold mean Rank IC above
               max(0, 95th percentile of random factors' gains) and improves it in at least 3 of
               the 5 folds. Versions 1-4: the benchmark LightGBM on the 24 factors, averaged over
               five seeds and positive for at least 4 of them. Version 5: the served ridge on the
               32 enhanced factors (deterministic).

The evaluator only loads data up to 2023-12-31 (the development period), so neither
the agent nor this code can see the final test set.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge

from . import config as C
from . import dsl
from .features import build_fields, cs_standardize

# Price factors of the benchmark written in the factor language. They define what
# "already known" means for the originality check and serve as prompt examples.
LIBRARY = {
    "ret_1d": "close / delay(close, 1) - 1",
    "ret_5d": "close / delay(close, 5) - 1",
    "ret_20d": "close / delay(close, 20) - 1",
    "ret_60d": "close / delay(close, 60) - 1",
    "ret_120d": "close / delay(close, 120) - 1",
    "mom_12_1": "delay(close, 21) / delay(close, 252) - 1",
    "vol_20d": "ts_std(returns, 20)",
    "vol_60d": "ts_std(returns, 60)",
    "vol_ratio": "ts_std(returns, 20) / ts_std(returns, 60)",
    "beta_60d": "ts_cov(returns, mkt_ret, 60) / (ts_std(mkt_ret, 60) * ts_std(mkt_ret, 60))",
    "hl_range_20d": "ts_mean((high - low) / close, 20)",
    "dist_52w_high": "close / ts_max(close, 250) - 1",
    "volume_ratio": "ts_mean(volume, 5) / ts_mean(volume, 60)",
    "log_dollar_vol": "log(ts_mean(close * volume, 20))",
    **{f: f for f in dsl.FILING_FIELDS},          # filing factors of the benchmark used as they are
}

# Version 5: the fundamental factors of the factor library (research/factor_library/library.py), written in the
# factor language. They count as known factors (originality and redundancy gates), so the agent has to go beyond
# them; adding them to the model was tested by the Model Selection Agent v2 and did not help out of sample.
FUNDAMENTAL_LIBRARY = {
    "f_size": "log(mcap)",
    "f_earnings_yield": "net_income / mcap",
    "f_book_to_market": "equity / mcap",
    "f_sales_yield": "revenue / mcap",
    "f_cash_flow_yield": "cfo / mcap",
    "f_free_cash_flow_yield": "(cfo - capex) / mcap",
    "f_shareholder_yield": "(dividends + buybacks) / mcap",
    "f_rd_to_market": "rd / mcap",
    "f_roe": "net_income / equity",
    "f_roa": "net_income / assets",
    "f_cash_roa": "cfo / assets",
    "f_accruals": "(net_income - cfo) / assets",
    "f_asset_growth": "assets / delay(assets, 252) - 1",
    "f_sales_growth": "revenue / delay(revenue, 252) - 1",
    "f_earnings_change": "(net_income_q - net_income_q_lag4) / mcap",
    "f_leverage": "(assets - equity) / assets",
    "f_cash_to_assets": "cash / assets",
    "f_net_share_issuance": "log(shares / delay(shares, 252))",
}
ACTIVE_FIELDS = dsl.ALL_FIELDS if C.V5 else dsl.FIELDS     # fields offered to the LLM and to random formulas


# ----------------------------------------------------------------------------- helpers

def row_spearman(a: pd.DataFrame, b: pd.DataFrame, min_count: int = 20) -> pd.Series:
    """Daily cross-sectional Spearman correlation between two aligned (date x ticker) matrices."""
    m = a.notna() & b.notna()
    ra = a.where(m).rank(axis=1)
    rb = b.where(m).rank(axis=1)
    ra = ra.sub(ra.mean(axis=1), axis=0)
    rb = rb.sub(rb.mean(axis=1), axis=0)
    num = (ra * rb).sum(axis=1)
    den = np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))
    out = num / den.where(den > 0)
    return out.where(m.sum(axis=1) >= min_count)


@dataclass
class Candidate:
    name: str
    formula: str
    hypothesis: str = ""
    source: str = "agent"                 # "agent" or "random"
    status: str = "pending"               # "accepted" / "rejected"
    stage: str = ""                       # gate where it stopped
    reason: str = ""
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("name", "formula", "hypothesis", "source", "status", "stage",
                                               "reason", "metrics")}


# ----------------------------------------------------------------------------- evaluator
class FactorEvaluator:
    def __init__(self, verbose: bool = True):
        t0 = time.time()
        meta = json.loads(pq.read_schema(C.DATASET).metadata[b"swe402_splits"])
        self.folds = meta["cv_folds"]
        df = pd.read_parquet(C.DATASET)
        df = df[df.period == "development"].reset_index(drop=True)            # never load test rows
        df["date"] = df.date.astype("datetime64[ns]")
        self.dev_end = df.date.max()
        self.z_cols = [c for c in df.columns if c.startswith("z_")]
        self.tickers = sorted(df.ticker.unique())

        # wide fields from the raw snapshot, cut at the end of the development period
        px = pd.read_parquet(C.RAW / "prices_tiingo.parquet")
        fundamentals = pd.read_parquet(C.RAW / "fundamentals_xbrl.parquet") if C.V5 else None
        self.fields = build_fields(px, df, self.tickers, end=self.dev_end, fundamentals=fundamentals)
        self.calendar = self.fields["close"].index

        # development rows located in the wide grid
        self.dev_dates = pd.DatetimeIndex(sorted(df.date.unique()))
        self.row_i = self.calendar.get_indexer(df.date)
        self.row_j = pd.Index(self.tickers).get_indexer(df.ticker)
        self.target_wide = df.pivot(index="date", columns="ticker", values="target_ret_5d").reindex(
            index=self.dev_dates, columns=self.tickers)
        self.base_z = {c[2:]: df.pivot(index="date", columns="ticker", values=c).reindex(
            index=self.dev_dates, columns=self.tickers) for c in self.z_cols}
        self.known = dict(LIBRARY)                # formulas of known factors (originality gate)
        self.definitions = {}                     # definitions of the judge's extra inputs (prompt)

        # judge inputs (identical construction to notebook section 9 and to research/model_selection)
        self.X_base = df[self.z_cols].fillna(0).to_numpy(np.float32)
        self.reference_z = {}
        if C.V5:
            v4 = {f"agent_{i + 1}": c["formula"] for i, c in enumerate(json.loads(C.V4_SET.read_text())["agent_set"])}
            extra = []
            for name, f in v4.items():
                z, col = self.compute(f)
                self.base_z[name] = z
                extra.append(np.nan_to_num(col, nan=0.0).astype(np.float32))
            self.X_base = np.column_stack([self.X_base] + extra)
            self.definitions.update(v4)
            self.known.update(v4)
            self.known.update(FUNDAMENTAL_LIBRARY)
            # the known fundamentals are reference factors of the redundancy gate, not inputs of the judge
            self.reference_z = {name: self.compute(f)[0] for name, f in FUNDAMENTAL_LIBRARY.items()}
        y = df.target_ret_5d.to_numpy(np.float64)
        q = df.groupby("date").target_ret_5d.quantile([0.01, 0.99]).unstack()
        self.y_train = np.clip(y, q[0.01].reindex(df.date).to_numpy(), q[0.99].reindex(df.date).to_numpy())
        self.masks = [((df[f["column"]] == "train").fillna(False).to_numpy(bool),
                       (df[f["column"]] == "valid").fillna(False).to_numpy(bool)) for f in self.folds]
        self.valid_dates = [pd.DatetimeIndex(df.loc[va, "date"].unique()) for _, va in self.masks]
        self.df_keys = df[["date", "ticker"]]

        self.accepted: list[dict] = []            # {"name", "formula", "z": wide, "x": column}
        self.seen: list[str] = []                 # every formula evaluated so far (originality check)
        self._judge_cache: dict[tuple, np.ndarray] = {}
        self.null_threshold: float | None = None
        if verbose:
            print(f"Evaluator ready in {time.time() - t0:.0f}s: {len(df):,} development rows, "
                  f"{len(self.tickers)} stocks, data up to {self.dev_end.date()}")

    # ------------------------------------------------------------------ judge
    def _judge(self, extra: list[np.ndarray], key: tuple) -> np.ndarray:
        """Per-fold Rank IC of the judge, averaged over the seeds."""
        return self._judge_seeds(extra, key).mean(axis=0)

    def _judge_seeds(self, extra: list[np.ndarray], key: tuple) -> np.ndarray:
        """Rank IC of the judge for every seed (rows) and fold (columns)."""
        if key in self._judge_cache:
            return self._judge_cache[key]
        X = np.column_stack([self.X_base] + extra) if extra else self.X_base
        ics = np.zeros((len(C.JUDGE_SEEDS), len(self.masks)))
        for k, ((tr, va), vdates) in enumerate(zip(self.masks, self.valid_dates)):
            target = self.target_wide.reindex(vdates)
            for s, seed in enumerate(C.JUDGE_SEEDS):
                if C.JUDGE_MODEL == "ridge":
                    m = Ridge(**C.JUDGE_PARAMS)
                else:
                    m = lgb.LGBMRegressor(random_state=seed, n_jobs=16, deterministic=True, force_row_wise=True,
                                          verbose=-1, **C.JUDGE_PARAMS)
                m.fit(X[tr], self.y_train[tr])
                pred = pd.DataFrame({"date": self.df_keys.date.values[va],
                                     "ticker": self.df_keys.ticker.values[va],
                                     "p": m.predict(X[va])}).pivot(index="date", columns="ticker", values="p")
                ics[s, k] = row_spearman(pred.reindex(index=vdates, columns=self.tickers), target).mean()
        self._judge_cache[key] = ics
        return ics

    def judge_baseline(self, per_seed: bool = False) -> np.ndarray:
        """5-fold Rank IC of the judge with the current factor set (its base inputs + accepted)."""
        ics = self._judge_seeds([a["x"] for a in self.accepted], tuple(a["formula"] for a in self.accepted))
        return ics if per_seed else ics.mean(axis=0)

    # ------------------------------------------------------------------ factor values
    def compute(self, formula: str) -> tuple[pd.DataFrame, np.ndarray]:
        """Standardised factor as a wide matrix over development dates and as a column for the judge."""
        raw = dsl.evaluate(formula, self.fields)
        z = cs_standardize(raw)
        col = z.to_numpy()[self.row_i, self.row_j]
        return z.reindex(self.dev_dates), col

    def fold_ic(self, z: pd.DataFrame) -> tuple[np.ndarray, float]:
        """Mean validation Rank IC per fold and the t-statistic over non-overlapping validation days."""
        ic = row_spearman(z, self.target_wide)
        per_fold = np.array([ic.reindex(d).mean() for d in self.valid_dates])
        pooled = pd.concat([ic.reindex(d) for d in self.valid_dates]).dropna().iloc[::C.HORIZON]
        t = pooled.mean() / pooled.std() * np.sqrt(len(pooled)) if len(pooled) > 2 else np.nan
        return per_fold, float(t)

    def max_corr(self, z: pd.DataFrame) -> tuple[str, float]:
        sample = self.dev_dates[::5]
        best = ("", 0.0)
        others = {**self.base_z, **self.reference_z, **{a["name"]: a["z"] for a in self.accepted}}
        zs = z.reindex(sample)
        for name, w in others.items():
            c = abs(row_spearman(zs, w.reindex(sample)).mean())
            if c > best[1]:
                best = (name, float(c))
        return best

    def library_ic(self) -> dict[str, list[float]]:
        """Per-fold validation Rank IC of the judge's base factors (context for the agent's prompt)."""
        return {name: [round(float(x), 4) for x in self.fold_ic(w)[0]] for name, w in self.base_z.items()}

    def reference_ic(self) -> dict[str, list[float]]:
        """Per-fold validation Rank IC of the known reference factors that are not judge inputs (version 5)."""
        return {name: [round(float(x), 4) for x in self.fold_ic(w)[0]] for name, w in self.reference_z.items()}

    # ------------------------------------------------------------------ the gate sequence
    def precheck(self, formula: str, extra_refs: dict[str, str] | None = None):
        """Data-free gates 1-2. Returns (parsed or None, stage, reason, metrics); stage is "" when passed."""
        try:
            p = dsl.parse(formula)
        except dsl.FormulaError as e:
            return None, "syntax", str(e), {}
        m = {"n_nodes": p.n_nodes, "depth": p.depth}
        refs = {**self.known, **{a["name"]: a["formula"] for a in self.accepted},
                **{f"earlier candidate {i + 1}": f for i, f in enumerate(self.seen)}, **(extra_refs or {})}
        sims = {k: dsl.similarity(p, f) for k, f in refs.items()}
        top = max(sims, key=sims.get)
        m["max_similarity"] = round(sims[top], 3)
        if sims[top] > C.MAX_SIMILARITY:
            return p, "originality", f"structure is {sims[top]:.0%} the same as {top} ({refs[top]})", m
        return p, "", "", m

    def evaluate(self, cand: Candidate, run_judge: bool = True) -> Candidate:
        m = cand.metrics

        def stop(stage, reason):
            cand.status, cand.stage, cand.reason = "rejected", stage, reason
            return cand

        # 1-2. syntax and originality
        p, stage, reason, pm = self.precheck(cand.formula)
        m.update(pm)
        if p is not None:
            cand.formula = p.formula
            self.seen.append(p.formula)
        if stage:
            return stop(stage, reason)

        # 3. coverage
        try:
            z, col = self.compute(p.formula)
        except (dsl.FormulaError, ValueError, TypeError) as e:
            return stop("evaluation", f"could not be computed: {e}")
        coverage = float(np.isfinite(col).mean())
        m["coverage"] = round(coverage, 3)
        if coverage < C.MIN_COVERAGE:
            return stop("coverage", f"defined on only {coverage:.0%} of rows (minimum {C.MIN_COVERAGE:.0%})")

        # the validation IC is measured before the redundancy gate so that a redundant candidate's
        # feedback still says whether it predicts returns (the gates are applied in the same order)
        per_fold, t = self.fold_ic(z)
        m["fold_ic"] = [round(float(x), 4) for x in per_fold]
        m["mean_ic"], m["ic_t"] = round(float(np.nanmean(per_fold)), 4), round(t, 2)
        sign = np.sign(np.nanmean(per_fold))
        same = int((np.sign(per_fold) == sign).sum())
        m["sign_folds"] = same

        # 4. redundancy
        name, corr = self.max_corr(z)
        m["max_corr"], m["max_corr_with"] = round(corr, 3), name
        if corr > C.MAX_ABS_CORR:
            return stop("redundancy", f"mean |rank correlation| {corr:.2f} with existing factor {name}")

        # 5. stability of the validation IC
        years = [f["valid_start"][:4] for f in self.folds]
        if same < C.MIN_SIGN_FOLDS:
            flips = ", ".join(y for y, x in zip(years, per_fold) if np.sign(x) != sign)
            return stop("stability", f"IC sign is consistent in only {same}/5 folds (flips in {flips})")
        if abs(m["mean_ic"]) < C.MIN_ABS_IC:
            return stop("stability", f"mean validation |IC| {abs(m['mean_ic']):.4f} below {C.MIN_ABS_IC}")

        # 6. incremental value for the judge
        if not run_judge:
            cand.status, cand.stage = "passed_screen", "screen"
            return cand
        base_s = self.judge_baseline(per_seed=True)
        x = np.nan_to_num(col, nan=0.0).astype(np.float32)
        with_s = self._judge_seeds([a["x"] for a in self.accepted] + [x],
                                   tuple(a["formula"] for a in self.accepted) + (p.formula,))
        base, withc = base_s.mean(axis=0), with_s.mean(axis=0)
        gain = withc - base
        seed_gain = (with_s - base_s).mean(axis=1)          # 5-fold mean gain under each seed
        m["judge_gain_seeds"] = [round(float(g), 4) for g in seed_gain]
        m["judge_ic_before"], m["judge_ic_after"] = round(float(base.mean()), 4), round(float(withc.mean()), 4)
        m["judge_gain"] = round(float(gain.mean()), 4)
        m["judge_gain_folds"] = [round(float(g), 4) for g in gain]
        thr = self.null_threshold if self.null_threshold is not None else 0.0
        if gain.mean() <= thr:
            return stop("increment", f"judge Rank IC gain {gain.mean():+.4f} is not above the "
                                     f"threshold {thr:+.4f}")
        if (gain > 0).sum() < C.MIN_GAIN_FOLDS:
            return stop("increment", f"the judge improves in only {(gain > 0).sum()}/5 folds "
                                     f"(minimum {C.MIN_GAIN_FOLDS})")
        if (seed_gain > 0).sum() < C.MIN_GAIN_SEEDS:
            return stop("increment", f"the gain is positive for only {(seed_gain > 0).sum()}/{len(seed_gain)} "
                                     f"judge seeds (minimum {C.MIN_GAIN_SEEDS}), so it is within the judge's noise")
        cand.status, cand.stage = "accepted", "accepted"
        self.accepted.append({"name": cand.name, "formula": p.formula, "z": z, "x": x})
        return cand

    # ------------------------------------------------------------------ calibration
    def judge_gain(self, formula: str) -> float | None:
        """Judge gain of a formula without any gate (used to build the random null distribution)."""
        try:
            _, col = self.compute(formula)
        except (dsl.FormulaError, ValueError, TypeError):
            return None
        if np.isfinite(col).mean() < C.MIN_COVERAGE:
            return None
        x = np.nan_to_num(col, nan=0.0).astype(np.float32)
        withc = self._judge([x], ("__null__", formula))
        return float((withc - self.judge_baseline()).mean())
