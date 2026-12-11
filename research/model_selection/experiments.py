"""Experiments of the Model Selection Agent (pure code, no LLM).

Uses the same data, inputs, training target, folds and metrics as the benchmark of
notebook section 9-10, so that the scores of the benchmark feature set reproduce the
notebook and the agent-enhanced feature set is compared on equal terms.
"""
from __future__ import annotations

import json
import time
from itertools import product

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from . import config as C

METRICS = ["rank_IC", "R2_oos", "RMSE", "MAE", "hit_rate", "long_short_bp"]


# ----------------------------------------------------------------------------- data
class Data:
    """All rows of the modelling table with the inputs of both feature sets (test rows are only used by the
    final test, which is a separate, guarded step)."""

    def __init__(self, verbose: bool = True):
        t0 = time.time()
        self.spec = json.loads(pq.read_schema(C.DATASET).metadata[b"swe402_splits"])
        df = pd.read_parquet(C.DATASET)
        df["date"] = df.date.astype("datetime64[ns]")
        self.df = df
        self.base_cols = [c for c in df.columns if c.startswith("z_")]
        self.agent = self._agent_factors()
        X_base = df[self.base_cols].fillna(0).to_numpy(np.float32)
        self.columns = {"benchmark": list(self.base_cols),
                        "enhanced": list(self.base_cols) + list(self.agent["names"])}
        self.X = {"benchmark": X_base,
                  "enhanced": np.column_stack([X_base, self.agent["values"].fillna(0).to_numpy(np.float32)])
                  if self.agent["names"] else X_base}
        self.y_raw = df.target_ret_5d.to_numpy(np.float64)
        q = df.groupby("date").target_ret_5d.quantile([0.01, 0.99]).unstack()
        self.y_train = np.clip(self.y_raw, q[0.01].reindex(df.date).to_numpy(), q[0.99].reindex(df.date).to_numpy())
        mask = lambda col, part: (df[col] == part).fillna(False).to_numpy(bool)
        self.cv = [(f["column"], mask(f["column"], "train"), mask(f["column"], "valid")) for f in self.spec["cv_folds"]]
        self.wf = [(f["column"], mask(f["column"], "train"), mask(f["column"], "test")) for f in self.spec["walk_forward"]]
        if verbose:
            print(f"Data ready in {time.time() - t0:.0f}s: {len(df):,} rows, feature sets "
                  + ", ".join(f"{k} ({len(v)})" for k, v in self.columns.items()))

    def _agent_factors(self) -> dict:
        """The agent's frozen factor set, computed with the factor language on every date (cached)."""
        if not C.AGENT_SET.exists():
            return {"names": [], "formulas": {}, "values": pd.DataFrame(index=self.df.index)}
        pool = json.loads(C.AGENT_SET.read_text())
        if not pool.get("accepted"):
            return {"names": [], "formulas": {}, "values": pd.DataFrame(index=self.df.index)}
        formulas = {f"agent_{i + 1}": c["formula"] for i, c in enumerate(pool["agent_set"])}
        cache = C.OUT_DIR / "agent_factor_values.parquet"
        if cache.exists():
            v = pd.read_parquet(cache)
            if list(v.columns[2:]) == list(formulas) and len(v) == len(self.df):
                return {"names": list(formulas), "formulas": formulas, "values": v[list(formulas)]}
        from research.factor_agent.features import build_fields, factor_columns
        fields = build_fields(pd.read_parquet(C.RAW_PRICES), self.df, sorted(self.df.ticker.unique()))
        values = factor_columns(formulas, fields, self.df[["date", "ticker"]])
        C.OUT_DIR.mkdir(parents=True, exist_ok=True)
        pd.concat([self.df[["date", "ticker"]], values], axis=1).to_parquet(cache, index=False)
        return {"names": list(formulas), "formulas": formulas, "values": values}


# ----------------------------------------------------------------------------- models
def lgb_base_trials() -> list[dict]:
    combos = list(product(*C.LGB_SPACE.values()))
    rng = np.random.default_rng(C.SEED)
    picks = rng.choice(len(combos), size=C.LGB_BASE_TRIALS, replace=False)
    return [{k: (int(v) if isinstance(v, (int, np.integer)) else v) for k, v in zip(C.LGB_SPACE, combos[i])}
            for i in picks]


def grid(family: str, name: str) -> list[dict]:
    g = C.GRIDS[(family, name)]
    return lgb_base_trials() if g is None else [dict(p) for p in g]


def make_model(family: str, params: dict):
    if family == "ridge":
        return Ridge(**params)
    if family == "lgbm":
        return lgb.LGBMRegressor(random_state=C.SEED, n_jobs=16, deterministic=True, force_row_wise=True,
                                 verbose=-1, **C.LGB_FIXED, **params)
    if family == "mlp":
        p = dict(params)
        p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
        return MLPRegressor(batch_size=2048, learning_rate_init=1e-3, max_iter=30, early_stopping=True,
                            validation_fraction=0.1, n_iter_no_change=4, random_state=C.SEED, **p)
    raise ValueError(family)


def fit_predict(data: Data, family: str, params: dict, feature_set: str, train: np.ndarray,
                predict: np.ndarray) -> np.ndarray:
    X = data.X[feature_set]
    return make_model(family, params).fit(X[train], data.y_train[train]).predict(X[predict])


# ----------------------------------------------------------------------------- metrics (as notebook section 9)
def daily_rank_ic(d: pd.DataFrame) -> pd.Series:
    r = d.groupby("date")[["pred", "y"]].rank()
    r["date"] = d.date.values
    r[["dp", "dy"]] = r[["pred", "y"]] - r.groupby("date")[["pred", "y"]].transform("mean").values
    g = r.assign(c=r.dp * r.dy, vp=r.dp ** 2, vy=r.dy ** 2).groupby("date")[["c", "vp", "vy"]].sum()
    return g.c / np.sqrt(g.vp * g.vy)


def split_metrics(d: pd.DataFrame) -> dict:
    err = d.y - d.pred
    m = {"R2_oos": 1 - (err ** 2).sum() / (d.y ** 2).sum(), "RMSE": float(np.sqrt((err ** 2).mean())),
         "MAE": float(err.abs().mean())}
    if d.pred.std() == 0:
        return {**m, "rank_IC": np.nan, "hit_rate": np.nan, "long_short_bp": np.nan}
    m["rank_IC"] = float(daily_rank_ic(d).mean())
    m["hit_rate"] = float((np.sign(d.pred) == np.sign(d.y)).mean())
    pct = d.groupby("date").pred.rank(pct=True)
    m["long_short_bp"] = float((d[pct > 0.9].groupby("date").y.mean() - d[pct <= 0.1].groupby("date").y.mean()).mean() * 1e4)
    return {k: float(v) for k, v in m.items()}


def frame(data: Data, split: str, mask: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"fold": split, "date": data.df.date.values[mask], "ticker": data.df.ticker.values[mask],
                         "y": data.y_raw[mask], "pred": pred})


def cv_predict(data: Data, family: str, params: dict, feature_set: str) -> pd.DataFrame:
    return pd.concat([frame(data, name, va, fit_predict(data, family, params, feature_set, tr, va))
                      for name, tr, va in data.cv], ignore_index=True)


def evaluate(preds: pd.DataFrame) -> dict:
    per = {f: split_metrics(g) for f, g in preds.groupby("fold", sort=False)}
    return {k: [per[f][k] for f in per] for k in METRICS}


def summary(per_fold: dict) -> dict:
    ic = np.array(per_fold["rank_IC"])
    out = {k: float(np.mean(v)) for k, v in per_fold.items()}
    out.update(IC_std=float(ic.std(ddof=1)), IC_positive_folds=int((ic > 0).sum()))
    return out


# ----------------------------------------------------------------------------- experiments
def experiment_id(family: str, grid_name: str, feature_set: str) -> str:
    return f"{family}:{grid_name}:{feature_set}"


def menu() -> list[str]:
    return [experiment_id(f, g, s) for f in C.FAMILIES for g in ("base", "extended") for s in C.FEATURE_SETS]


def required() -> list[str]:
    return [experiment_id(f, C.REQUIRED_GRID, s) for f in C.FAMILIES for s in C.FEATURE_SETS]


def run_experiment(data: Data, exp_id: str, log=print) -> dict:
    """Train and score every setting of a grid on the 5 folds; cached in OUT_DIR/experiments."""
    family, grid_name, feature_set = exp_id.split(":")
    folder = C.OUT_DIR / "experiments"
    path, oof_path = folder / f"{exp_id.replace(':', '_')}.json", folder / f"{exp_id.replace(':', '_')}.parquet"
    if path.exists() and oof_path.exists():
        return json.loads(path.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    t0, rows, oof = time.time(), [], None
    for k, params in enumerate(grid(family, grid_name)):
        preds = cv_predict(data, family, params, feature_set)
        per = evaluate(preds)
        rows.append({"setting": k, "params": params, "per_fold": per, "summary": summary(per)})
        if oof is None:
            oof = preds[["fold", "date", "ticker", "y"]].copy()
        oof[f"s{k}"] = preds.pred.astype(np.float32).values
        log(f"    {exp_id} setting {k + 1}: {params} -> Rank IC {rows[-1]['summary']['rank_IC']:.4f}")
    best = max(rows, key=lambda r: r["summary"]["rank_IC"])
    out = {"id": exp_id, "family": family, "grid": grid_name, "feature_set": feature_set,
           "settings": rows, "best_setting": best["setting"], "runtime_s": round(time.time() - t0)}
    oof.to_parquet(oof_path, index=False)
    path.write_text(json.dumps(out, indent=1))
    return out


def load_oof(exp_id: str, setting: int) -> pd.DataFrame:
    d = pd.read_parquet(C.OUT_DIR / "experiments" / f"{exp_id.replace(':', '_')}.parquet")
    return d[["fold", "date", "ticker", "y"]].assign(pred=d[f"s{setting}"].astype(np.float64))


def grid_edges(exp: dict) -> list[str]:
    """Hyperparameters whose best value is the smallest or largest value tried in the grid."""
    best = exp["settings"][exp["best_setting"]]["params"]
    edges = []
    for k, v in best.items():
        values = sorted({json.dumps(s["params"][k]) for s in exp["settings"]})
        if len(values) > 1 and json.dumps(v) in (values[0], values[-1]):
            edges.append(f"{k}={v}")
    return edges


# ----------------------------------------------------------------------------- candidates and the rule
def candidates(results: dict[str, dict]) -> dict[str, dict]:
    """Best setting of each family on each feature set (over every grid run), plus the ensembles."""
    out = {}
    for fs in C.FEATURE_SETS:
        bests = {}
        for fam in C.FAMILIES:
            runs = [r for r in results.values() if r["family"] == fam and r["feature_set"] == fs]
            if not runs:
                continue
            exp, s = max(((r, s) for r in runs for s in r["settings"]), key=lambda t: t[1]["summary"]["rank_IC"])
            bests[fam] = {"model": fam, "feature_set": fs, "params": s["params"], "source": exp["id"],
                          "setting": s["setting"], "per_fold": s["per_fold"], "summary": s["summary"]}
        out.update({f"{fam}|{fs}": v for fam, v in bests.items()})
        if len(bests) == len(C.FAMILIES):
            oofs = [load_oof(b["source"], b["setting"]) for b in bests.values()]
            ens = oofs[0][["fold", "date", "ticker", "y"]].assign(pred=np.mean([o.pred.values for o in oofs], axis=0))
            per = evaluate(ens)
            out[f"ensemble|{fs}"] = {"model": "ensemble", "feature_set": fs,
                                     "components": {f: {"params": b["params"], "source": b["source"],
                                                        "setting": b["setting"]} for f, b in bests.items()},
                                     "per_fold": per, "summary": summary(per)}
    return out


def select(cands: dict[str, dict]) -> dict:
    """The fixed rule of config.py: best mean Rank IC, the simplest candidate within one standard error."""
    ic = {k: np.array(v["per_fold"]["rank_IC"]) for k, v in cands.items()}
    best = max(ic, key=lambda k: ic[k].mean())
    ties = []
    for k in cands:
        diff = ic[best] - ic[k]
        se = diff.std(ddof=1) / np.sqrt(len(diff)) if k != best else 0.0
        if k == best or diff.mean() < se:
            ties.append({"candidate": k, "mean_ic": round(float(ic[k].mean()), 5),
                         "diff_to_best": round(float(diff.mean()), 5), "se_of_diff": round(float(se), 5)})
    rank = lambda k: (C.MODEL_ORDER.index(cands[k]["model"]), C.FEATURE_ORDER.index(cands[k]["feature_set"]))
    chosen = min((t["candidate"] for t in ties), key=rank)
    return {"best_by_mean_ic": best, "tied_with_best": ties, "chosen": chosen,
            "rule": "highest mean 5-fold Rank IC; among candidates whose mean per-fold difference to the best is "
                    "below its standard error, the simplest (model order ridge < lgbm < mlp < ensemble, then "
                    "benchmark < enhanced features)"}
