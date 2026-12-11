"""Model Selection Agent, version 2: factor subsets x combination methods x models.

Version 1 compared four models on two fixed feature sets. Version 2 adds the factor library
(research/factor_library: fundamental factors from SEC XBRL, asset-pricing anomalies, Qlib Alpha158) and lets
the agent choose which factor subsets to combine and how:

  feature sets   rule-based subsets of the library added to the 32 factors of version 1. Every rule uses only
                 2011-2018 (the "discovery" period before every validation year): stability of the yearly IC,
                 its size, and a correlation filter, so choosing factors never looks at the validation years.
  methods        signal combinations (equal, IC- and ICIR-weighted composites, research/model_selection/
                 signals.py), Ridge, ElasticNet (sparse: selects factors), LightGBM, MLP and their ensemble.

The LLM receives a diagnostic report of the factors (discovery-period IC, stability, monotonicity of the
factor-return relation, redundancy) and schedules experiments; code trains, scores and applies the fixed rule.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet

from . import config as C
from . import experiments as E
from .signals import Composite, daily_rank_ic

LIB_DIR = C.PROCESSED / "factor_library"
OUT = C.OUT_DIR / "v2"
DISCOVERY_END = pd.Timestamp("2018-12-31")
MAX_CORR = 0.8                       # factors in one set may not be more correlated than this
MIN_COVERAGE = 0.90

GRIDS2 = {
    ("equal", "base"): [{"min_abs_t": t} for t in (0.0, 1.0, 2.0)],
    ("ic_weighted", "base"): [{"min_abs_t": t} for t in (0.0, 1.0, 2.0)],
    ("icir_weighted", "base"): [{"min_abs_t": t} for t in (0.0, 1.0, 2.0)],
    ("elasticnet", "base"): [{"alpha": a, "l1_ratio": r} for a in (5e-5, 1e-4, 2e-4, 4e-4) for r in (0.5, 1.0)],
    ("ridge", "base"): C.GRIDS[("ridge", "base")],
    ("lgbm", "base"): None, ("lgbm", "extended"): C.GRIDS[("lgbm", "extended")],
    ("mlp", "base"): C.GRIDS[("mlp", "base")], ("mlp", "extended"): C.GRIDS[("mlp", "extended")],
}
METHODS = ("equal", "ic_weighted", "icir_weighted", "ridge", "elasticnet", "lgbm", "mlp")
METHOD_ORDER = METHODS + ("ensemble",)           # simplest first
MAX_EXPERIMENTS = 26
REQUIRED = ["ridge:base:enhanced", "ic_weighted:base:enhanced"]


class DataV2(E.Data):
    def __init__(self, verbose: bool = True):
        super().__init__(verbose=False)
        t0 = time.time()
        lib = pd.read_parquet(LIB_DIR / "values.parquet")
        assert (lib.ticker.values == self.df.ticker.values).all() and (lib.date.values == self.df.date.values).all()
        self.report = pd.read_parquet(LIB_DIR / "report.parquet").set_index("factor")
        self.base = list(self.base_cols) + list(self.agent["names"])
        cols = {c: self.df[c].to_numpy(np.float32) for c in self.base_cols}
        cols.update({c: self.agent["values"][c].to_numpy(np.float32) for c in self.agent["names"]})
        cols.update({c: lib[c].to_numpy(np.float32) for c in self.report.index})
        self.V = pd.DataFrame(cols)
        self.dev = (self.df.period == "development").to_numpy()
        self.daily_ic = self._daily_ic()
        self.discovery = self._discovery_stats()
        self.sets = self._feature_sets()
        if verbose:
            print(f"Data v2 ready in {time.time() - t0:.0f}s: {self.V.shape[1]} features; sets "
                  + ", ".join(f"{k} ({len(v)})" for k, v in self.sets.items()))

    # ------------------------------------------------------------------ factor statistics
    def _daily_ic(self) -> pd.DataFrame:
        path = OUT / "daily_ic.parquet"
        if path.exists():
            d = pd.read_parquet(path)
            if list(d.columns) == list(self.V.columns):
                return d
        d = daily_rank_ic(self.V[self.dev], self.df.target_ret_5d[self.dev], self.df.date[self.dev])
        OUT.mkdir(parents=True, exist_ok=True)
        d.to_parquet(path)
        return d

    def _discovery_stats(self) -> pd.DataFrame:
        ic = self.daily_ic[self.daily_ic.index <= DISCOVERY_END]
        nov = ic.iloc[::5]                                               # non-overlapping 5-day periods
        yearly = ic.groupby(ic.index.year).mean()
        mean = ic.mean()
        cov = pd.Series(np.isfinite(self.V[self.dev].to_numpy()).mean(axis=0), index=self.V.columns)
        return pd.DataFrame({"mean_ic": mean, "t_stat": nov.mean() / nov.std() * np.sqrt(nov.count()),
                             "years_same_sign": (np.sign(yearly) == np.sign(mean)).sum(),
                             "years": yearly.count(), "coverage": cov})

    def _decorrelate(self, candidates: list[str], keep: list[str]) -> list[str]:
        sample = np.where(self.dev)[0][::20]
        R = self.V.iloc[sample].rank(pct=True)
        kept, added = list(keep), []
        order = self.discovery.loc[candidates].t_stat.abs().sort_values(ascending=False).index
        for f in order:
            c = R[kept].corrwith(R[f]).abs() if kept else pd.Series(dtype=float)
            if (c.fillna(0) <= MAX_CORR).all():
                kept.append(f)
                added.append(f)
        return added

    def _feature_sets(self) -> dict[str, list[str]]:
        path = OUT / "feature_sets.json"
        if path.exists():
            return json.loads(path.read_text())
        disc, rep = self.discovery, self.report
        lib = [f for f in rep.index if disc.loc[f, "coverage"] >= MIN_COVERAGE]
        stable = [f for f in lib if abs(disc.loc[f, "mean_ic"]) >= 0.005 and disc.loc[f, "years_same_sign"] >= 6]
        sets = {"benchmark": list(self.base_cols), "enhanced": list(self.base)}
        sets["enhanced+stable"] = self.base + self._decorrelate(stable, self.base)
        for grp in ("fundamental", "anomaly", "alpha158"):
            sets[f"enhanced+stable_{grp}"] = self.base + self._decorrelate(
                [f for f in stable if rep.loc[f, "group"] == grp], self.base)
        everything = self._decorrelate(lib, self.base)
        for k in (10, 25):
            sets[f"enhanced+top{k}"] = self.base + everything[:k]
        sets["enhanced+all"] = self.base + everything
        path.write_text(json.dumps(sets, indent=1))
        return sets

    def diagnostics(self) -> str:
        """Discovery-period (2011-2018) report for the LLM: never shows validation-year results of factors."""
        disc, rep = self.discovery, self.report
        lines = [f"Factors: {len(self.base_cols)} benchmark, {len(self.agent['names'])} from the factor agent, "
                 f"{len(rep)} library factors ({', '.join(f'{g}: {n}' for g, n in rep.group.value_counts().items())})."]
        lines.append("Discovery period 2011-2018 (before every validation year), library factors with coverage >= 90%:")
        lib = disc.loc[[f for f in rep.index if disc.loc[f, "coverage"] >= MIN_COVERAGE]]
        for grp in ("fundamental", "anomaly", "alpha158"):
            g = lib.loc[[f for f in lib.index if rep.loc[f, "group"] == grp]]
            st = g[(g.mean_ic.abs() >= 0.005) & (g.years_same_sign >= 6)]
            lines.append(f"  {grp}: {len(g)} factors, {len(st)} stable (same IC sign in >= 6 of 8 years, |IC| >= 0.005), "
                         f"median |t| {g.t_stat.abs().median():.2f}, max |t| {g.t_stat.abs().max():.2f}")
        top = lib.reindex(lib.t_stat.abs().sort_values(ascending=False).index).head(15)
        lines.append("  strongest library factors (2011-2018): " + "; ".join(
            f"{f} IC {r.mean_ic:+.4f} t {r.t_stat:+.1f} ({int(r.years_same_sign)}/8 years)" for f, r in top.iterrows()))
        base = disc.loc[self.base]
        lines.append(f"  the 32 factors of version 1: median |t| {base.t_stat.abs().median():.2f}")
        lines.append("Shape of the factor-return relation (2011-2018, deciles of the stable factors): " + self._shape())
        lines.append("Feature sets (all start from the 32 factors of version 1):")
        for k, v in self.sets.items():
            lines.append(f"  {k}: {len(v)} factors")
        return "\n".join(lines)

    def _shape(self) -> str:
        """How many stable factors have a monotone decile pattern versus a U-shape (non-linear)."""
        m = self.dev & (self.df.date <= DISCOVERY_END).to_numpy()
        feats = [f for f in self.sets["enhanced+stable"]]
        y = self.df.target_ret_5d[m].to_numpy()
        dates = self.df.date[m]
        mono, ushape = 0, 0
        for f in feats:
            x = self.V.loc[m, f]
            dec = (x.groupby(dates.values).rank(pct=True) * 10).clip(upper=9.999).fillna(-1).astype(int).to_numpy()
            ok = dec >= 0
            means = pd.Series(y[ok]).groupby(dec[ok]).mean()
            if len(means) < 10:
                continue
            k = np.arange(10)
            lin = abs(np.corrcoef(k, means.values)[0, 1])
            quad = np.polyfit(k, means.values, 2)
            curv = abs(quad[0]) * 25 / (means.std() + 1e-12)
            mono += lin >= 0.7
            ushape += (lin < 0.5) and (curv > 0.5)
        return (f"{mono} of {len(feats)} factors are close to monotone (|corr(decile, return)| >= 0.7), {ushape} look "
                f"U-shaped or hump-shaped; the rest are noisy. Monotone signals favour linear combinations; "
                f"non-linear shapes and interactions favour trees or neural networks.")


# ----------------------------------------------------------------------------- experiments
def grid2(method: str, name: str) -> list[dict]:
    g = GRIDS2.get((method, name))
    return E.lgb_base_trials() if g is None and method == "lgbm" else [dict(p) for p in g]


def menu2(data: DataV2) -> list[str]:
    out = []
    for fs in data.sets:
        for m in METHODS:
            for gname in ("base", "extended"):
                if (m, gname) in GRIDS2:
                    out.append(f"{m}:{gname}:{fs}")
    return out


def fit_predict2(data: DataV2, method: str, params: dict, fs: str, tr: np.ndarray, va: np.ndarray) -> np.ndarray:
    cols = data.sets[fs]
    X = data.V[cols].fillna(0.0).to_numpy(np.float32)
    if method in ("equal", "ic_weighted", "icir_weighted"):
        dates = pd.DatetimeIndex(data.df.date[tr].unique())
        model = Composite(method, data.daily_ic[cols], params["min_abs_t"]).fit(X[tr], data.y_train[tr], dates)
        return model.predict(X[va])
    if method == "elasticnet":
        model = ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"], max_iter=2000, random_state=C.SEED)
        return model.fit(X[tr], data.y_train[tr]).predict(X[va])
    return E.make_model(method, params).fit(X[tr], data.y_train[tr]).predict(X[va])


def run_experiment2(data: DataV2, exp_id: str, log=print) -> dict:
    method, grid_name, fs = exp_id.split(":")
    folder = OUT / "experiments"
    stem = exp_id.replace(":", "_").replace("+", "_")
    path, oof_path = folder / f"{stem}.json", folder / f"{stem}.parquet"
    if path.exists() and oof_path.exists():
        return json.loads(path.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    t0, rows, oof = time.time(), [], None
    for k, params in enumerate(grid2(method, grid_name)):
        preds = pd.concat([E.frame(data, name, va, fit_predict2(data, method, params, fs, tr, va))
                           for name, tr, va in data.cv], ignore_index=True)
        per = E.evaluate(preds)
        rows.append({"setting": k, "params": params, "per_fold": per, "summary": E.summary(per)})
        if oof is None:
            oof = preds[["fold", "date", "ticker", "y"]].copy()
        oof[f"s{k}"] = preds.pred.astype(np.float32).values
        log(f"    {exp_id} {params} -> Rank IC {rows[-1]['summary']['rank_IC']:.4f}")
    best = max(rows, key=lambda r: r["summary"]["rank_IC"])
    out = {"id": exp_id, "family": method, "grid": grid_name, "feature_set": fs, "n_features": len(data.sets[fs]),
           "settings": rows, "best_setting": best["setting"], "runtime_s": round(time.time() - t0)}
    oof.to_parquet(oof_path, index=False)
    path.write_text(json.dumps(out, indent=1))
    return out


def load_oof2(exp_id: str, setting: int) -> pd.DataFrame:
    d = pd.read_parquet(OUT / "experiments" / f"{exp_id.replace(':', '_').replace('+', '_')}.parquet")
    return d[["fold", "date", "ticker", "y"]].assign(pred=d[f"s{setting}"].astype(np.float64))


def candidates2(results: dict[str, dict], data: DataV2) -> dict[str, dict]:
    out = {}
    for fs in data.sets:
        bests = {}
        for m in METHODS:
            runs = [r for r in results.values() if r["family"] == m and r["feature_set"] == fs]
            if not runs:
                continue
            exp, s = max(((r, s) for r in runs for s in r["settings"]), key=lambda t: t[1]["summary"]["rank_IC"])
            bests[m] = {"model": m, "feature_set": fs, "n_features": len(data.sets[fs]), "params": s["params"],
                        "source": exp["id"], "setting": s["setting"], "per_fold": s["per_fold"], "summary": s["summary"]}
        out.update({f"{m}|{fs}": v for m, v in bests.items()})
        if all(m in bests for m in ("ridge", "lgbm", "mlp")):
            parts = {m: bests[m] for m in ("ridge", "lgbm", "mlp")}
            oofs = [load_oof2(b["source"], b["setting"]) for b in parts.values()]
            ens = oofs[0][["fold", "date", "ticker", "y"]].assign(pred=np.mean([o.pred.values for o in oofs], axis=0))
            per = E.evaluate(ens)
            out[f"ensemble|{fs}"] = {"model": "ensemble", "feature_set": fs, "n_features": len(data.sets[fs]),
                                     "components": {m: {"params": b["params"], "source": b["source"],
                                                        "setting": b["setting"]} for m, b in parts.items()},
                                     "per_fold": per, "summary": E.summary(per)}
    return out


def select2(cands: dict[str, dict]) -> dict:
    """Fixed rule of version 2: the highest LOWER CONFIDENCE BOUND of the 5-fold Rank IC (mean minus its standard
    error over the folds); exact ties go to the simpler candidate.

    Why not version 1's rule: with two feature sets and four models, "the simplest candidate within one standard
    error of the best" was reasonable. With about 30 candidates the fold standard error (about 0.005-0.009) ties
    almost every candidate with the best, and the simplicity order then picks a weak model (in the first run it
    chose the 16th of 26 candidates by mean IC). Ranking by mean minus standard error keeps the idea of penalising
    uncertain candidates without declaring everything tied, and guards against the winner's curse of taking the
    largest of many noisy means."""
    ic = {k: np.array(v["per_fold"]["rank_IC"]) for k, v in cands.items()}
    stats = {k: {"mean_ic": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))),
                 "lcb": float(x.mean() - x.std(ddof=1) / np.sqrt(len(x))), "positive_folds": int((x > 0).sum())}
             for k, x in ic.items()}
    rank = lambda k: (-round(stats[k]["lcb"], 6), METHOD_ORDER.index(cands[k]["model"]), cands[k]["n_features"])
    order = sorted(cands, key=rank)
    return {"best_by_mean_ic": max(ic, key=lambda k: ic[k].mean()), "chosen": order[0],
            "ranking": [{"candidate": k, **{s: round(v, 5) for s, v in stats[k].items()}} for k in order],
            "rule": "highest lower confidence bound of the 5-fold Rank IC (mean minus its standard error); exact ties "
                    "go to the simpler candidate (method order " + " < ".join(METHOD_ORDER) + ", then fewer factors)",
            "previous_rule": "version 1 rule (simplest candidate within one standard error of the best mean) chose "
                             "ic_weighted|enhanced, the 16th of 26 candidates by mean IC; replaced for the reason above"}
