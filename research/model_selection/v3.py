"""Model Selection v3: Barra-orthogonalized event/fundamental/microstructure alpha factors + excess-return target.

Builds on versions 1 and 2 with three institutional quantitative upgrades:
  1. Event-driven & XBRL surprise factors (data_pipeline/alpha_factors.py): 8-K Item 2.02 post-earnings
     announcement drift (PEAD), YoY revenue/earnings surprises, Sloan cash-flow accrual quality, Novy-Marx
     gross profitability, 5-day industry-relative reversal, and overnight-intraday flow spread.
  2. Barra-style cross-sectional risk neutralization: every new factor is orthogonalized daily against 11 GICS
     sector dummies, 60d market beta, log market cap, and 60d volatility.
  3. Cross-sectional excess-return training target: models fit daily cross-sectionally demeaned 5-day excess
     returns (so market-wide beta noise does not dominate MSE loss) wrapped in `ExcessReturnModel` with
     calibrated training-window drift.

Usage:
    python -m research.model_selection.v3 all        # CV experiments -> LCB selection -> walk-forward test -> save final
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "data_pipeline"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from data_pipeline.alpha_factors import INST_COLUMNS, INST_FACTOR_LABELS, institutional_columns  # noqa: E402
from research.model_selection import config as C  # noqa: E402
from research.model_selection import experiments as E  # noqa: E402
from research.model_selection.serving import ExcessReturnModel, clear_bundle_cache, predict as serve_predict  # noqa: E402
from research.model_selection.signals import daily_rank_ic  # noqa: E402

OUT = C.OUT_DIR / "v3"
DISCOVERY_END = pd.Timestamp("2018-12-31")
FAMILIES_V3 = ("ridge", "elasticnet", "lgbm", "mlp")
METHOD_ORDER = FAMILIES_V3 + ("ensemble",)

GRIDS_V3 = {
    "ridge": [{"alpha": a} for a in [100, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000]],
    "elasticnet": [{"alpha": a, "l1_ratio": r} for a in [5e-5, 1e-4, 2e-4, 5e-4] for r in [0.25, 0.5]],
    "lgbm": [
        {"num_leaves": nl, "min_child_samples": mcs, "n_estimators": ne, "reg_lambda": rl}
        for nl in (3, 7, 15)
        for mcs in (1000, 3000)
        for ne in (150,)
        for rl in (0, 10)
    ],
    "mlp": [{"hidden_layer_sizes": h, "alpha": a} for h in [(32,), (64, 32)] for a in [1.0, 3.0, 10.0, 30.0]],
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DataV3(E.Data):
    """Modelling table augmented with the 10 Barra-neutralized institutional alpha factors and CS-excess targets."""

    def __init__(self, verbose: bool = True):
        super().__init__(verbose=False)
        t0 = time.time()
        OUT.mkdir(parents=True, exist_ok=True)
        cache = OUT / "inst_factor_values.parquet"
        sectors = self.df.drop_duplicates("ticker").set_index("ticker").sector
        if cache.exists():
            inst_df = pd.read_parquet(cache)
            if len(inst_df) == len(self.df) and all(c in inst_df.columns for c in INST_COLUMNS):
                inst_vals = inst_df[INST_COLUMNS]
            else:
                inst_vals = None
        else:
            inst_vals = None

        if inst_vals is None:
            px = pd.read_parquet(C.RAW_PRICES)
            inst_vals = institutional_columns(px, sectors, self.df[["date", "ticker"]], cols=INST_COLUMNS)
            pd.concat([self.df[["date", "ticker"]].reset_index(drop=True), inst_vals.reset_index(drop=True)], axis=1).to_parquet(
                cache, index=False, compression="zstd"
            )

        self.inst_values = inst_vals.reset_index(drop=True)
        self.dev = (self.df.period == "development").to_numpy()
        self.discovery = self._discovery_table()

        # Strictly discovery-period (2011-2018) rule: |t_stat| >= 1.5 and consistent IC sign in >= 5 of 8 discovery years
        disc_core = [
            c for c in INST_COLUMNS
            if abs(self.discovery.loc[c, "t_stat"]) >= 1.5 and self.discovery.loc[c, "years_same_sign"] >= 5
        ]
        self.disc_core = disc_core

        enh_cols = list(self.base_cols) + list(self.agent["names"])
        self.sets = {
            "benchmark": list(self.base_cols),
            "enhanced": enh_cols,
            "barra_event_core": enh_cols + disc_core,
            "barra_institutional": enh_cols + list(INST_COLUMNS),
        }

        all_df = pd.concat(
            [
                self.df[self.base_cols].reset_index(drop=True),
                self.agent["values"].reset_index(drop=True),
                self.inst_values,
            ],
            axis=1,
        )
        self.X_sets = {k: all_df[cols].fillna(0.0).to_numpy(np.float32) for k, cols in self.sets.items()}

        # Cross-sectionally demeaned 5-day excess return target (winsorised at 1%/99% per day)
        cs_mean = self.df.groupby("date").target_ret_5d.transform("mean").to_numpy()
        y_ex = self.y_raw - cs_mean
        q_ex = pd.Series(y_ex).groupby(self.df.date).quantile([0.01, 0.99]).unstack()
        self.y_excess_train = np.clip(
            y_ex, q_ex[0.01].reindex(self.df.date).to_numpy(), q_ex[0.99].reindex(self.df.date).to_numpy()
        )

        if verbose:
            print(
                f"Data v3 ready in {time.time() - t0:.1f}s: "
                + ", ".join(f"{k} ({len(v)})" for k, v in self.sets.items())
            )

    def _discovery_table(self) -> pd.DataFrame:
        m = self.dev & (self.df.date <= DISCOVERY_END).to_numpy()
        ic = daily_rank_ic(self.inst_values.loc[m], self.df.target_ret_5d.loc[m], self.df.date.loc[m])
        nov = ic.iloc[::5]
        yearly = ic.groupby(ic.index.year).mean()
        mean = ic.mean()
        cov = pd.Series(np.isfinite(self.inst_values.loc[m].to_numpy()).mean(axis=0), index=INST_COLUMNS)
        return pd.DataFrame(
            {
                "label": [INST_FACTOR_LABELS[c] for c in INST_COLUMNS],
                "mean_ic_2011_2018": mean,
                "t_stat": nov.mean() / nov.std() * np.sqrt(nov.count()),
                "years_same_sign": (np.sign(yearly) == np.sign(mean)).sum(),
                "years": yearly.count(),
                "coverage": cov,
            },
            index=INST_COLUMNS,
        )


def make_estimator(family: str, params: dict):
    if family == "elasticnet":
        return ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"], max_iter=2000, random_state=C.SEED)
    return E.make_model(family, params)


def fit_excess_model(X_tr: np.ndarray, y_ex_tr: np.ndarray, y_raw_tr: np.ndarray, family: str, params: dict) -> ExcessReturnModel:
    est = make_estimator(family, params).fit(X_tr, y_ex_tr)
    drift = float(np.nanmean(y_raw_tr))
    return ExcessReturnModel(est, market_drift=drift)


def run_cv_suite(data: DataV3) -> tuple[dict, dict, pd.DataFrame]:
    exp_dir = OUT / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    experiments = {}
    for fs in ("benchmark", "enhanced", "barra_event_core", "barra_institutional"):
        X = data.X_sets[fs]
        for fam in FAMILIES_V3:
            exp_id = f"{fam}:{fs}"
            stem = exp_id.replace(":", "_")
            jpath, ppath = exp_dir / f"{stem}.json", exp_dir / f"{stem}.parquet"
            if jpath.exists() and ppath.exists():
                experiments[exp_id] = json.loads(jpath.read_text())
                continue
            t0 = time.time()
            rows, oof = [], None
            for k, params in enumerate(GRIDS_V3[fam]):
                preds = pd.concat(
                    [
                        E.frame(
                            data,
                            fname,
                            va,
                            fit_excess_model(X[tr], data.y_excess_train[tr], data.y_train[tr], fam, params).predict(X[va]),
                        )
                        for fname, tr, va in data.cv
                    ],
                    ignore_index=True,
                )
                per = E.evaluate(preds)
                s = E.summary(per)
                rows.append({"setting": k, "params": params, "per_fold": per, "summary": s})
                if oof is None:
                    oof = preds[["fold", "date", "ticker", "y"]].copy()
                oof[f"s{k}"] = preds.pred.astype(np.float32).values
            best = max(rows, key=lambda r: r["summary"]["rank_IC"])
            rec = {
                "id": exp_id,
                "family": fam,
                "feature_set": fs,
                "n_features": len(data.sets[fs]),
                "settings": rows,
                "best_setting": best["setting"],
                "runtime_s": round(time.time() - t0, 1),
            }
            oof.to_parquet(ppath, index=False)
            jpath.write_text(json.dumps(rec, indent=1))
            experiments[exp_id] = rec
            print(
                f"  CV {exp_id:32s} -> best Rank IC {best['summary']['rank_IC']:.4f} "
                f"(L/S {best['summary']['long_short_bp']:.1f} bp, {rec['runtime_s']}s)",
                flush=True,
            )

    # Assemble best per (family, feature_set) + ensembles
    cands = {}
    oof_table = None
    for fs in ("benchmark", "enhanced", "barra_event_core", "barra_institutional"):
        bests = {}
        for fam in FAMILIES_V3:
            exp = experiments[f"{fam}:{fs}"]
            s = exp["settings"][exp["best_setting"]]
            cand_key = f"{fam}|{fs}"
            bests[fam] = {
                "model": fam,
                "feature_set": fs,
                "n_features": len(data.sets[fs]),
                "params": s["params"],
                "source": exp["id"],
                "setting": s["setting"],
                "per_fold": s["per_fold"],
                "summary": s["summary"],
            }
            cands[cand_key] = bests[fam]
            d = pd.read_parquet(exp_dir / f"{exp['id'].replace(':', '_')}.parquet")
            if oof_table is None:
                oof_table = d[["fold", "date", "ticker", "y"]].copy()
            oof_table[cand_key] = d[f"s{s['setting']}"].astype(np.float32).values

        # 3-family diverse ensemble (Ridge + LightGBM + MLP)
        ens_fams = ("ridge", "lgbm", "mlp")
        ens_pred = np.mean([oof_table[f"{m}|{fs}"].to_numpy(np.float64) for m in ens_fams], axis=0)
        ens_df = oof_table[["fold", "date", "ticker", "y"]].assign(pred=ens_pred)
        per = E.evaluate(ens_df)
        ens_key = f"ensemble|{fs}"
        cands[ens_key] = {
            "model": "ensemble",
            "feature_set": fs,
            "n_features": len(data.sets[fs]),
            "components": {m: {"params": bests[m]["params"], "source": bests[m]["source"], "setting": bests[m]["setting"]} for m in ens_fams},
            "per_fold": per,
            "summary": E.summary(per),
        }
        oof_table[ens_key] = ens_pred.astype(np.float32)

    return experiments, cands, oof_table


def select_v3(cands: dict[str, dict]) -> dict:
    """Fixed rule: highest Lower Confidence Bound (mean_IC - SE over the 5 folds), ties broken by simplicity."""
    ic = {k: np.array(v["per_fold"]["rank_IC"]) for k, v in cands.items()}
    stats = {
        k: {
            "mean_ic": float(x.mean()),
            "se": float(x.std(ddof=1) / np.sqrt(len(x))),
            "lcb": float(x.mean() - x.std(ddof=1) / np.sqrt(len(x))),
            "positive_folds": int((x > 0).sum()),
            "long_short_bp": float(cands[k]["summary"]["long_short_bp"]),
            "R2_oos": float(cands[k]["summary"]["R2_oos"]),
        }
        for k, x in ic.items()
    }
    order = sorted(
        cands,
        key=lambda k: (-round(stats[k]["lcb"], 6), METHOD_ORDER.index(cands[k]["model"]), cands[k]["n_features"]),
    )
    return {
        "best_by_mean_ic": max(ic, key=lambda k: ic[k].mean()),
        "chosen": order[0],
        "ranking": [{"candidate": k, **{s: round(v, 5) for s, v in stats[k].items()}} for k in order],
        "rule": (
            "highest lower confidence bound of 5-fold Rank IC (mean minus fold standard error); "
            "ties broken by model simplicity (" + " < ".join(METHOD_ORDER) + "), then fewer features"
        ),
    }


def walk_forward_v3(data: DataV3, cands: dict[str, dict], chosen: str) -> tuple[dict, pd.DataFrame]:
    """Walk-forward test across 2024, 2025, and 2026 (retrained once per year)."""
    # Evaluate representative candidates across feature sets + the chosen model
    eval_keys = list(
        dict.fromkeys(
            [
                chosen,
                "ridge|benchmark",
                "ridge|enhanced",
                "ridge|barra_event_core",
                "ridge|barra_institutional",
                "lgbm|barra_institutional",
                "mlp|barra_institutional",
                "ensemble|barra_institutional",
                "ensemble|barra_event_core",
            ]
        )
    )
    eval_keys = [k for k in eval_keys if k in cands]
    cache = {}
    frames = {k: [] for k in ["naive"] + eval_keys}
    for wname, tr, te in data.wf:
        frames["naive"].append(E.frame(data, wname, te, np.zeros(te.sum())))
        for k in eval_keys:
            spec = cands[k]
            fs = spec["feature_set"]
            X = data.X_sets[fs]
            parts = spec["components"] if spec["model"] == "ensemble" else {spec["model"]: {"params": spec["params"]}}
            preds = []
            for fam, comp in parts.items():
                ck = (wname, fam, fs, json.dumps(comp["params"], sort_keys=True))
                if ck not in cache:
                    cache[ck] = fit_excess_model(
                        X[tr], data.y_excess_train[tr], data.y_train[tr], fam, comp["params"]
                    ).predict(X[te])
                preds.append(cache[ck])
            frames[k].append(E.frame(data, wname, te, np.mean(preds, axis=0)))

    results = {}
    for k, fs_list in frames.items():
        d = pd.concat(fs_list, ignore_index=True)
        per = E.evaluate(d)
        results[k] = {
            "per_year": per,
            "mean_over_years": {m: float(np.nanmean(v)) for m, v in per.items()},
            "pooled": E.split_metrics(d),
        }

    pred_df = pd.concat(frames["naive"], ignore_index=True)[["fold", "date", "ticker", "y"]]
    for k in eval_keys:
        pred_df[k] = pd.concat(frames[k], ignore_index=True).pred.astype(np.float32).values
    return results, pred_df


def calibrate_band(data: DataV3, oof_df: pd.DataFrame, test_df: pd.DataFrame, chosen: str) -> dict:
    vol = data.df[["date", "ticker", "vol_60d"]]
    std_resid = lambda d: ((d.y - d[chosen]) / (d.vol_60d * np.sqrt(5))).replace([np.inf, -np.inf], np.nan).dropna()
    cv = oof_df[["date", "ticker", "y", chosen]].merge(vol, on=["date", "ticker"])
    e = std_resid(cv)
    band = {k: round(float(e.quantile(q)), 4) for k, q in [("q025", 0.025), ("q10", 0.10), ("q90", 0.90), ("q975", 0.975)]}
    band["calibrated_on"] = "standardised out-of-fold residuals of the 5 CV folds (2019-2023)"
    if chosen in test_df.columns:
        te = std_resid(test_df[["date", "ticker", "y", chosen]].merge(vol, on=["date", "ticker"]))
        band["test_coverage"] = {
            "80": round(float(((te >= band["q10"]) & (te <= band["q90"])).mean()), 4),
            "95": round(float(((te >= band["q025"]) & (te <= band["q975"])).mean()), 4),
        }
    return band


def export_final_model(data: DataV3, cands: dict[str, dict], chosen: str, oof_df: pd.DataFrame,
                       test_results: dict, test_df: pd.DataFrame) -> dict:
    # Back up v1 model once so nothing from v1 is ever lost
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for ext in (".joblib", ".json"):
        src = C.MODEL_DIR / f"final_model{ext}"
        bak = C.MODEL_DIR / f"final_model_v1{ext}"
        if src.exists() and not bak.exists():
            shutil.copy2(src, bak)

    spec = cands[chosen]
    fs = spec["feature_set"]
    cols = data.sets[fs]
    X = data.X_sets[fs]
    train = np.isfinite(data.y_train)
    parts = spec["components"] if spec["model"] == "ensemble" else {spec["model"]: {"params": spec["params"]}}
    models = {
        fam: fit_excess_model(X[train], data.y_excess_train[train], data.y_train[train], fam, comp["params"])
        for fam, comp in parts.items()
    }
    agent_used = {k: v for k, v in data.agent["formulas"].items() if k in cols}
    inst_used = {k: INST_FACTOR_LABELS[k] for k in cols if k in INST_FACTOR_LABELS}

    meta = {
        "created": _now(),
        "version": 3,
        "candidate": chosen,
        "model": spec["model"],
        "feature_set": fs,
        "target_mode": "cross_sectional_excess_return_plus_drift",
        "columns": cols,
        "agent_formulas": agent_used,
        "institutional_factors": inst_used,
        "components": {f: c["params"] for f, c in parts.items()},
        "trained_on": [str(data.df.date[train].min().date()), str(data.df.date[train].max().date())],
        "training_rows": int(train.sum()),
        "missing_inputs": "set to 0 (the cross-sectional & Barra-neutral mean)",
        "prediction": "average of ExcessReturnModel component predictions" if len(parts) > 1 else "ExcessReturnModel (alpha + market drift)",
        "band": calibrate_band(data, oof_df, test_df, chosen),
    }

    joblib.dump({"meta": meta, "models": models}, C.MODEL_DIR / "final_model.joblib")
    (C.MODEL_DIR / "final_model.json").write_text(json.dumps(meta, indent=1))
    clear_bundle_cache()

    # Merge chosen candidate into root cv_predictions.parquet & test_results.json so backend/agents read v3 seamlessly
    for root_name, v1_bak_name in [
        ("cv_predictions.parquet", "cv_predictions_v1.parquet"),
        ("test_predictions.parquet", "test_predictions_v1.parquet"),
        ("test_results.json", "test_results_v1.json"),
    ]:
        p = C.OUT_DIR / root_name
        b = C.OUT_DIR / v1_bak_name
        if p.exists() and not b.exists():
            shutil.copy2(p, b)

    if (C.OUT_DIR / "cv_predictions.parquet").exists():
        cv_root = pd.read_parquet(C.OUT_DIR / "cv_predictions.parquet")
        for col in oof_df.columns:
            if col not in ("fold", "date", "ticker", "y"):
                cv_root[col] = oof_df[col].values
        cv_root.to_parquet(C.OUT_DIR / "cv_predictions.parquet", index=False)
    else:
        oof_df.to_parquet(C.OUT_DIR / "cv_predictions.parquet", index=False)

    test_df.to_parquet(C.OUT_DIR / "test_predictions.parquet", index=False)
    test_payload = {
        "created": _now(),
        "version": 3,
        "chosen": chosen,
        "years": [w[0] for w in data.wf],
        "test_period": [str(test_df.date.min().date()), str(test_df.date.max().date())],
        "note": "Selected strictly on 2011-2023 5-fold purged CV via LCB rule using Barra-orthogonalized institutional factors and cross-sectional excess-return target.",
        "results": test_results,
    }
    (C.OUT_DIR / "test_results.json").write_text(json.dumps(test_payload, indent=1))
    return meta


def verify_serving_parity(data: DataV3, meta: dict) -> float:
    """Verify that serving.predict() on a 550-day trailing window reproduces offline matrix predictions."""
    from data_pipeline.factors import compute_features

    px = pd.read_parquet(C.RAW_PRICES)
    px["date"] = pd.to_datetime(px.date).astype("datetime64[ns]")
    last_day = pd.Timestamp(data.df.date.max())
    win_px = px[px.date >= last_day - pd.Timedelta(days=550)].copy()
    tone = pd.read_parquet(C.PROCESSED / "filing_sentiment.parquet")
    filings = pd.read_parquet(ROOT / "data" / "raw" / "filings_index.parquet")
    feat = compute_features(win_px, tone, filings)
    feat = feat[~feat.was_missing].reset_index(drop=True)
    sec = data.df.drop_duplicates("ticker").set_index("ticker").sector

    live_out = serve_predict(feat, win_px, sec, [last_day])
    rows_mask = (data.df.date == last_day).to_numpy()
    X_off = data.X_sets[meta["feature_set"]][rows_mask]
    bundle = joblib.load(C.MODEL_DIR / "final_model.joblib")
    off_pred = np.mean([m.predict(X_off) for m in bundle["models"].values()], axis=0)
    off_df = pd.DataFrame({"ticker": data.df.ticker.values[rows_mask], "off": off_pred})
    merged = live_out.merge(off_df, on="ticker")
    max_diff = float((merged.pred_ret_5d - merged.off).abs().max())
    print(f"Live 550-day serving parity check on {last_day.date()} ({len(merged)} stocks): max |diff| = {max_diff:.2e}")
    return max_diff


def run_all() -> None:
    t0 = time.time()
    data = DataV3(verbose=True)
    print("\nDiscovery-period (2011-2018) diagnostics of Barra-neutralized institutional factors:")
    print(data.discovery[["mean_ic_2011_2018", "t_stat", "years_same_sign", "coverage"]].round(4).to_string())
    print(f"Discovery-selected core factors (|t|>=1.5, >=5/8 yrs): {data.disc_core}\n")

    experiments, cands, oof_df = run_cv_suite(data)
    decision = select_v3(cands)
    print("\nTop 8 CV candidates by Lower Confidence Bound (LCB = mean_IC - SE):")
    for r in decision["ranking"][:8]:
        print(
            f"  {r['candidate']:32s} | LCB={r['lcb']:.4f} | Mean IC={r['mean_ic']:.4f} (SE={r['se']:.4f}, "
            f"pos={r['positive_folds']}/5) | L/S={r['long_short_bp']:.1f} bp"
        )
    chosen = decision["chosen"]
    print(f"\n==> Fixed LCB Rule Selected: {chosen} (best mean IC: {decision['best_by_mean_ic']})")

    wf_results, test_df = walk_forward_v3(data, cands, chosen)
    print("\n=== Walk-Forward Out-of-Sample Test (2024-01 to 2026-11, retrained yearly) ===")
    for k, r in wf_results.items():
        if k == "naive":
            continue
        p = r["pooled"]
        yrs = np.round(r["per_year"]["rank_IC"], 4).tolist()
        mark = " <-- CHOSEN" if k == chosen else ""
        print(
            f"  {k:32s} | Pooled Rank IC={p['rank_IC']:.4f} (by yr {yrs}) | "
            f"R2_oos={p['R2_oos']:.4f} | Hit={p['hit_rate']:.3f} | L/S={p['long_short_bp']:.1f} bp{mark}"
        )

    oof_df.to_parquet(OUT / "cv_predictions.parquet", index=False)
    test_df.to_parquet(OUT / "test_predictions.parquet", index=False)
    (OUT / "selection.json").write_text(
        json.dumps(
            {
                "created": _now(),
                "version": 3,
                "discovery": data.discovery.reset_index(names="factor").to_dict("records"),
                "disc_core": data.disc_core,
                "feature_sets": data.sets,
                "decision": decision,
                "candidates": cands,
            },
            indent=1,
            default=str,
        )
    )
    (OUT / "test_results.json").write_text(
        json.dumps(
            {
                "created": _now(),
                "version": 3,
                "chosen": chosen,
                "years": [w[0] for w in data.wf],
                "test_period": [str(test_df.date.min().date()), str(test_df.date.max().date())],
                "results": wf_results,
            },
            indent=1,
        )
    )

    meta = export_final_model(data, cands, chosen, oof_df, wf_results, test_df)
    max_diff = verify_serving_parity(data, meta)
    print(f"\nSaved v3 final model ({chosen}, {len(meta['columns'])} inputs, parity {max_diff:.2e}) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_all()
