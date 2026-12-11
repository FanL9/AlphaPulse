"""Compute the factor library on every row of the modelling table and evaluate it on the CV folds.

    python -m research.factor_library.build

Outputs (data/processed/factor_library/):
    values.parquet   cross-sectionally winsorised and z-scored factor values for every (date, ticker) row of
                     model_dataset.parquet (development and test rows; the test rows are only used by the final test)
    report.parquet   per factor: group, coverage, Rank IC per validation year 2019-2023 and over 2011-2018,
                     mean IC, ICIR, t-statistic, sign consistency and the most correlated benchmark factor
Only development rows (to 2023-12-29) are used for the report.
"""
from __future__ import annotations

import os
import time

# the library report was built with the version-4 evaluator (benchmark factors as the redundancy reference)
os.environ.setdefault("FACTOR_AGENT_VERSION", "v4")

import numpy as np
import pandas as pd

from research.factor_agent.evaluator import FactorEvaluator, row_spearman
from research.factor_agent.features import build_fields, cs_standardize

from . import library

from research.factor_agent.config import ROOT  # noqa: E402
OUT = ROOT / "data" / "processed" / "factor_library"


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(ROOT / "data" / "processed" / "model_dataset.parquet")
    df["date"] = df.date.astype("datetime64[ns]")
    tickers = sorted(df.ticker.unique())
    px = pd.read_parquet(ROOT / "data" / "raw" / "prices_tiingo.parquet")
    px["date"] = px.date.astype("datetime64[ns]")
    fields = build_fields(px, df, tickers)
    wide = lambda col: px.pivot(index="date", columns="ticker", values=col).reindex(index=fields["close"].index,
                                                                                  columns=tickers)
    raw_f = pd.read_parquet(ROOT / "data" / "raw" / "fundamentals_xbrl.parquet")
    factors, group = library.compute(fields, raw_f, wide("close"), wide("splitFactor"))
    print(f"{len(factors)} factors computed in {time.time() - t0:.0f}s", flush=True)

    i = fields["close"].index.get_indexer(df.date)
    j = pd.Index(tickers).get_indexer(df.ticker)
    ev = FactorEvaluator(verbose=False)
    dev = (df.period == "development").to_numpy()
    years = [f["valid_start"][:4] for f in ev.folds]
    values, rows = {}, []
    for k, (name, w) in enumerate(factors.items()):
        z = cs_standardize(w.astype(float))
        values[name] = z.to_numpy()[i, j].astype(np.float32)
        zd = z.reindex(ev.dev_dates)
        per_fold, t = ev.fold_ic(zd)
        ic = row_spearman(zd, ev.target_wide)
        early = ic[ic.index < "2019-01-01"]
        corr_with, corr = ev.max_corr(zd)
        mean = float(np.nanmean(per_fold))
        rows.append({"factor": name, "group": group[name], "coverage": float(np.isfinite(values[name][dev]).mean()),
                     **{f"ic_{y}": float(x) for y, x in zip(years, per_fold)},
                     "mean_ic": mean, "icir": float(ic[ic.index >= "2019-01-01"].mean() / ic[ic.index >= "2019-01-01"].std()),
                     "t_stat": t, "sign_folds": int((np.sign(per_fold) == np.sign(mean)).sum()),
                     "ic_2011_2018": float(early.mean()), "same_sign_2011_2018": bool(np.sign(early.mean()) == np.sign(mean)),
                     "max_corr": corr, "max_corr_with": corr_with})
        if (k + 1) % 25 == 0:
            print(f"  evaluated {k + 1}/{len(factors)} ({time.time() - t0:.0f}s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat([df[["date", "ticker"]].reset_index(drop=True), pd.DataFrame(values)], axis=1).to_parquet(
        OUT / "values.parquet", index=False, compression="zstd")
    rep = pd.DataFrame(rows)
    rep.to_parquet(OUT / "report.parquet", index=False)
    print(f"Saved {len(rep)} factors -> {OUT} in {time.time() - t0:.0f}s")
    print(rep.groupby("group").agg(n=("factor", "size"), coverage=("coverage", "mean"),
                                   stable=("sign_folds", lambda s: (s >= 4).sum())).to_string())


if __name__ == "__main__":
    main()
