"""CLI for initializing, syncing, and verifying the Qlib REG_US binary data store."""
from __future__ import annotations

import argparse
import json
import sys

from qlib_engine import config as C
from qlib_engine.data.adapter import build_qlib_us_data, sync_qlib_us_data
from qlib_engine.data.manifest import load_manifest


def verify_with_qlib(provider_uri: str) -> dict:
    import qlib
    from qlib.constant import REG_US
    from qlib.data import D

    qlib.init(provider_uri=provider_uri, region=REG_US, kernels=1)
    cal = D.calendar(freq="day")
    inst = D.instruments(C.UNIVERSE_NAME)
    df = D.features(
        inst,
        ["$open", "$close", "$volume", "$factor", "$raw_close", "$div_cash", "$split_factor"],
        start_time="2024-01-02",
        end_time="2026-11-18",
    )
    spy = D.features(["SPY"], ["$open", "$close", "$factor"], start_time="2024-01-02", end_time="2026-11-18")
    dv_diff = (df["$close"] * df["$volume"] - df["$raw_close"] * (df["$volume"] * df["$factor"])).abs().max()
    return {
        "calendar_days": int(len(cal)),
        "calendar_start": str(cal[0].date()),
        "calendar_end": str(cal[-1].date()),
        "equity_rows_2024_2026": int(len(df)),
        "equity_tickers_loaded": int(df.index.get_level_values("instrument").nunique()),
        "spy_rows_2024_2026": int(len(spy)),
        "max_dollar_vol_identity_err": float(dv_diff),
        "null_close_rows": int(df["$close"].isna().sum()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AlphaPulse Qlib REG_US Data Adapter CLI")
    parser.add_argument("action", choices=["init", "sync", "verify", "manifest"])
    parser.add_argument("--include-live", action="store_true", help="Merge live_store bars during init")
    parser.add_argument("--force-full", action="store_true", help="Force full rebuild on sync")
    parser.add_argument("--provider-uri", default=str(C.QLIB_PROVIDER_URI))
    args = parser.parse_args(argv)

    if args.action == "init":
        res = build_qlib_us_data(provider_uri=args.provider_uri, include_live=args.include_live)
    elif args.action == "sync":
        res = sync_qlib_us_data(provider_uri=args.provider_uri, force_full=args.force_full)
    elif args.action == "verify":
        res = verify_with_qlib(args.provider_uri)
    else:
        res = load_manifest() or {"error": "Manifest not found. Run `init` first."}

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
