"""Action tool: generates a structured Markdown institutional research & risk memo for an agent analysis."""
from __future__ import annotations


def _pct(x: float | None, d: int = 2) -> str:
    return "n/a" if x is None else f"{100 * x:+.{d}f}%"


def _bp(x: float | None, d: int = 1) -> str:
    return "n/a" if x is None else f"{1e4 * x:+.{d}f} bp"


def build_investment_memo(result: dict) -> str:
    """Format a complete, cited institutional investment & risk memo in GitHub-Flavored Markdown."""
    fc = result.get("forecast") or {}
    rk = result.get("risk_sizing") or {}
    sz = rk.get("sizing") or {}
    rm = rk.get("risk_metrics") or {}
    reg = rk.get("market_regime") or {}
    ev = result.get("evidence") or {}
    rule = result.get("confidence_rule") or {}

    lines = [
        f"# Quantitative Research & Risk Memo: {result['company']} ({result['ticker']})",
        "",
        f"- **Analysis Date (`as_of`)**: `{str(result.get('as_of', ''))[:19]}`",
        f"- **Forecast Horizon**: {fc.get('horizon_days', 5)} trading days (from `{fc.get('date')}` to `{fc.get('target_date')}`)",
        f"- **User Request**: {result.get('user_request') or 'Standard 5-day multi-agent forecast, evidence & risk evaluation'}",
        f"- **Model**: `{fc.get('model', {}).get('candidate', 'n/a')}`",
        "",
        "---",
        "",
        "## 1. Executive Summary & Agent Verdict",
        "",
        result.get("explanation", ""),
        "",
        f"- **Verified Confidence**: **{str(result.get('confidence', 'low')).upper()}** "
        f"(Cross-sectional ceiling: `{rule.get('ceiling')}`, Risk cap: `{rule.get('risk_cap')}`, Supervisor: `{rule.get('supervisor')}`)",
        f"- **Evidence Alignment**: `{result.get('evidence_view', 'n/a')}` — {result.get('confidence_reason', '')}",
        "",
        "## 2. Quantitative Forecast & Factor Decomposition",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Close Price (`{fc.get('date')}`) | ${fc.get('close', 0):,.2f} |",
        f"| Expected 5-Day Total Return | **{_pct(fc.get('pred_ret_5d'))}** |",
        (
            f"| Dynamic CAPM Market Component (β={fc['beta_60d']:.2f}) | {_bp(fc.get('market_part'))} |"
            if fc.get("beta_60d") is not None
            else f"| Market Drift Component | {_bp(fc.get('market_part'))} |"
        ),
        f"| Pure Cross-Sectional Stock Alpha | **{_bp(fc.get('stock_part'))}** |",
        f"| Calibrated 80% Prediction Band | {_pct((fc.get('band80') or [None, None])[0], 1)} to {_pct((fc.get('band80') or [None, None])[1], 1)} |",
        f"| Calibrated 95% Prediction Band | {_pct((fc.get('band95') or [None, None])[0], 1)} to {_pct((fc.get('band95') or [None, None])[1], 1)} |",
        f"| Cross-Sectional Rank | #{fc.get('rank')} of {fc.get('n_stocks')} ({fc.get('bucket', '')}) |",
        "",
        "### Top Factor Contributions",
    ]
    for c in (fc.get("contributions") or [])[:6]:
        lines.append(f"- **{c['label']}**: {_bp(c['contribution'])}")

    if sz:
        mults = sz.get("multipliers") or {}
        lines += [
            "",
            "## 3. Quantitative Risk Firewall & Position Sizing",
            "",
            f"*Capital Base: ${rk.get('capital', 100_000):,.0f} · Risk Profile: `{rk.get('risk_profile', 'moderate')}` · "
            f"Market Regime: `{reg.get('regime', 'normal')}` (Exposure Gate `{reg.get('exposure_multiplier', 1.0)}x`)*",
            "",
            "| Risk / Position Metric | Value |",
            "| :--- | ---: |",
            f"| Recommended Action | **{sz.get('action', 'FLAT')}** |",
            f"| Target Portfolio Weight | **{_pct(sz.get('target_weight'))}** (Max cap {_pct(sz.get('max_allowed_weight'))}) |",
            f"| Target Allocation / Shares | **${sz.get('dollar_allocation', 0):,.2f}** (`{sz.get('target_shares', 0)}` shares) |",
            f"| Scaling Multipliers | Confidence `{mults.get('confidence')}x` × Firewall `{mults.get('risk_firewall')}x` × Regime `{mults.get('market_regime')}x` |",
            f"| Hard Stop-Loss Reference | **${sz.get('stop_loss_price', 0):,.2f}** ({_pct(-sz.get('stop_distance_pct', 0))}) |",
            f"| 5-Day Historical VaR (95% / 99%) | {100 * rm.get('var95_5d_pct', 0):.2f}% / {100 * rm.get('var99_5d_pct', 0):.2f}% (${sz.get('position_var95_5d_usd', 0):,.2f}) |",
            f"| 5-Day Expected Shortfall (CVaR 95%) | {100 * rm.get('cvar95_5d_pct', 0):.2f}% (${sz.get('position_cvar95_5d_usd', 0):,.2f}) |",
            f"| Annualized Realised Volatility (60d) | {100 * rm.get('ann_volatility', 0):.1f}% (20d/60d ratio `{rm.get('vol_ratio_20_60', 1.0):.2f}x`) |",
        ]
        if rk.get("firewall_rules"):
            lines.append("")
            lines.append("### Firewall Rule Checks")
            for r in rk["firewall_rules"]:
                status = "TRIGGERED" if r["triggered"] else "PASS"
                lines.append(f"- **[{status}]** `{r['rule']}` (`{r['effect']}`): {r['detail']}")

    if result.get("key_drivers") or result.get("key_risks"):
        lines += ["", "## 4. Key Drivers & Key Risks", "", "### Supporting Drivers"]
        for d in result.get("key_drivers") or []:
            lines.append(f"- {d}")
        lines += ["", "### Principal Risks"]
        for r in result.get("key_risks") or []:
            lines.append(f"- {r}")

    if result.get("debate"):
        lines += ["", "## 5. Bull vs. Bear Agent Debate Summary"]
        for turn in result["debate"]:
            who = "Explanation Agent (For)" if turn["agent"] == "explanation" else "Risk Agent (Against)"
            lines.append(f"- **Round {turn['round']} — {who}**: {turn['summary']}")

    ext = result.get("external_context") or ev.get("external_context") or {}
    if ext and (ext.get("macro_news") or ext.get("sector_news") or ext.get("related_companies")):
        lines += ["", "## 6. External Context: Macro/Sector Policy & Supply-Chain/Peer Spillover"]
        if ext.get("sector_news") or ext.get("macro_news"):
            lines.append("")
            lines.append(f"### Macro & Sector Policy ({ext.get('sector_name') or 'GICS Sector'} / MACRO)")
            for item in (ext.get("sector_news") or [])[:3]:
                lines.append(f"- **[SECTOR · {item.get('date')}]** {item.get('heading')}")
            for item in (ext.get("macro_news") or [])[:3]:
                lines.append(f"- **[MACRO · {item.get('date')}]** {item.get('heading')}")
        rels = ext.get("related_companies") or []
        if rels:
            lines += [
                "",
                "### Supply-Chain, Partner & Competitor Movers (7-Day News & 5-Day Return)",
                "",
                "| Ticker | Company | Relation | 5-Day Return | Latest 7-Day Headline |",
                "| :--- | :--- | :--- | ---: | :--- |",
            ]
            for r in rels:
                mv = _pct(r.get("ret_5d"), 1) + (" **[NOTABLE]**" if r.get("notable_move") else "")
                hl = ((r.get("recent_news") or [{}])[0].get("heading") or "No 7d headlines").replace("|", "/")
                lines.append(f"| `{r['ticker']}` | {r.get('name', r['ticker'])} | `{r['relation']}` | {mv} | {hl[:90]} |")

    if ev.get("sources"):
        comp_src = [s for s in ev["sources"] if (s.get("evidence_scope") or "company") == "company"]
        ext_src = [s for s in ev["sources"] if (s.get("evidence_scope") or "company") != "company"]
        lines += ["", "## 7. Cited Sources (Point-in-Time Verified)"]
        if comp_src:
            lines += ["", "### Company-Specific Evidence"]
            for s in comp_src:
                loc = f"{s.get('form')} ({s.get('date')}) — {s.get('heading') or s.get('section') or ''}"
                link = f" · [Link]({s['url']})" if s.get("url") else ""
                lines.append(f"- **[{s['n']}]** [Company] {s.get('ticker')} {loc}{link}")
        if ext_src:
            lines += ["", "### External Context (Macro, Sector & Supply-Chain/Peer Evidence)"]
            for s in ext_src:
                scope_tag = str(s.get("evidence_scope", "external")).upper()
                loc = f"{s.get('form')} ({s.get('date')}) — {s.get('heading') or s.get('section') or ''}"
                link = f" · [Link]({s['url']})" if s.get("url") else ""
                lines.append(f"- **[{s['n']}]** [External: {scope_tag}] {s.get('ticker')} {loc}{link}")

    lines += ["", "---", f"*{result.get('disclaimer', 'For educational purposes only. Not investment advice.')}*"]
    return "\n".join(lines)
