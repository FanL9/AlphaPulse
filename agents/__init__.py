"""Online agents of the prediction app (LangGraph). See agents/README.md.

    from agents import analyze
    analyze("NVDA", user_request="Evaluate AI demand vs China export risks for a $50k moderate allocation")
"""


def analyze(
    ticker: str,
    as_of=None,
    user_request: str | None = None,
    capital: float = 100_000.0,
    risk_profile: str = "moderate",
    on_event=None,
) -> dict:
    from agents.supervisor import analyze as _analyze  # imported on first use: loads the models and the store
    return _analyze(
        ticker,
        as_of=as_of,
        user_request=user_request,
        capital=capital,
        risk_profile=risk_profile,
        on_event=on_event,
    )
