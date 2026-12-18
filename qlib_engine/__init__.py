"""AlphaPulse AI × Microsoft Qlib Research Engine.

Isolated quantitative research engine providing:
  - US equity data adaptation (Tiingo / live store -> Qlib REG_US binary store)
  - Unified signal contract & dynamic CAPM alignment audit
  - Native Qlib backtesting engine (T close signal -> T+1 open execution)
  - Hard-constrained portfolio strategies (TopK, EW, InvVol, HRP, MVO)
  - YAML-driven Qlib Workflow & MLflow Recorder experiment management
  - Internal FastAPI service (:8001) consumed by the AlphaPulse API gateway
"""
from __future__ import annotations

__all__ = ["__version__"]
__version__ = "1.0.0"
