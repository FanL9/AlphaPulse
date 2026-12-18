"""Operations layer shared by the web app, the updater, the Qlib engine and the daily Windows task.

    ops.store     SQLite registry of background jobs and alerts (data/ops/ops.db)
    ops.jobs      track(): one context manager that registers a job, waits for free memory and records the outcome

Only the standard library and psutil are used, so both virtual environments can import it.
"""
