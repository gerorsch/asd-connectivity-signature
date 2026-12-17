"""Minimal MLflow tracking wrapper (PR-01) — local file store, no cloud/account."""
from __future__ import annotations

import subprocess
from contextlib import contextmanager
from typing import Optional


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


@contextmanager
def track(experiment: str, run_name: Optional[str] = None,
          uri: str = "sqlite:///mlflow.db", params: Optional[dict] = None):
    """Context manager: opens an MLflow run, logs params + git SHA. Yields the run for metrics.

    Usage:
        with track("asd-loso", "smoke", params=cfg) as run:
            run.log_metric("auc", 0.7)
    """
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("git_sha", _git_sha())
        if params:
            # flatten one level so MLflow accepts scalar params
            flat = {k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                    for k, v in dict(params).items()}
            mlflow.log_params(flat)

        class _Run:
            def log_metric(self, k, v, step=None):
                mlflow.log_metric(k, float(v), step=step)

            def log_params(self, d):
                mlflow.log_params({k: str(v) for k, v in d.items()})

        yield _Run()
