"""
===============================================================================
NEXUS — settings_nexus.py
===============================================================================

Add the following block to your existing backend/core/settings.py:

    from .settings_nexus import *   # noqa: F401,F403

Or copy-paste the relevant sections directly.

This module is a safe-to-import settings extension — it only adds new keys
and does NOT override any existing Django settings.
===============================================================================
"""

import os

# ---------------------------------------------------------------------------
# Observability backends
# ---------------------------------------------------------------------------

#: Prometheus HTTP API root.  Set PROMETHEUS_URL env var in production.
PROMETHEUS_URL: str = os.environ.get("PROMETHEUS_URL", "http://localhost:9090")

#: Jaeger HTTP API root.  Set JAEGER_URL env var in production.
JAEGER_URL: str = os.environ.get("JAEGER_URL", "http://localhost:16686")

#: Fall back to synthetic metric generation when Prometheus is unavailable.
OBSERVABILITY_SYNTHETIC_FALLBACK: bool = True

# ---------------------------------------------------------------------------
# Kafka streaming (optional — asyncio queue used when Kafka is absent)
# ---------------------------------------------------------------------------

#: Kafka bootstrap servers.  Comma-separated for multiple brokers.
KAFKA_BOOTSTRAP_SERVERS: str = os.environ.get(
    "KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"
)

NEXUS_KAFKA_TOPICS: dict = {
    "metrics":     "nexus.service.metrics",
    "predictions": "nexus.failure.predictions",
    "alerts":      "nexus.alerts",
}

# ---------------------------------------------------------------------------
# Model storage
# ---------------------------------------------------------------------------

import pathlib

NEXUS_MODEL_DIR: pathlib.Path = pathlib.Path(
    os.environ.get("NEXUS_MODEL_DIR", "/tmp/nexus_models")
)
NEXUS_MODEL_DIR.mkdir(parents=True, exist_ok=True)

NEXUS_GNN_MODEL_PATH: pathlib.Path = NEXUS_MODEL_DIR / "gnn_hybrid.pt"
NEXUS_SKLEARN_MODEL_PATH: pathlib.Path = NEXUS_MODEL_DIR / "sklearn_fallback.pkl"

# ---------------------------------------------------------------------------
# Alert webhook (optional)
# ---------------------------------------------------------------------------

#: POST target for HIGH/CRITICAL alerts.  Leave empty to disable.
NEXUS_ALERT_WEBHOOK_URL: str = os.environ.get("NEXUS_ALERT_WEBHOOK_URL", "")

# ---------------------------------------------------------------------------
# Causal discovery schedule
# ---------------------------------------------------------------------------

#: Number of simulation ticks between automatic Granger / SCM discovery runs.
NEXUS_CAUSAL_DISCOVERY_INTERVAL: int = int(
    os.environ.get("NEXUS_CAUSAL_DISCOVERY_INTERVAL", "20")
)
