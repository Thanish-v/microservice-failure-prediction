"""
===============================================================================
NEXUS — URL Configuration
===============================================================================

Maps all REST endpoints for the NEXUS platform.

Original endpoints (unchanged):
  POST /api/graph/init/              — Initialize graph
  GET  /api/graph/                   — Get graph state
  POST /api/simulation/run/          — Single simulation tick
  POST /api/fault/inject/            — Inject a fault event
  GET  /api/evaluation/              — Evaluation report

New NEXUS endpoints:
  GNN / Attention:
    POST /api/gnn/predict/           — Run GNN prediction
    GET  /api/gnn/attention/         — Get attention heatmap + temporal importance

  Reinforcement Learning:
    POST /api/rl/decide/             — Force RL decision
    GET  /api/rl/history/            — Action history (?n=20)
    GET  /api/rl/policy/             — LinUCB policy statistics

  Causal Analysis:
    POST /api/causal/discover/       — Run Granger + SCM discovery
    POST /api/causal/counterfactual/ — Counterfactual query {intervention_node, outcome_node, intervention_value}
    GET  /api/causal/root-causes/    — Ranked root cause list

  Streaming:
    GET  /api/streaming/status/      — Streaming engine stats
    POST /api/streaming/push/        — Push a metric event

  Observability:
    GET  /api/observability/status/  — Prometheus / Jaeger connectivity
    POST /api/observability/build-graph/ — Auto-build graph from Jaeger traces
===============================================================================
"""

from django.urls import path

# ── Original views (backward compatible) ──────────────────────────────────────
from .views import (
    InitializeGraphView,
    GetGraphStateView,
    RunSimulationView,
    InjectFaultView,
    GetEvaluationReportView,
)

# ── New NEXUS views ────────────────────────────────────────────────────────────
from .nexus_views import (
    HealAllView,
    GNNPredictView,
    AttentionHeatmapView,
    RLDecisionView,
    RLActionHistoryView,
    RLPolicyStatsView,
    CausalDiscoveryView,
    CounterfactualQueryView,
    RootCauseView,
    StreamingStatusView,
    StreamingPushView,
    ObservabilityStatusView,
    BuildGraphFromJaegerView,
)

urlpatterns = [
    # ── Graph & simulation (original) ────────────────────────────────────────
    path("graph/init/",        InitializeGraphView.as_view(),       name="graph-init"),
    path("graph/",             GetGraphStateView.as_view(),          name="graph-state"),
    path("simulation/run/",    RunSimulationView.as_view(),          name="simulation-run"),
    path("fault/inject/",      InjectFaultView.as_view(),            name="fault-inject"),
    path("fault/heal-all/",    HealAllView.as_view(),                name="fault-heal-all"),
    path("evaluation/",        GetEvaluationReportView.as_view(),    name="evaluation"),

    # ── GNN / Attention ───────────────────────────────────────────────────────
    path("gnn/predict/",       GNNPredictView.as_view(),             name="gnn-predict"),
    path("gnn/attention/",     AttentionHeatmapView.as_view(),       name="gnn-attention"),

    # ── Reinforcement Learning ────────────────────────────────────────────────
    path("rl/decide/",         RLDecisionView.as_view(),             name="rl-decide"),
    path("rl/history/",        RLActionHistoryView.as_view(),        name="rl-history"),
    path("rl/policy/",         RLPolicyStatsView.as_view(),          name="rl-policy"),

    # ── Causal Analysis ───────────────────────────────────────────────────────
    path("causal/discover/",        CausalDiscoveryView.as_view(),       name="causal-discover"),
    path("causal/counterfactual/",  CounterfactualQueryView.as_view(),   name="causal-counterfactual"),
    path("causal/root-causes/",     RootCauseView.as_view(),             name="causal-root-causes"),

    # ── Streaming ─────────────────────────────────────────────────────────────
    path("streaming/status/",  StreamingStatusView.as_view(),        name="streaming-status"),
    path("streaming/push/",    StreamingPushView.as_view(),          name="streaming-push"),

    # ── Observability ─────────────────────────────────────────────────────────
    path("observability/status/",       ObservabilityStatusView.as_view(),     name="obs-status"),
    path("observability/build-graph/",  BuildGraphFromJaegerView.as_view(),    name="obs-build-graph"),
]
