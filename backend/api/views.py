"""
===============================================================================
NEXUS — api/views.py  (upgraded)
===============================================================================

Original Django REST views, now backed by NexusSimulationService instead of
the old SimulationService.  All original endpoint contracts are preserved so
the existing frontend continues to work without changes.

Endpoint → View mapping (unchanged):
  POST /api/graph/init/          InitializeGraphView
  GET  /api/graph/               GetGraphStateView
  POST /api/simulation/run/      RunSimulationView
  POST /api/fault/inject/        InjectFaultView
  GET  /api/evaluation/          GetEvaluationReportView
===============================================================================
"""

from __future__ import annotations

import logging

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status

from .nexus_services import NexusSimulationService

logger = logging.getLogger(__name__)

# Singleton — shared across all views
_svc = NexusSimulationService()


# ---------------------------------------------------------------------------
# Graph initialisation
# ---------------------------------------------------------------------------

class InitializeGraphView(APIView):
    """
    POST /api/graph/init/

    Body (option A — synthetic):
        { "num_services": 10, "density": 0.35 }

    Body (option B — explicit):
        {
          "nodes": [{"id":"n1","name":"api-gateway","criticality":1.5}, ...],
          "edges": [{"source":"n1","target":"n2","amplification":1.2}, ...]
        }
    """

    def post(self, request):
        data = request.data

        if "nodes" in data and "edges" in data:
            result = _svc.initialize_graph(data["nodes"], data["edges"])
        else:
            num_services = int(data.get("num_services", 8))
            density = float(data.get("density", 0.3))
            result = _svc.initialize_synthetic_graph(num_services, density)

        return Response(result, status=status.HTTP_201_CREATED)


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class GetGraphStateView(APIView):
    """GET /api/graph/ — returns nodes + edges with current risk scores."""

    def get(self, request):
        return Response(_svc.get_graph_state())


# ---------------------------------------------------------------------------
# Simulation tick
# ---------------------------------------------------------------------------

class RunSimulationView(APIView):
    """
    POST /api/simulation/run/

    Advances the simulation by one tick.  Returns:
        {
          "tick": int,
          "intelligence": { system_risk_score, severity_level, node_failure_probabilities, ... },
          "risks": { node_id: float },
          "rl_decision": { ... } | null,
          "rl_outcome": { ... } | null,
          "causal_edges_updated": bool,
          "data_source": "synthetic" | "prometheus"
        }
    """

    def post(self, request):
        try:
            result = _svc.run_simulation()
            return Response(result)
        except Exception as exc:
            logger.exception("Simulation tick failed")
            return Response(
                {"error": str(exc)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


# ---------------------------------------------------------------------------
# Fault injection
# ---------------------------------------------------------------------------

class InjectFaultView(APIView):
    """
    POST /api/fault/inject/

    Body:
        {
          "target_node_id": "node_3",
          "fault_type": "cpu_spike",       // cpu_spike | latency_spike | error_burst
          "magnitude": 0.75,               // 0–1
          "duration_ticks": 8
        }
    """

    def post(self, request):
        data = request.data
        node_id = data.get("target_node_id")
        if not node_id:
            return Response(
                {"error": "target_node_id required"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        result = _svc.inject_fault(
            node_id=node_id,
            fault_type=data.get("fault_type", "cpu_spike"),
            magnitude=float(data.get("magnitude", 0.6)),
            duration_ticks=int(data.get("duration_ticks", 5)),
        )
        return Response(result)


# ---------------------------------------------------------------------------
# Evaluation report
# ---------------------------------------------------------------------------

class GetEvaluationReportView(APIView):
    """GET /api/evaluation/ — precision, recall, cascade error for last episode."""

    def get(self, request):
        return Response(_svc.get_evaluation_report())
