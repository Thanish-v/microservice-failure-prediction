"""
===============================================================================
NEXUS — Extended Django API Views
===============================================================================

Augments the existing views.py with new endpoints for:
  - GNN prediction + attention heatmap
  - RL action history + policy stats
  - Causal discovery + counterfactual queries
  - Streaming pipeline status + metric push
  - Observability pipeline status (Prometheus/Jaeger health)

All new endpoints follow the same REST conventions as the original API.
Add these to backend/api/urls.py:
  path('api/gnn/predict/', GNNPredictView.as_view()),
  path('api/gnn/attention/', AttentionHeatmapView.as_view()),
  path('api/rl/decide/', RLDecisionView.as_view()),
  path('api/rl/history/', RLActionHistoryView.as_view()),
  path('api/rl/policy/', RLPolicyStatsView.as_view()),
  path('api/causal/discover/', CausalDiscoveryView.as_view()),
  path('api/causal/counterfactual/', CounterfactualQueryView.as_view()),
  path('api/causal/root-causes/', RootCauseView.as_view()),
  path('api/streaming/status/', StreamingStatusView.as_view()),
  path('api/streaming/push/', StreamingPushView.as_view()),
  path('api/observability/status/', ObservabilityStatusView.as_view()),
  path('api/observability/build-graph/', BuildGraphFromJaegerView.as_view()),
===============================================================================
"""

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status

# ---------------------------------------------------------------------------
# Import upgraded service layer (NexusSimulationService)
# ---------------------------------------------------------------------------
from .nexus_services import NexusSimulationService

nexus_service = NexusSimulationService()


# ===========================================================================
# GNN Prediction Endpoints
# ===========================================================================

class GNNPredictView(APIView):
    """
    POST /api/gnn/predict/
    Runs one GNN inference cycle (equivalent to run_simulation but returns
    full GNN output including attention availability flag).
    """
    def post(self, request):
        try:
            result = nexus_service.run_simulation()
            # Augment with GNN-specific fields
            result["gnn_cascade_estimate"] = result.get("intelligence", {}).get(
                "gnn_cascade_estimate", 0
            )
            result["attention_available"] = result.get("intelligence", {}).get(
                "attention_available", False
            )
            result["prediction_mode"] = result.get("intelligence", {}).get(
                "prediction_mode", "cold_start"
            )
            return Response(result, status=status.HTTP_200_OK)
        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class AttentionHeatmapView(APIView):
    """
    GET /api/gnn/attention/
    Returns the GAT attention weights for the last prediction cycle.

    Response:
        {
          "heatmap": {node_id: {neighbor_id: attention_weight}},
          "temporal_importance": {node_id: [w_t0, ..., w_tT]},
          "available": bool
        }
    """
    def get(self, request):
        try:
            heatmap = nexus_service.get_attention_heatmap()
            temporal = nexus_service.get_temporal_importance()
            return Response({
                "heatmap": heatmap,
                "temporal_importance": temporal,
                "available": len(heatmap) > 0,
            }, status=status.HTTP_200_OK)
        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# ===========================================================================
# RL Action Engine Endpoints
# ===========================================================================

class RLDecisionView(APIView):
    """
    POST /api/rl/decide/
    Triggers the RL engine to evaluate and potentially take a remediation action.
    Called automatically by NexusSimulationService.run_simulation() for HIGH/CRITICAL severity,
    but can also be triggered manually for testing.
    """
    def post(self, request):
        try:
            tick_id = request.data.get("tick_id", nexus_service.current_tick)
            decision = nexus_service.trigger_rl_decision(tick_id)
            return Response(decision, status=status.HTTP_200_OK)
        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class RLActionHistoryView(APIView):
    """
    GET /api/rl/history/?n=20
    Returns the last N RL remediation decisions for the dashboard panel.
    """
    def get(self, request):
        try:
            n = int(request.query_params.get("n", 20))
            history = nexus_service.get_rl_action_history(n)
            return Response({"history": history, "count": len(history)},
                            status=status.HTTP_200_OK)
        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class RLPolicyStatsView(APIView):
    """
    GET /api/rl/policy/
    Returns LinUCB policy diagnostics for research/debugging.
    """
    def get(self, request):
        try:
            stats = nexus_service.get_rl_policy_stats()
            return Response(stats, status=status.HTTP_200_OK)
        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# ===========================================================================
# Causal Analysis Endpoints
# ===========================================================================

class CausalDiscoveryView(APIView):
    """
    POST /api/causal/discover/
    Runs causal structure discovery on accumulated metric time-series.
    Returns discovered causal edges with Granger p-values.

    Should be called periodically (every 20-50 ticks) not on every tick.
    """
    def post(self, request):
        try:
            edges = nexus_service.run_causal_discovery()
            return Response({
                "causal_edges": edges,
                "n_edges": len(edges),
                "significant_edges": [e for e in edges if e.get("is_significant")],
            }, status=status.HTTP_200_OK)
        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class CounterfactualQueryView(APIView):
    """
    POST /api/causal/counterfactual/
    Answers: "What would have happened to outcome_node if intervention_node
              had been healthy/failed?"

    Request body:
        {
          "intervention_node": "node_3",
          "outcome_node": "node_7",
          "intervention_value": 0.0    // 0=healthy, 1=failed
        }
    """
    def post(self, request):
        intervention_node = request.data.get("intervention_node")
        outcome_node = request.data.get("outcome_node")
        intervention_value = float(request.data.get("intervention_value", 0.0))

        if not intervention_node or not outcome_node:
            return Response(
                {"error": "intervention_node and outcome_node are required"},
                status=status.HTTP_400_BAD_REQUEST
            )
        try:
            result = nexus_service.query_counterfactual(
                intervention_node, outcome_node, intervention_value
            )
            return Response(result, status=status.HTTP_200_OK)
        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class RootCauseView(APIView):
    """
    GET /api/causal/root-causes/
    Returns ranked root cause candidates for the most recent failure event.
    """
    def get(self, request):
        try:
            causes = nexus_service.identify_root_causes()
            return Response({
                "root_causes": causes,
                "event_nodes": list(nexus_service.get_actual_failed_nodes()),
            }, status=status.HTTP_200_OK)
        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# ===========================================================================
# Streaming Pipeline Endpoints
# ===========================================================================

class StreamingStatusView(APIView):
    """
    GET /api/streaming/status/
    Returns streaming engine health: queue depth, inference count, tracked services.
    """
    def get(self, request):
        try:
            stats = nexus_service.get_streaming_stats()
            return Response(stats, status=status.HTTP_200_OK)
        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class StreamingPushView(APIView):
    """
    POST /api/streaming/push/
    Manually push a metric event into the streaming pipeline.
    Used for testing or for integrations that push rather than Prometheus pulling.

    Request body:
        {
          "service_id": "node_2",
          "service_name": "Payment Service",
          "cpu_utilization": 0.92,
          "latency_ms": 850.0,
          "error_rate": 0.12
        }
    """
    def post(self, request):
        try:
            import time
            from simulation.streaming_engine import MetricEvent
            event = MetricEvent(
                service_id=request.data.get("service_id", "unknown"),
                service_name=request.data.get("service_name", "unknown"),
                timestamp=float(request.data.get("timestamp", time.time())),
                cpu_utilization=float(request.data.get("cpu_utilization", 0.0)),
                latency_ms=float(request.data.get("latency_ms", 50.0)),
                error_rate=float(request.data.get("error_rate", 0.0)),
                source="manual"
            )
            pred = nexus_service.push_streaming_metric(event)
            return Response({
                "accepted": True,
                "inference_triggered": pred is not None,
                "prediction": {
                    "system_risk": pred.system_risk,
                    "severity": pred.severity,
                    "high_risk_services": pred.high_risk_services,
                } if pred else None
            }, status=status.HTTP_202_ACCEPTED)
        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# ===========================================================================
# Observability Pipeline Endpoints
# ===========================================================================

class ObservabilityStatusView(APIView):
    """
    GET /api/observability/status/
    Returns connectivity status of Prometheus and Jaeger.
    """
    def get(self, request):
        try:
            obs_status = nexus_service.get_observability_status()
            return Response(obs_status, status=status.HTTP_200_OK)
        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class BuildGraphFromJaegerView(APIView):
    """
    POST /api/observability/build-graph/
    Auto-builds the service dependency graph from Jaeger traces.
    Replaces manual graph initialization for production deployments.
    """
    def post(self, request):
        try:
            result = nexus_service.build_graph_from_jaeger()
            if result.get("error"):
                return Response(result, status=status.HTTP_503_SERVICE_UNAVAILABLE)
            return Response(result, status=status.HTTP_201_CREATED)
        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class HealAllView(APIView):
    """POST /api/fault/heal-all/ — clears all active faults instantly (used by Simulation Mode exit)"""
    def post(self, request):
        try:
            result = nexus_service.heal_all_nodes()
            return Response(result)
        except Exception as e:
            return Response({"error": str(e)}, status=500)
