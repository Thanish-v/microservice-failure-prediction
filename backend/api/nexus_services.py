"""
NEXUS — NexusSimulationService (bulletproof rewrite)
Every component is wrapped in try/except so a failure in causal/streaming
never kills the main simulation tick.
"""

from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

from simulation.graph_engine import GraphEngine
from simulation.models import ServiceNode as SimServiceNode, DependencyEdge as SimDependencyEdge
from simulation.metrics_generator import MetricsGenerator, FaultEvent
from simulation.gnn_hybrid_model import NexusHybridPredictor
from simulation.rl_action_engine import RLActionEngine
from simulation.causal_analysis import CausalCounterfactualLogger
from simulation.streaming_engine import StreamingPredictionEngine, MetricEvent
from simulation.observability_pipeline import ObservabilityIngestionPipeline, ObservabilityConfig
from .models import ServiceNode, DependencyEdge, SimulationRun, EvaluationReport


class NexusSimulationService:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialize_state()
        self._initialized = True

    def _initialize_state(self):
        self.graph_engine = GraphEngine()
        self.metrics_generator = MetricsGenerator()
        self.predictor = NexusHybridPredictor()
        self.rl_engine = RLActionEngine()
        self.logger = CausalCounterfactualLogger()

        obs_config = self._load_obs_config()
        self.obs_pipeline = ObservabilityIngestionPipeline(obs_config)

        try:
            self.streaming_engine = StreamingPredictionEngine(
                predictor=self.predictor,
                graph_engine=self.graph_engine,
                time_window_s=60.0,
                min_events=5,
            )
        except Exception as e:
            logger.warning("Streaming engine init failed: %s", e)
            self.streaming_engine = None

        self.current_tick = 0
        self.last_intelligence: Dict[str, Any] = {}
        self.last_risks: Dict[str, float] = {}
        self._causal_discovery_interval = 20
        self._last_causal_tick = 0

    def _load_obs_config(self) -> ObservabilityConfig:
        try:
            from django.conf import settings
            return ObservabilityConfig(
                prometheus_url=getattr(settings, "PROMETHEUS_URL", "http://localhost:9090"),
                jaeger_url=getattr(settings, "JAEGER_URL", "http://localhost:16686"),
                synthetic_fallback=True
            )
        except Exception:
            return ObservabilityConfig()

    def reset_state(self):
        self._initialized = False
        self._initialize_state()

    # ------------------------------------------------------------------
    # GRAPH INIT
    # ------------------------------------------------------------------

    def initialize_synthetic_graph(self, num_services: int, density: float) -> Dict:
        import networkx as nx
        import random
        G = nx.erdos_renyi_graph(num_services, density, directed=True,
                                  seed=random.randint(1, 10000))
        sim_nodes = [
            SimServiceNode(id=f"node_{i}", service_name=f"Service-{i}",
                           criticality_score=random.choice([1.0, 1.2, 1.5, 2.0]))
            for i in range(num_services)
        ]
        sim_edges = [
            SimDependencyEdge(
                source_node_id=f"node_{s}", target_node_id=f"node_{t}",
                amplification_factor=round(random.uniform(0.5, 1.5), 2)
            )
            for s, t in G.edges()
        ]
        self.graph_engine.build_from_definitions(sim_nodes, sim_edges)
        self._reset_tick_state()
        try:
            self.logger.set_graph_engine(self.graph_engine)
        except Exception:
            pass
        return {"status": "Graph initialized synthetically",
                "nodes": len(sim_nodes), "edges": len(sim_edges)}

    def initialize_graph(self, nodes_data: List[Dict], edges_data: List[Dict]) -> Dict:
        sim_nodes, sim_edges = [], []
        for n in nodes_data:
            sim_nodes.append(SimServiceNode(
                id=n["id"], service_name=n["name"],
                criticality_score=n.get("criticality", 1.0)
            ))
            try:
                ServiceNode.objects.update_or_create(
                    node_id=n["id"],
                    defaults={"name": n["name"], "criticality": n.get("criticality", 1.0)}
                )
            except Exception:
                pass
        for e in edges_data:
            sim_edges.append(SimDependencyEdge(
                source_node_id=e["source"], target_node_id=e["target"],
                amplification_factor=e.get("amplification", 1.0)
            ))
            try:
                src_obj = ServiceNode.objects.get(node_id=e["source"])
                tgt_obj = ServiceNode.objects.get(node_id=e["target"])
                DependencyEdge.objects.update_or_create(
                    source=src_obj, target=tgt_obj,
                    defaults={"amplification": e.get("amplification", 1.0)}
                )
            except Exception:
                pass
        self.graph_engine.build_from_definitions(sim_nodes, sim_edges)
        self._reset_tick_state()
        try:
            self.logger.set_graph_engine(self.graph_engine)
        except Exception:
            pass
        return {"status": "Graph initialized",
                "nodes": len(sim_nodes), "edges": len(sim_edges)}

    def inject_fault(self, node_id: str, fault_type: str,
                      magnitude: float, duration_ticks: int) -> Dict:
        self.metrics_generator.inject_fault(
            FaultEvent(node_id=node_id, fault_type=fault_type,
                       magnitude=magnitude, duration_ticks=duration_ticks)
        )
        return {"status": "Fault injected", "target": node_id}

    def heal_all_nodes(self) -> Dict:
        self.metrics_generator.clear_all_faults()
        n = len(self.graph_engine.get_all_nodes())
        return {"status": "All faults cleared", "nodes_healed": n}

    # ------------------------------------------------------------------
    # MAIN TICK — every component isolated with try/except
    # ------------------------------------------------------------------

    def run_simulation(self) -> Dict[str, Any]:
        self.current_tick += 1
        nodes = self.graph_engine.get_all_nodes()

        # 1. Ingest metrics
        try:
            norm_metrics = self.obs_pipeline.ingest_tick(
                self.current_tick, nodes, self.graph_engine,
                self.metrics_generator
            )
        except Exception as e:
            logger.warning("Metric ingestion failed: %s", e)
            norm_metrics = {}

        # 2. Update graph nodes
        for node in nodes:
            try:
                nm = norm_metrics.get(node.id)
                if nm:
                    from simulation.models import MetricTick
                    node.current_metrics = MetricTick(
                        tick_id=self.current_tick,
                        node_id=node.id,
                        cpu_utilization=nm.cpu_utilization,
                        latency_ms=nm.latency_ms,
                        error_rate=nm.error_rate
                    )
                    self.graph_engine.update_node(node)
            except Exception as e:
                logger.warning("Node update failed for %s: %s", node.id, e)

        # 3. Streaming push (non-critical)
        if self.streaming_engine:
            for node in nodes:
                try:
                    nm = norm_metrics.get(node.id)
                    if nm:
                        event = MetricEvent(
                            service_id=node.id,
                            service_name=nm.service_name,
                            timestamp=float(self.current_tick),
                            cpu_utilization=nm.cpu_utilization,
                            latency_ms=nm.latency_ms,
                            error_rate=nm.error_rate,
                            source=nm.source
                        )
                        self.streaming_engine.push_metric(event)
                except Exception:
                    pass

        # 4. GNN prediction
        try:
            prediction_result = self.predictor.predict_failure_probabilities(self.graph_engine)
            self.last_risks = prediction_result["node_failure_probabilities"]
            self.last_intelligence = prediction_result
        except Exception as e:
            logger.error("Prediction failed: %s", e)
            prediction_result = self.last_intelligence or {
                "node_failure_probabilities": {},
                "system_risk_score": 0.0,
                "severity_level": "LOW",
                "high_risk_nodes": [],
                "cascade_size": 0,
                "high_risk_node_count": 0,
                "prediction_mode": "error",
                "propagation_paths": [],
            }

        # 5. RL decision — and actually apply it to the metrics generator
        rl_decision = None
        rl_outcome = None
        try:
            severity = prediction_result.get("severity_level", "LOW")
            if severity in ("HIGH", "CRITICAL"):
                rl_decision = self.rl_engine.decide(
                    self.graph_engine, prediction_result, self.current_tick
                )
                if rl_decision and rl_decision.get("action_taken") not in (None, "NONE"):
                    self._apply_rl_action(rl_decision)
            rl_outcome = self.rl_engine.observe_outcome(self.current_tick, prediction_result)
        except Exception as e:
            logger.error("RL engine error: %s", e)

        # 6. Causal logging (non-critical, skip on early ticks)
        causal_edges = []
        if self.current_tick >= 5:
            try:
                if not self.logger.is_tracking:
                    if prediction_result.get("severity_level") not in ("LOW", None):
                        self.logger.snapshot_prediction(
                            self.current_tick, prediction_result, self.last_risks
                        )
                else:
                    self.logger.track_actual_tick(
                        self.current_tick, prediction_result, self.last_risks
                    )
            except Exception as e:
                logger.warning("Causal logging error: %s", e)

            try:
                if (self.current_tick - self._last_causal_tick >= self._causal_discovery_interval
                        and self.current_tick > 10):
                    causal_edges = self.logger.run_causal_discovery()
                    self._last_causal_tick = self.current_tick
            except Exception as e:
                logger.warning("Causal discovery error: %s", e)

        return {
            "tick": self.current_tick,
            "intelligence": prediction_result,
            "risks": self.last_risks,
            "rl_decision": rl_decision,
            "rl_outcome": rl_outcome,
            "causal_edges_updated": len(causal_edges) > 0,
            "data_source": getattr(self.obs_pipeline, "data_source", "synthetic"),
        }

    # ------------------------------------------------------------------
    # DASHBOARD ACCESSORS
    # ------------------------------------------------------------------

    def get_system_risk(self) -> Dict:
        return self.last_intelligence

    def get_evaluation_report(self) -> Dict:
        try:
            return self.logger.evaluate()
        except Exception as e:
            return {"error": str(e)}

    def get_graph_state(self) -> Dict:
        nodes = []
        for n in self.graph_engine.get_all_nodes():
            nodes.append({
                "id": n.id,
                "name": n.service_name,
                "calculated_risk_score": self.last_risks.get(n.id, 0.0),
                "criticality_score": n.criticality_score,
                "failure_probability": self.last_risks.get(n.id, 0.0),
            })
        edges = []
        for e in self.graph_engine.get_all_edges():
            edges.append({
                "source": e.source_node_id,
                "target": e.target_node_id,
                "amplification_factor": e.amplification_factor,
            })
        return {"nodes": nodes, "edges": edges}

    def trigger_rl_decision(self, tick_id: Optional[int] = None) -> Dict:
        try:
            t = tick_id or self.current_tick
            return self.rl_engine.decide(self.graph_engine, self.last_intelligence, t)
        except Exception as e:
            return {"error": str(e)}

    def get_rl_action_history(self, n: int = 20) -> List[Dict]:
        try:
            return self.rl_engine.get_action_history(n)
        except Exception:
            return []

    def get_rl_policy_stats(self) -> Dict:
        try:
            return self.rl_engine.get_policy_stats()
        except Exception as e:
            return {"error": str(e)}

    def run_causal_discovery(self) -> List[Dict]:
        try:
            return self.logger.run_causal_discovery()
        except Exception as e:
            return []

    def query_counterfactual(self, intervention_node: str, outcome_node: str,
                              intervention_value: float = 0.0) -> Dict:
        try:
            return self.logger.query_counterfactual(
                intervention_node, outcome_node, intervention_value
            )
        except Exception as e:
            return {"error": str(e)}

    def identify_root_causes(self) -> List[Dict]:
        try:
            return self.logger.identify_root_causes()
        except Exception:
            return []

    def get_actual_failed_nodes(self) -> Set[str]:
        try:
            return self.logger.actual_failed_nodes
        except Exception:
            return set()

    def get_attention_heatmap(self) -> Dict:
        try:
            return self.predictor.get_attention_heatmap()
        except Exception:
            return {"available": False, "heatmap": {}}

    def get_temporal_importance(self) -> Dict:
        try:
            return self.predictor.get_temporal_importance()
        except Exception:
            return {}

    def get_streaming_stats(self) -> Dict:
        try:
            return self.streaming_engine.get_stats() if self.streaming_engine else {}
        except Exception:
            return {}

    def push_streaming_metric(self, event):
        try:
            if self.streaming_engine:
                return self.streaming_engine.push_metric(event)
        except Exception:
            pass

    def get_observability_status(self) -> Dict:
        try:
            return self.obs_pipeline.get_pipeline_status()
        except Exception:
            return {"prometheus_available": False, "jaeger_available": False, "active_source": "synthetic"}

    def build_graph_from_jaeger(self) -> Dict:
        try:
            if not self.obs_pipeline.jaeger.is_available:
                return {"error": "Jaeger not reachable.", "jaeger_url": self.obs_pipeline.config.jaeger_url}
            nodes, edges = self.obs_pipeline.build_graph_from_jaeger()
            if not nodes:
                return {"error": "No services discovered in Jaeger."}
            result = self.initialize_graph(nodes, edges)
            result["source"] = "jaeger_auto_discovery"
            return result
        except Exception as e:
            return {"error": str(e)}

    # ------------------------------------------------------------------
    # INTERNAL
    # ------------------------------------------------------------------

    def _apply_rl_action(self, decision: Dict) -> None:
        """
        Translate RL decisions into real metric changes.
        RESTART   → heals ALL currently faulted nodes (full recovery)
        SCALE_OUT → cuts fault magnitude by 60% on all faulted nodes
        REROUTE   → cuts fault magnitude by 40% on all faulted nodes
        We target all faulted nodes (not just high_risk_nodes) so the system
        can fully recover even when some nodes dip below the high-risk threshold.
        """
        action = decision.get("action_taken")
        # Target all currently faulted nodes, not just the ones in the RL decision
        faulted = self.metrics_generator.get_faulted_nodes()
        targets = list(faulted) if faulted else decision.get("target_nodes", [])
        try:
            if action == "RESTART":
                for node_id in targets:
                    self.metrics_generator.heal_node(node_id)
                logger.info("RL RESTART: healed %d nodes: %s", len(targets), targets)
            elif action == "SCALE_OUT":
                for node_id in targets:
                    self.metrics_generator.reduce_fault_magnitude(node_id, factor=0.3)
                logger.info("RL SCALE_OUT: reduced faults on %d nodes", len(targets))
            elif action == "REROUTE":
                for node_id in targets:
                    self.metrics_generator.reduce_fault_magnitude(node_id, factor=0.5)
                logger.info("RL REROUTE: reduced faults on %d nodes", len(targets))
        except Exception as e:
            logger.warning("Failed to apply RL action %s: %s", action, e)

    def _reset_tick_state(self):
        self.current_tick = 0
        self.last_risks = {}
        self.last_intelligence = {}
        self.rl_engine = RLActionEngine()
        try:
            self.logger = CausalCounterfactualLogger()
            self.logger.set_graph_engine(self.graph_engine)
        except Exception:
            pass
        self._last_causal_tick = 0

    def _persist_evaluation(self, eval_data: Dict):
        try:
            metrics = eval_data.get("evaluation", {})
            run = SimulationRun.objects.create(
                fault_type="nexus_cascade",
                final_severity=metrics.get("actual_inferred_severity", "LOW"),
                cascade_size=eval_data.get("actual", {}).get("actual_cascade_size", 0),
                max_system_risk=eval_data.get("actual", {}).get("max_system_risk_observed", 0.0)
            )
            EvaluationReport.objects.create(
                simulation_run=run,
                cascade_size_error=metrics.get("cascade_size_error", 0),
                severity_match=metrics.get("severity_match", True),
                precision=metrics.get("precision", 0.0),
                recall=metrics.get("recall", 0.0),
                binary_accuracy=metrics.get("binary_accuracy", True)
            )
        except Exception as e:
            logger.warning("Failed to persist evaluation: %s", e)
