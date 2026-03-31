"""
===============================================================================
NEXUS — Real Observability Ingestion Pipeline
===============================================================================

Replaces MetricsGenerator (synthetic data) with live pulls from:
  1. Prometheus HTTP API  — CPU, memory, latency, error rate metrics
  2. Jaeger HTTP API      — distributed traces → dependency graph extraction
  3. Hybrid mode          — falls back to synthetic if Prometheus unreachable

This module also exports:
  ObservabilityGraphBuilder   — auto-constructs the service dependency graph
                                 from Jaeger span parent-child relationships,
                                 eliminating the need to hand-define topology.
  MetricWindow                — sliding window of normalised feature vectors
                                 for feeding into the temporal attention encoder.

Prometheus PromQL queries used (configurable via settings):
  cpu_query       = 'rate(process_cpu_seconds_total{job=~".*"}[1m])'
  memory_query    = 'process_resident_memory_bytes{job=~".*"}'
  latency_query   = 'histogram_quantile(0.95, rate(http_request_duration_seconds_bucket[1m]))'
  error_query     = 'rate(http_requests_total{status=~"5.."}[1m]) / rate(http_requests_total[1m])'

Setup:
  # Run Prometheus locally (Docker):
  docker run -d -p 9090:9090 prom/prometheus

  # Run Jaeger all-in-one (Docker):
  docker run -d -p 16686:16686 -p 14268:14268 jaegertracing/all-in-one

  # Update settings.py:
  PROMETHEUS_URL = "http://localhost:9090"
  JAEGER_URL = "http://localhost:16686"
===============================================================================
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional requests import — graceful degradation
# ---------------------------------------------------------------------------
try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    _REQUESTS_AVAILABLE = True
except ImportError:
    _REQUESTS_AVAILABLE = False
    logger.warning("requests not installed — Prometheus/Jaeger ingestion disabled. "
                   "pip install requests")


# ===========================================================================
# Configuration dataclass
# ===========================================================================

@dataclass
class ObservabilityConfig:
    prometheus_url: str = "http://localhost:9090"
    jaeger_url: str = "http://localhost:16686"
    prometheus_timeout: float = 5.0       # seconds
    jaeger_timeout: float = 5.0
    window_seconds: int = 60              # metric aggregation window
    max_jaeger_services: int = 50
    max_jaeger_traces: int = 100
    synthetic_fallback: bool = True       # use MetricsGenerator if real data unavailable

    # PromQL templates (override per your instrumentation)
    cpu_query: str = (
        'rate(process_cpu_seconds_total{{job=~".*{service}.*"}}[1m])'
    )
    latency_query: str = (
        'histogram_quantile(0.95, sum(rate('
        'http_request_duration_seconds_bucket{{job=~".*{service}.*"}}[1m])) by (le))'
    )
    error_query: str = (
        'rate(http_requests_total{{job=~".*{service}.*",status=~"5.."}}[1m]) / '
        'rate(http_requests_total{{job=~".*{service}.*"}}[1m])'
    )
    memory_query: str = (
        'process_resident_memory_bytes{{job=~".*{service}.*"}}'
    )

    # Generic all-service queries (used for graph auto-discovery)
    all_cpu_query: str = 'rate(process_cpu_seconds_total[1m])'
    all_error_query: str = (
        'sum by (job) (rate(http_requests_total{status=~"5.."}[1m])) / '
        'sum by (job) (rate(http_requests_total[1m]))'
    )
    all_latency_query: str = (
        'histogram_quantile(0.95, sum by (job, le) '
        '(rate(http_request_duration_seconds_bucket[1m])))'
    )


# ===========================================================================
# HTTP client with retry + timeout
# ===========================================================================

def _make_http_session(timeout: float) -> Optional[Any]:
    if not _REQUESTS_AVAILABLE:
        return None
    session = requests.Session()
    retry = Retry(total=2, backoff_factor=0.3,
                  status_forcelist=[500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


# ===========================================================================
# Prometheus Client
# ===========================================================================

class PrometheusClient:
    """
    Pulls real-time metrics from a Prometheus instance via the HTTP API.

    All values are normalised to [0, 1] or physically meaningful ranges:
      cpu_utilization : fraction [0, 1]   (clamped at 1.0)
      latency_ms      : raw milliseconds
      error_rate      : fraction [0, 1]
      memory_bytes    : raw bytes (used for future features)
    """

    def __init__(self, config: ObservabilityConfig):
        self.config = config
        self._session = _make_http_session(config.prometheus_timeout)
        self._base = config.prometheus_url.rstrip("/")
        self._available = False
        self._check_connectivity()

    def _check_connectivity(self) -> None:
        if not _REQUESTS_AVAILABLE or self._session is None:
            return
        try:
            r = self._session.get(f"{self._base}/api/v1/status/runtimeinfo",
                                  timeout=2.0)
            self._available = r.status_code == 200
            if self._available:
                logger.info("Prometheus connected at %s", self._base)
        except Exception:
            logger.warning("Prometheus not reachable at %s — using synthetic fallback",
                           self._base)

    @property
    def is_available(self) -> bool:
        return self._available and self._session is not None

    def query_instant(self, promql: str) -> List[Dict]:
        """
        Executes an instant PromQL query, returns list of {metric, value} dicts.
        Returns [] on any error.
        """
        if not self.is_available:
            return []
        try:
            r = self._session.get(
                f"{self._base}/api/v1/query",
                params={"query": promql},
                timeout=self.config.prometheus_timeout
            )
            data = r.json()
            if data.get("status") == "success":
                return data["data"]["result"]
        except Exception as e:
            logger.debug("Prometheus query error: %s", e)
        return []

    def query_range(self, promql: str, start: float, end: float,
                    step: str = "15s") -> List[Dict]:
        """
        Executes a range PromQL query (time series), returns list of results.
        """
        if not self.is_available:
            return []
        try:
            r = self._session.get(
                f"{self._base}/api/v1/query_range",
                params={"query": promql, "start": start, "end": end, "step": step},
                timeout=self.config.prometheus_timeout
            )
            data = r.json()
            if data.get("status") == "success":
                return data["data"]["result"]
        except Exception as e:
            logger.debug("Prometheus range query error: %s", e)
        return []

    def get_all_service_metrics(self) -> Dict[str, Dict[str, float]]:
        """
        Pulls CPU, latency, error_rate for all discovered services in one batch.

        Returns:
            {service_name: {cpu: float, latency_ms: float, error_rate: float}}
        """
        metrics: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {"cpu": 0.0, "latency_ms": 50.0, "error_rate": 0.01}
        )

        # CPU
        for result in self.query_instant(self.config.all_cpu_query):
            svc = result["metric"].get("job", result["metric"].get("instance", "unknown"))
            try:
                val = float(result["value"][1])
                metrics[svc]["cpu"] = min(1.0, max(0.0, val))
            except (ValueError, IndexError):
                pass

        # Latency
        for result in self.query_instant(self.config.all_latency_query):
            svc = result["metric"].get("job", "unknown")
            try:
                val = float(result["value"][1])
                metrics[svc]["latency_ms"] = val * 1000  # seconds → ms
            except (ValueError, IndexError):
                pass

        # Error rate
        for result in self.query_instant(self.config.all_error_query):
            svc = result["metric"].get("job", "unknown")
            try:
                val = float(result["value"][1])
                metrics[svc]["error_rate"] = min(1.0, max(0.0, val))
            except (ValueError, IndexError):
                pass

        return dict(metrics)

    def get_metric_window(self, service_name: str,
                          window_seconds: int = 60) -> Dict[str, List[float]]:
        """
        Returns a time-series window for a specific service (for temporal encoder).

        Returns:
            {"cpu": [...], "latency_ms": [...], "error_rate": [...]}
            Each list has one value per 15-second step.
        """
        end = time.time()
        start = end - window_seconds
        result: Dict[str, List[float]] = {"cpu": [], "latency_ms": [], "error_rate": []}

        def _parse(raw_results, key, scale=1.0, clamp=None):
            for r in raw_results:
                if service_name.lower() in r["metric"].get("job", "").lower():
                    for _, v in r["values"]:
                        try:
                            val = float(v) * scale
                            if clamp:
                                val = min(clamp, max(0.0, val))
                            result[key].append(val)
                        except ValueError:
                            pass

        _parse(self.query_range(self.config.all_cpu_query, start, end), "cpu", clamp=1.0)
        _parse(self.query_range(self.config.all_latency_query, start, end),
               "latency_ms", scale=1000.0)
        _parse(self.query_range(self.config.all_error_query, start, end),
               "error_rate", clamp=1.0)

        return result


# ===========================================================================
# Jaeger Client + Graph Auto-Builder
# ===========================================================================

@dataclass
class ServiceDependency:
    source: str       # service that calls
    target: str       # service being called
    call_count: int = 0
    avg_duration_ms: float = 0.0
    error_count: int = 0
    amplification_factor: float = 1.0   # derived from call_count + error_rate


class JaegerClient:
    """
    Pulls distributed traces from Jaeger and extracts service dependency edges.

    Algorithm:
        1. Fetch list of all services from /api/services
        2. For each service, fetch recent traces (limit=max_jaeger_traces)
        3. Parse each trace's spans: build parent→child service edges
        4. Aggregate edge statistics (call count, error rate, avg duration)
        5. Derive amplification_factor = error_rate × criticality_weight
    """

    def __init__(self, config: ObservabilityConfig):
        self.config = config
        self._session = _make_http_session(config.jaeger_timeout)
        self._base = config.jaeger_url.rstrip("/")
        self._available = False
        self._check_connectivity()

    def _check_connectivity(self) -> None:
        if not _REQUESTS_AVAILABLE or self._session is None:
            return
        try:
            r = self._session.get(f"{self._base}/api/services", timeout=2.0)
            self._available = r.status_code == 200
            if self._available:
                logger.info("Jaeger connected at %s", self._base)
        except Exception:
            logger.warning("Jaeger not reachable at %s — dependency graph auto-build disabled",
                           self._base)

    @property
    def is_available(self) -> bool:
        return self._available and self._session is not None

    def get_services(self) -> List[str]:
        if not self.is_available:
            return []
        try:
            r = self._session.get(f"{self._base}/api/services",
                                  timeout=self.config.jaeger_timeout)
            data = r.json()
            services = data.get("data", [])
            # Filter out Jaeger's own services
            return [s for s in services if "jaeger" not in s.lower()][:self.config.max_jaeger_services]
        except Exception as e:
            logger.debug("Jaeger services fetch error: %s", e)
            return []

    def get_traces(self, service: str, limit: int = 50,
                   lookback: str = "1h") -> List[Dict]:
        if not self.is_available:
            return []
        try:
            r = self._session.get(
                f"{self._base}/api/traces",
                params={"service": service, "limit": limit, "lookback": lookback},
                timeout=self.config.jaeger_timeout
            )
            data = r.json()
            return data.get("data", [])
        except Exception as e:
            logger.debug("Jaeger traces fetch error for %s: %s", service, e)
            return []

    def build_dependency_graph(self) -> List[ServiceDependency]:
        """
        Auto-constructs service dependency edges from recent Jaeger traces.

        This is the core graph-auto-build feature — eliminates the need for
        hand-crafted topology definitions in production deployments.

        Returns:
            List of ServiceDependency objects ready for GraphEngine ingestion.
        """
        services = self.get_services()
        if not services:
            return []

        # edge_stats: (src_svc, dst_svc) → {calls, errors, total_duration_ms}
        edge_stats: Dict[Tuple[str, str], Dict] = defaultdict(
            lambda: {"calls": 0, "errors": 0, "total_duration_ms": 0.0}
        )

        for service in services:
            traces = self.get_traces(service, limit=self.config.max_jaeger_traces)
            for trace in traces:
                self._process_trace(trace, edge_stats)

        # Convert to ServiceDependency objects
        dependencies = []
        for (src, dst), stats in edge_stats.items():
            calls = max(1, stats["calls"])
            error_rate = stats["errors"] / calls
            avg_dur = stats["total_duration_ms"] / calls

            # Amplification factor: higher error rate → failures propagate harder
            amp = 1.0 + error_rate * 2.0
            amp = min(3.0, max(0.5, amp))

            dependencies.append(ServiceDependency(
                source=src,
                target=dst,
                call_count=calls,
                avg_duration_ms=round(avg_dur, 2),
                error_count=stats["errors"],
                amplification_factor=round(amp, 3)
            ))

        logger.info("Jaeger auto-built dependency graph: %d edges from %d services",
                    len(dependencies), len(services))
        return dependencies

    def _process_trace(self, trace: Dict,
                       edge_stats: Dict[Tuple[str, str], Dict]) -> None:
        """
        Parses a single Jaeger trace, extracting parent-child service pairs.

        Jaeger trace structure:
            trace.spans[]  →  each span has spanId, parentSpanId, processID
            trace.processes{processID: {serviceName}}
        """
        spans = trace.get("spans", [])
        processes = trace.get("processes", {})

        # Build span_id → service name map
        span_service: Dict[str, str] = {}
        span_parent: Dict[str, str] = {}
        span_duration: Dict[str, float] = {}
        span_is_error: Dict[str, bool] = {}

        for span in spans:
            span_id = span.get("spanID", "")
            proc_id = span.get("processID", "")
            svc = processes.get(proc_id, {}).get("serviceName", "unknown")
            span_service[span_id] = svc
            span_duration[span_id] = span.get("duration", 0) / 1000.0  # μs → ms

            # Check for error tags
            tags = {t["key"]: t["value"] for t in span.get("tags", [])}
            span_is_error[span_id] = tags.get("error", False)

            # Parent span
            for ref in span.get("references", []):
                if ref.get("refType") == "CHILD_OF":
                    span_parent[span_id] = ref.get("spanID", "")

        # Build edges: parent span service → child span service
        for span_id, parent_id in span_parent.items():
            if parent_id and parent_id in span_service:
                src = span_service[parent_id]
                dst = span_service[span_id]
                if src != dst:   # skip self-loops
                    key = (src, dst)
                    edge_stats[key]["calls"] += 1
                    edge_stats[key]["total_duration_ms"] += span_duration.get(span_id, 0)
                    if span_is_error.get(span_id, False):
                        edge_stats[key]["errors"] += 1

    def get_latency_bottlenecks(self, threshold_ms: float = 500.0) -> List[Dict]:
        """
        Identifies service-to-service dependencies with p95 latency above threshold.
        Useful for highlighting bottleneck edges on the dashboard.

        Returns:
            [{source, target, p95_ms, call_count}]
        """
        bottlenecks = []
        services = self.get_services()
        for service in services:
            traces = self.get_traces(service, limit=20)
            durations: Dict[Tuple[str, str], List[float]] = defaultdict(list)
            for trace in traces:
                processes = trace.get("processes", {})
                spans = trace.get("spans", [])
                for span in spans:
                    dur = span.get("duration", 0) / 1000.0  # ms
                    if dur >= threshold_ms:
                        proc_id = span.get("processID", "")
                        svc = processes.get(proc_id, {}).get("serviceName", "")
                        if svc:
                            for ref in span.get("references", []):
                                if ref.get("refType") == "CHILD_OF":
                                    durations[(service, svc)].append(dur)

            for (src, dst), durs in durations.items():
                if durs:
                    p95 = float(np.percentile(durs, 95))
                    bottlenecks.append({
                        "source": src, "target": dst,
                        "p95_ms": round(p95, 2), "call_count": len(durs)
                    })

        return sorted(bottlenecks, key=lambda x: -x["p95_ms"])


# ===========================================================================
# ObservabilityIngestionPipeline — unified entry point
# ===========================================================================

@dataclass
class NormalizedMetrics:
    """Unified metric snapshot for a single service at a single tick."""
    service_id: str
    service_name: str
    cpu_utilization: float     # [0, 1]
    latency_ms: float          # raw ms
    error_rate: float          # [0, 1]
    memory_bytes: float = 0.0
    tick_id: int = 0
    source: str = "synthetic"  # "prometheus" | "jaeger" | "synthetic"


class ObservabilityIngestionPipeline:
    """
    Unified data ingestion layer. Tries real sources in order:
      1. Prometheus (CPU, latency, error rate)
      2. Jaeger (dependency graph, latency bottlenecks)
      3. Synthetic fallback (MetricsGenerator)

    Exposes:
      ingest_tick(tick_id, nodes, graph_engine) → {node_id: NormalizedMetrics}
      build_graph_from_jaeger() → (nodes, edges) ready for GraphEngine
      get_sliding_window(node_id) → List[feature_vectors]
    """

    def __init__(self, config: Optional[ObservabilityConfig] = None):
        self.config = config or ObservabilityConfig()
        self.prometheus = PrometheusClient(self.config)
        self.jaeger = JaegerClient(self.config)

        # Sliding windows: node_id → deque(NormalizedMetrics)
        self._windows: Dict[str, deque] = defaultdict(lambda: deque(maxlen=32))

        # Service name → node_id mapping (populated by graph builder or simulation)
        self._svc_to_id: Dict[str, str] = {}

        logger.info(
            "ObservabilityIngestionPipeline initialized. Prometheus=%s Jaeger=%s Synthetic=%s",
            self.prometheus.is_available,
            self.jaeger.is_available,
            self.config.synthetic_fallback
        )

    @property
    def data_source(self) -> str:
        if self.prometheus.is_available:
            return "prometheus"
        if self.jaeger.is_available:
            return "jaeger"
        return "synthetic"

    def ingest_tick(self, tick_id: int, nodes, graph_engine,
                    metrics_generator=None) -> Dict[str, NormalizedMetrics]:
        """
        Main per-tick data pull. Returns NormalizedMetrics per node.

        If Prometheus is reachable, pulls live data.
        Otherwise falls back to the existing MetricsGenerator.
        """
        if self.prometheus.is_available:
            return self._ingest_from_prometheus(tick_id, nodes)

        if metrics_generator is not None:
            # Synthetic fallback: wrap MetricsGenerator output in NormalizedMetrics
            raw = metrics_generator.generate_metrics(tick_id, nodes)
            result = {}
            for node in nodes:
                m = raw.get(node.id)
                if m:
                    nm = NormalizedMetrics(
                        service_id=node.id,
                        service_name=node.service_name,
                        cpu_utilization=m.cpu_utilization,
                        latency_ms=m.latency_ms,
                        error_rate=m.error_rate,
                        tick_id=tick_id,
                        source="synthetic"
                    )
                    result[node.id] = nm
                    self._windows[node.id].append(nm)
            return result

        return {}

    def _ingest_from_prometheus(self, tick_id: int, nodes) -> Dict[str, NormalizedMetrics]:
        """Pulls live metrics from Prometheus and maps to graph nodes."""
        raw_metrics = self.prometheus.get_all_service_metrics()
        result = {}

        for node in nodes:
            # Match node's service_name to a Prometheus job label
            best_match = self._find_prometheus_match(node.service_name, raw_metrics)
            if best_match:
                pm = raw_metrics[best_match]
                nm = NormalizedMetrics(
                    service_id=node.id,
                    service_name=node.service_name,
                    cpu_utilization=pm["cpu"],
                    latency_ms=pm["latency_ms"],
                    error_rate=pm["error_rate"],
                    tick_id=tick_id,
                    source="prometheus"
                )
            else:
                # No match: use safe defaults
                nm = NormalizedMetrics(
                    service_id=node.id,
                    service_name=node.service_name,
                    cpu_utilization=0.1,
                    latency_ms=20.0,
                    error_rate=0.001,
                    tick_id=tick_id,
                    source="prometheus_default"
                )
            result[node.id] = nm
            self._windows[node.id].append(nm)

        return result

    def _find_prometheus_match(self, service_name: str,
                                raw: Dict[str, Any]) -> Optional[str]:
        """Fuzzy match service_name to a Prometheus job label."""
        sname = service_name.lower().replace("-", "_").replace(" ", "_")
        # Exact match first
        for key in raw:
            if sname == key.lower().replace("-", "_"):
                return key
        # Substring match
        for key in raw:
            if sname in key.lower() or key.lower() in sname:
                return key
        return None

    def build_graph_from_jaeger(self) -> Tuple[List[Dict], List[Dict]]:
        """
        Auto-builds the service topology from Jaeger traces.

        Returns:
            nodes: [{id, name, criticality}]
            edges: [{source, target, amplification}]

        The node criticality_score is derived from the node's in-degree
        (services with many dependents are more critical).
        """
        deps = self.jaeger.build_dependency_graph()
        if not deps:
            return [], []

        # Collect all unique service names
        services: Set[str] = set()
        for d in deps:
            services.add(d.source)
            services.add(d.target)

        # Build name → id map
        svc_list = sorted(services)
        id_map = {s: f"svc_{i}" for i, s in enumerate(svc_list)}

        # Compute in-degree for criticality
        in_degree: Dict[str, int] = defaultdict(int)
        for d in deps:
            in_degree[d.target] += 1
        max_deg = max(in_degree.values(), default=1)

        nodes = []
        for svc in svc_list:
            crit = 1.0 + (in_degree[svc] / max_deg) * 1.5  # [1.0, 2.5]
            nodes.append({
                "id": id_map[svc],
                "name": svc,
                "criticality": round(crit, 2)
            })

        edges = []
        for d in deps:
            edges.append({
                "source": id_map[d.source],
                "target": id_map[d.target],
                "amplification": d.amplification_factor
            })

        # Update service→node mapping
        self._svc_to_id = id_map

        logger.info("Jaeger graph: %d services, %d dependency edges", len(nodes), len(edges))
        return nodes, edges

    def get_sliding_window(self, node_id: str) -> List[List[float]]:
        """
        Returns the last N metric snapshots as feature vectors for the
        temporal attention encoder.

        Feature vector: [cpu, latency_norm, error_rate, 0, 0, 0, 0]
        (pads to NODE_FEAT_DIM if not all features available)
        """
        window = self._windows.get(node_id, deque())
        vectors = []
        for nm in window:
            lat_norm = min(1.0, math.log1p(nm.latency_ms) / math.log1p(1000))
            vectors.append([
                nm.cpu_utilization,
                lat_norm,
                nm.error_rate,
                0.0, 0.0, 0.0, 0.0   # degree features filled by model
            ])
        return vectors

    def get_pipeline_status(self) -> Dict[str, Any]:
        """Health check status for the API."""
        return {
            "prometheus_available": self.prometheus.is_available,
            "jaeger_available": self.jaeger.is_available,
            "active_source": self.data_source,
            "tracked_services": len(self._windows),
            "config": {
                "prometheus_url": self.config.prometheus_url,
                "jaeger_url": self.config.jaeger_url,
                "window_seconds": self.config.window_seconds,
            }
        }


# ===========================================================================
# MetricWindow helper for feature preprocessing
# ===========================================================================

class MetricWindow:
    """
    Maintains a rolling window of normalised feature tensors per service.
    Used by NexusHybridPredictor._build_sequence_tensors().
    """
    def __init__(self, size: int = 8, feat_dim: int = 7):
        self.size = size
        self.feat_dim = feat_dim
        self._buffer: deque = deque(maxlen=size)

    def push(self, metrics: NormalizedMetrics) -> None:
        lat_norm = min(1.0, math.log1p(metrics.latency_ms) / math.log1p(1000))
        vec = [
            metrics.cpu_utilization,
            lat_norm,
            metrics.error_rate,
            0.0, 0.0, 0.0, 0.0     # structural features appended by predictor
        ]
        self._buffer.append(vec[:self.feat_dim])

    def get(self) -> List[List[float]]:
        return list(self._buffer)

    def padded(self) -> List[List[float]]:
        """Returns a window of fixed size, zero-padded at the start."""
        w = self.get()
        if len(w) >= self.size:
            return w[-self.size:]
        pad = [[0.0] * self.feat_dim] * (self.size - len(w))
        return pad + w
