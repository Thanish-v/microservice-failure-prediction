"""
===============================================================================
NEXUS — Real-Time Streaming Architecture
===============================================================================

Implements a sliding-window streaming inference pipeline for continuous,
near-real-time failure prediction without waiting for discrete simulation ticks.

Architecture:
  ┌────────────┐   Kafka/asyncio   ┌────────────────────┐
  │ Prometheus │──────────────────►│ MetricStreamConsumer│
  │  Jaeger    │                   │  (async queue)      │
  └────────────┘                   └────────┬───────────┘
                                            │ MetricEvent
                                    ┌───────▼────────────┐
                                    │ SlidingWindowEngine│
                                    │ (configurable T)   │
                                    └───────┬────────────┘
                                            │ WindowSnapshot
                                    ┌───────▼────────────┐
                                    │ StreamingPredictor │
                                    │ (GNN inference)    │
                                    └───────┬────────────┘
                                            │ PredictionEvent
                                    ┌───────▼────────────┐
                                    │ AlertEmitter       │
                                    │ (webhook/log)      │
                                    └────────────────────┘

Two transport layers supported:
  1. Kafka (production) — via confluent-kafka or kafka-python
  2. asyncio Queue (development/testing) — zero dependencies

The sliding window inference fires whenever:
  - A new metric event arrives AND
  - At least min_window_size events are in the window

This decouples prediction frequency from tick boundaries, enabling
sub-second anomaly detection on low-latency services.
===============================================================================
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional Kafka import
# ---------------------------------------------------------------------------
try:
    from confluent_kafka import Consumer, Producer, KafkaError
    _KAFKA_AVAILABLE = True
except ImportError:
    try:
        from kafka import KafkaConsumer, KafkaProducer
        _KAFKA_AVAILABLE = True
        _USE_CONFLUENT = False
    except ImportError:
        _KAFKA_AVAILABLE = False
        logger.info("Kafka client not found — using asyncio queue transport. "
                    "pip install confluent-kafka OR kafka-python for Kafka support.")


# ===========================================================================
# Data structures
# ===========================================================================

class MetricEventType(str, Enum):
    METRICS_UPDATE = "metrics_update"
    FAULT_DETECTED = "fault_detected"
    RECOVERY_SIGNAL = "recovery_signal"
    TOPOLOGY_CHANGE = "topology_change"


@dataclass
class MetricEvent:
    """A single metric snapshot for one service at one point in time."""
    service_id: str
    service_name: str
    timestamp: float              # unix epoch seconds
    cpu_utilization: float        # [0, 1]
    latency_ms: float
    error_rate: float             # [0, 1]
    memory_bytes: float = 0.0
    event_type: str = MetricEventType.METRICS_UPDATE
    source: str = "prometheus"    # "prometheus" | "synthetic" | "manual"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "service_id": self.service_id,
            "service_name": self.service_name,
            "timestamp": self.timestamp,
            "cpu_utilization": self.cpu_utilization,
            "latency_ms": self.latency_ms,
            "error_rate": self.error_rate,
            "memory_bytes": self.memory_bytes,
            "event_type": self.event_type,
            "source": self.source,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "MetricEvent":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class WindowSnapshot:
    """Aggregated window of metric events for a service, ready for inference."""
    service_id: str
    events: List[MetricEvent]
    window_start: float
    window_end: float
    computed_at: float = field(default_factory=time.time)

    @property
    def avg_cpu(self) -> float:
        return sum(e.cpu_utilization for e in self.events) / max(1, len(self.events))

    @property
    def avg_latency(self) -> float:
        return sum(e.latency_ms for e in self.events) / max(1, len(self.events))

    @property
    def avg_error_rate(self) -> float:
        return sum(e.error_rate for e in self.events) / max(1, len(self.events))

    @property
    def max_cpu(self) -> float:
        return max((e.cpu_utilization for e in self.events), default=0.0)

    @property
    def trend_cpu(self) -> float:
        """Linear trend in CPU over window (positive = increasing)."""
        if len(self.events) < 2:
            return 0.0
        cpus = [e.cpu_utilization for e in self.events]
        n = len(cpus)
        x = list(range(n))
        mx, my = sum(x) / n, sum(cpus) / n
        num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, cpus))
        denom = sum((xi - mx) ** 2 for xi in x)
        return num / denom if denom > 0 else 0.0


@dataclass
class PredictionEvent:
    """Output of the streaming predictor for one inference cycle."""
    tick_id: int
    timestamp: float
    service_snapshots: Dict[str, WindowSnapshot]
    failure_probabilities: Dict[str, float]
    system_risk: float
    severity: str
    high_risk_services: List[str]
    prediction_latency_ms: float    # how long inference took


# ===========================================================================
# Sliding Window Engine
# ===========================================================================

class SlidingWindowEngine:
    """
    Maintains per-service deques of MetricEvents with a configurable
    time-based or count-based window.

    Window semantics:
        time_window_s > 0  → rolling time window (evict events older than T)
        max_events > 0     → rolling count window (evict oldest beyond N)
        Both can be active simultaneously.

    Fires inference when:
        - New event arrives AND
        - Window has >= min_events events
        - AND rate-limit (min_interval_s) is satisfied
    """

    def __init__(self, time_window_s: float = 60.0,
                 max_events: int = 30,
                 min_events: int = 5,
                 min_interval_s: float = 5.0):
        self.time_window_s = time_window_s
        self.max_events = max_events
        self.min_events = min_events
        self.min_interval_s = min_interval_s

        self._windows: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=max_events)
        )
        self._last_inference: float = 0.0
        self._event_count = 0

    def push(self, event: MetricEvent) -> Optional[Dict[str, WindowSnapshot]]:
        """
        Pushes a new metric event. Returns window snapshots ready for inference
        if the inference trigger conditions are met, else None.
        """
        svc = event.service_id
        self._windows[svc].append(event)
        self._event_count += 1

        # Evict time-expired events
        if self.time_window_s > 0:
            cutoff = event.timestamp - self.time_window_s
            self._windows[svc] = deque(
                (e for e in self._windows[svc] if e.timestamp >= cutoff),
                maxlen=self.max_events
            )

        # Check trigger conditions
        now = time.time()
        if (len(self._windows[svc]) >= self.min_events and
                now - self._last_inference >= self.min_interval_s):
            self._last_inference = now
            return self._build_snapshots()

        return None

    def _build_snapshots(self) -> Dict[str, WindowSnapshot]:
        snapshots = {}
        for svc_id, events in self._windows.items():
            if not events:
                continue
            event_list = list(events)
            snapshots[svc_id] = WindowSnapshot(
                service_id=svc_id,
                events=event_list,
                window_start=event_list[0].timestamp,
                window_end=event_list[-1].timestamp
            )
        return snapshots

    def get_current_snapshots(self) -> Dict[str, WindowSnapshot]:
        return self._build_snapshots()

    @property
    def tracked_services(self) -> List[str]:
        return list(self._windows.keys())

    @property
    def total_events_processed(self) -> int:
        return self._event_count


# ===========================================================================
# Asyncio-based MetricStreamConsumer
# ===========================================================================

class AsyncioMetricQueue:
    """
    In-process asyncio queue transport — used when Kafka is not available.
    Events are published via publish() and consumed by the streaming loop.
    """

    def __init__(self, maxsize: int = 1000):
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=maxsize)

    async def publish(self, event: MetricEvent) -> None:
        await self._queue.put(event)

    def publish_sync(self, event: MetricEvent) -> None:
        """Thread-safe synchronous publish (for non-async callers)."""
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            logger.warning("Metric queue full — dropping event for %s", event.service_id)

    async def consume(self, timeout: float = 1.0) -> Optional[MetricEvent]:
        try:
            return await asyncio.wait_for(self._queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()


# ===========================================================================
# Kafka Transport (production)
# ===========================================================================

KAFKA_METRICS_TOPIC = "nexus.service.metrics"
KAFKA_PREDICTIONS_TOPIC = "nexus.failure.predictions"
KAFKA_ALERTS_TOPIC = "nexus.alerts"


class KafkaMetricProducer:
    """
    Publishes MetricEvent objects to a Kafka topic.
    Compatible with both confluent-kafka and kafka-python.
    """

    def __init__(self, bootstrap_servers: str = "localhost:9092"):
        self._producer = None
        if not _KAFKA_AVAILABLE:
            logger.warning("Kafka not available — metric publishing disabled")
            return
        try:
            from kafka import KafkaProducer
            self._producer = KafkaProducer(
                bootstrap_servers=bootstrap_servers,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                acks="all",
                retries=3,
            )
            logger.info("KafkaMetricProducer connected to %s", bootstrap_servers)
        except Exception as e:
            logger.error("Kafka producer init failed: %s", e)

    def publish(self, event: MetricEvent) -> bool:
        if self._producer is None:
            return False
        try:
            self._producer.send(KAFKA_METRICS_TOPIC, value=event.to_dict())
            return True
        except Exception as e:
            logger.debug("Kafka publish error: %s", e)
            return False

    def flush(self) -> None:
        if self._producer:
            self._producer.flush()


class KafkaMetricConsumer:
    """
    Consumes MetricEvent objects from a Kafka topic.
    Returns an iterator of MetricEvent.
    """

    def __init__(self, bootstrap_servers: str = "localhost:9092",
                 group_id: str = "nexus-predictor"):
        self._consumer = None
        if not _KAFKA_AVAILABLE:
            return
        try:
            from kafka import KafkaConsumer
            self._consumer = KafkaConsumer(
                KAFKA_METRICS_TOPIC,
                bootstrap_servers=bootstrap_servers,
                group_id=group_id,
                value_deserializer=lambda v: json.loads(v.decode("utf-8")),
                auto_offset_reset="latest",
                enable_auto_commit=True,
                max_poll_records=100,
            )
        except Exception as e:
            logger.error("Kafka consumer init failed: %s", e)

    def poll(self, timeout_ms: int = 1000) -> List[MetricEvent]:
        if self._consumer is None:
            return []
        try:
            records = self._consumer.poll(timeout_ms=timeout_ms)
            events = []
            for msgs in records.values():
                for msg in msgs:
                    try:
                        events.append(MetricEvent.from_dict(msg.value))
                    except Exception:
                        pass
            return events
        except Exception:
            return []


# ===========================================================================
# StreamingPredictionEngine — main orchestrator
# ===========================================================================

class StreamingPredictionEngine:
    """
    Orchestrates the end-to-end streaming prediction pipeline.

    Usage:
        engine = StreamingPredictionEngine(predictor=my_nexus_predictor,
                                           graph_engine=my_graph_engine)
        # Sync usage (simulation):
        engine.push_metric(MetricEvent(...))
        if engine.has_new_prediction:
            pred = engine.get_latest_prediction()

        # Async usage (production):
        await engine.run_async()
    """

    def __init__(self, predictor, graph_engine,
                 time_window_s: float = 60.0,
                 min_events: int = 5,
                 use_kafka: bool = False,
                 kafka_servers: str = "localhost:9092"):
        self.predictor = predictor
        self.graph_engine = graph_engine
        self.window_engine = SlidingWindowEngine(
            time_window_s=time_window_s,
            max_events=30,
            min_events=min_events
        )
        self._tick_counter = 0
        self._latest_prediction: Optional[PredictionEvent] = None
        self._prediction_callbacks: List[Callable] = []
        self._total_inferences = 0

        # Transport
        if use_kafka and _KAFKA_AVAILABLE:
            self._queue = None
            self._kafka_consumer = KafkaMetricConsumer(kafka_servers)
            self._use_kafka = True
        else:
            self._queue = AsyncioMetricQueue()
            self._use_kafka = False

        logger.info("StreamingPredictionEngine initialized. Transport=%s window=%ds",
                    "kafka" if self._use_kafka else "asyncio", time_window_s)

    def push_metric(self, event: MetricEvent) -> Optional[PredictionEvent]:
        """
        Synchronous metric push. Returns a PredictionEvent if inference fired,
        else None. Used in simulation mode.
        """
        snapshots = self.window_engine.push(event)
        if snapshots:
            return self._run_inference(snapshots)
        return None

    async def push_metric_async(self, event: MetricEvent) -> None:
        """Async version — puts event in queue for async consumer loop."""
        if self._queue:
            await self._queue.publish(event)
        else:
            self.push_metric(event)

    def on_prediction(self, callback: Callable[[PredictionEvent], None]) -> None:
        """Register a callback that fires on each new prediction."""
        self._prediction_callbacks.append(callback)

    @property
    def has_new_prediction(self) -> bool:
        return self._latest_prediction is not None

    def get_latest_prediction(self) -> Optional[PredictionEvent]:
        pred = self._latest_prediction
        self._latest_prediction = None
        return pred

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_inferences": self._total_inferences,
            "tracked_services": len(self.window_engine.tracked_services),
            "total_events_processed": self.window_engine.total_events_processed,
            "queue_depth": self._queue.queue_depth if self._queue else 0,
            "transport": "kafka" if self._use_kafka else "asyncio",
            "latest_tick": self._tick_counter,
        }

    async def run_async(self, stop_event: Optional[asyncio.Event] = None) -> None:
        """
        Main async loop. Consumes from queue and runs inference.
        In production: replace asyncio queue with KafkaConsumer.
        """
        logger.info("StreamingPredictionEngine async loop started")
        while stop_event is None or not stop_event.is_set():
            if self._queue:
                event = await self._queue.consume(timeout=1.0)
                if event:
                    snapshots = self.window_engine.push(event)
                    if snapshots:
                        pred = self._run_inference(snapshots)
                        if pred:
                            for cb in self._prediction_callbacks:
                                try:
                                    cb(pred)
                                except Exception as e:
                                    logger.debug("Prediction callback error: %s", e)
            elif self._use_kafka:
                events = self._kafka_consumer.poll(timeout_ms=500)
                for event in events:
                    snapshots = self.window_engine.push(event)
                    if snapshots:
                        pred = self._run_inference(snapshots)
                        if pred:
                            for cb in self._prediction_callbacks:
                                cb(pred)

    def _run_inference(self,
                        snapshots: Dict[str, WindowSnapshot]) -> Optional[PredictionEvent]:
        """
        Runs the GNN predictor on the current window snapshot.
        Updates graph node metrics from window averages before prediction.
        """
        t0 = time.perf_counter()
        self._tick_counter += 1

        # Update graph nodes with windowed averages
        nodes = self.graph_engine.get_all_nodes()
        for node in nodes:
            snap = snapshots.get(node.id)
            if snap:
                from simulation.models import MetricTick
                node.current_metrics = MetricTick(
                    tick_id=self._tick_counter,
                    node_id=node.id,
                    cpu_utilization=snap.avg_cpu,
                    latency_ms=snap.avg_latency,
                    error_rate=snap.avg_error_rate
                )
                self.graph_engine.update_node(node)

        # Run predictor
        try:
            intelligence = self.predictor.predict_failure_probabilities(self.graph_engine)
        except Exception as e:
            logger.error("Streaming inference error: %s", e)
            return None

        inference_ms = (time.perf_counter() - t0) * 1000
        self._total_inferences += 1

        pred = PredictionEvent(
            tick_id=self._tick_counter,
            timestamp=time.time(),
            service_snapshots=snapshots,
            failure_probabilities=intelligence.get("node_failure_probabilities", {}),
            system_risk=intelligence.get("system_risk_score", 0.0),
            severity=intelligence.get("severity_level", "LOW"),
            high_risk_services=intelligence.get("high_risk_nodes", []),
            prediction_latency_ms=round(inference_ms, 2),
        )
        self._latest_prediction = pred

        if pred.severity in ("HIGH", "CRITICAL"):
            logger.warning(
                "STREAMING ALERT [tick=%d]: severity=%s system_risk=%.3f "
                "high_risk=%s latency=%.1fms",
                pred.tick_id, pred.severity, pred.system_risk,
                pred.high_risk_services, pred.prediction_latency_ms
            )

        return pred


# ===========================================================================
# Alert Emitter (webhook/log sink)
# ===========================================================================

class AlertEmitter:
    """
    Emits structured alerts when streaming predictions exceed thresholds.
    Supports: logging, webhook (HTTP POST), asyncio Event notification.
    """

    def __init__(self, webhook_url: Optional[str] = None,
                 alert_severities: List[str] = ("HIGH", "CRITICAL")):
        self._webhook_url = webhook_url
        self._alert_severities = set(alert_severities)
        self._alert_history: deque = deque(maxlen=100)

    def on_prediction(self, pred: PredictionEvent) -> None:
        """Callback registered with StreamingPredictionEngine."""
        if pred.severity not in self._alert_severities:
            return

        alert = {
            "alert_type": "failure_prediction",
            "timestamp": pred.timestamp,
            "severity": pred.severity,
            "system_risk": round(pred.system_risk, 4),
            "high_risk_services": pred.high_risk_services,
            "failure_probabilities": {
                k: round(v, 4) for k, v in pred.failure_probabilities.items()
                if v >= 0.5
            },
            "inference_latency_ms": pred.prediction_latency_ms,
        }
        self._alert_history.append(alert)
        logger.critical("NEXUS ALERT: %s", json.dumps(alert))

        if self._webhook_url:
            self._send_webhook(alert)

    def _send_webhook(self, alert: Dict) -> None:
        try:
            import requests
            requests.post(self._webhook_url, json=alert, timeout=3.0)
        except Exception as e:
            logger.debug("Webhook delivery failed: %s", e)

    def get_recent_alerts(self, n: int = 10) -> List[Dict]:
        return list(self._alert_history)[-n:]
