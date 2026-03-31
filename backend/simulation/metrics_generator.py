import random
from typing import Dict, List
from .models import ServiceNode, MetricTick


class FaultEvent:
    def __init__(self, node_id: str, fault_type: str, magnitude: float, duration_ticks: int):
        self.node_id = node_id
        self.fault_type = fault_type
        self.magnitude = magnitude
        self.duration_ticks = duration_ticks
        self.ticks_remaining = duration_ticks


class MetricsGenerator:
    """
    Generates synthetic runtime metrics per tick.
    Healthy baseline is genuinely low so healed nodes read as green.
    Faults push metrics high; healing clears them immediately.
    """

    def __init__(self):
        self.active_faults: List[FaultEvent] = []

    def inject_fault(self, fault: FaultEvent):
        self.active_faults.append(fault)

    def heal_node(self, node_id: str):
        """Remove all active faults on a node — node returns to healthy baseline next tick."""
        self.active_faults = [f for f in self.active_faults if f.node_id != node_id]

    def reduce_fault_magnitude(self, node_id: str, factor: float = 0.4):
        """Reduce fault severity (SCALE_OUT / REROUTE actions)."""
        for f in self.active_faults:
            if f.node_id == node_id:
                f.magnitude = max(0.0, f.magnitude * factor)
                f.ticks_remaining = min(f.ticks_remaining, 5)

    def clear_all_faults(self):
        """Clear every active fault — used by Exit Sim Mode."""
        self.active_faults = []

    def get_faulted_nodes(self):
        """Return set of node_ids currently under an active fault."""
        return {f.node_id for f in self.active_faults if f.ticks_remaining > 0}

    def generate_metrics(self, tick_id: int, nodes: List[ServiceNode]) -> Dict[str, MetricTick]:
        metrics = {}

        # 1. Healthy baseline — genuinely low, no random spikes
        #    Max baseline CPU = 0.20 which scores well below any risk threshold
        for node in nodes:
            metrics[node.id] = MetricTick(
                tick_id=tick_id,
                node_id=node.id,
                cpu_utilization=random.uniform(0.03, 0.18),
                latency_ms=random.uniform(3.0, 18.0),
                error_rate=random.uniform(0.0001, 0.002),
            )

        # 2. Apply active faults on top of the clean baseline
        for fault in self.active_faults:
            if fault.ticks_remaining > 0 and fault.node_id in metrics:
                m = metrics[fault.node_id]
                if fault.fault_type == 'cpu_spike':
                    m.cpu_utilization = min(1.0, m.cpu_utilization + fault.magnitude)
                elif fault.fault_type == 'latency_spike':
                    m.latency_ms += fault.magnitude * 500   # ms scale
                elif fault.fault_type == 'error_spike':
                    m.error_rate = min(1.0, m.error_rate + fault.magnitude)
                fault.ticks_remaining -= 1

        # 3. Expire finished faults
        self.active_faults = [f for f in self.active_faults if f.ticks_remaining > 0]

        return metrics
