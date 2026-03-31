#!/usr/bin/env python3
"""
===============================================================================
NEXUS — scripts/pretrain_gnn.py
===============================================================================

Offline pre-training script for NexusHybridPredictor.

Usage:
    # From repo root
    python scripts/pretrain_gnn.py \
        --ticks 2000 \
        --nodes 12 \
        --density 0.35 \
        --fault-rate 0.15 \
        --epochs 50 \
        --out /tmp/nexus_models/gnn_hybrid.pt

The script:
1. Generates a synthetic microservice graph
2. Runs N simulation ticks with randomised fault injection
3. Collects (graph_state, metric_window, failure_label) tuples
4. Trains the GNN + Temporal Attention model end-to-end
5. Saves the checkpoint — which NexusHybridPredictor.load_model() will pick up

This checkpoint is loaded automatically by the Django service on startup when
NEXUS_GNN_MODEL_PATH points to a valid file.
===============================================================================
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("nexus.pretrain")

# ── Add backend to sys.path so we can import simulation modules standalone ──
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))


def build_synthetic_graph(num_nodes: int, density: float):
    """Return (graph_engine, sim_nodes, sim_edges)."""
    import networkx as nx
    from simulation.graph_engine import GraphEngine
    from simulation.models import ServiceNode, DependencyEdge

    G = nx.erdos_renyi_graph(num_nodes, density, directed=True, seed=42)

    sim_nodes = [
        ServiceNode(
            id=f"node_{i}",
            service_name=f"Service-{i}",
            criticality_score=random.choice([1.0, 1.2, 1.5, 2.0]),
        )
        for i in range(num_nodes)
    ]
    sim_edges = [
        DependencyEdge(
            source_node_id=f"node_{s}",
            target_node_id=f"node_{t}",
            amplification_factor=round(random.uniform(0.5, 1.5), 2),
        )
        for s, t in G.edges()
    ]

    ge = GraphEngine()
    ge.build_from_definitions(sim_nodes, sim_edges)
    return ge, sim_nodes, sim_edges


def run_pretraining(args: argparse.Namespace) -> None:
    from simulation.metrics_generator import MetricsGenerator, FaultEvent
    from simulation.gnn_hybrid_model import NexusHybridPredictor
    from simulation.models import MetricTick

    log.info("Building synthetic graph: %d nodes, density=%.2f", args.nodes, args.density)
    ge, sim_nodes, _ = build_synthetic_graph(args.nodes, args.density)
    mg = MetricsGenerator()
    predictor = NexusHybridPredictor()

    # Try loading an existing checkpoint to continue training
    model_path = Path(args.out)
    if model_path.exists():
        loaded = predictor.load_model(str(model_path))
        if loaded:
            log.info("Resuming from checkpoint: %s", model_path)

    batch_collected = 0
    episode_failed: set[str] = set()

    log.info("Starting %d-tick synthetic rollout …", args.ticks)
    t0 = time.time()

    for tick in range(1, args.ticks + 1):

        # Random fault injection
        if random.random() < args.fault_rate:
            target = random.choice(sim_nodes).id
            mg.inject_fault(
                FaultEvent(
                    node_id=target,
                    fault_type=random.choice(["cpu_spike", "latency_spike", "error_burst"]),
                    magnitude=random.uniform(0.5, 1.0),
                    duration_ticks=random.randint(3, 10),
                )
            )

        # Generate metrics and update graph
        for node in sim_nodes:
            raw = mg.generate_tick(tick, node)
            node.current_metrics = MetricTick(
                tick_id=tick,
                node_id=node.id,
                cpu_utilization=raw.cpu_utilization,
                latency_ms=raw.latency_ms,
                error_rate=raw.error_rate,
            )
            ge.update_node(node)

        # Predict
        pred = predictor.predict_failure_probabilities(ge)
        probs: dict[str, float] = pred["node_failure_probabilities"]

        # Derive ground-truth labels from metrics (high cpu+error = "failed")
        actual_labels: dict[str, bool] = {}
        for node in sim_nodes:
            m = node.current_metrics
            if m:
                failed = m.cpu_utilization > 0.85 or m.error_rate > 0.3
                actual_labels[node.id] = failed
                if failed:
                    episode_failed.add(node.id)
            else:
                actual_labels[node.id] = False

        # Accumulate training batch
        result = predictor.train_on_batch(probs, actual_labels, ge)
        if result.get("ready_to_train"):
            metrics = predictor.update_model()
            batch_collected += 1
            if batch_collected % 10 == 0:
                log.info(
                    "tick=%4d  batch=%3d  loss=%.4f  acc=%.3f  failed_nodes=%d",
                    tick,
                    batch_collected,
                    metrics.get("loss", float("nan")),
                    metrics.get("accuracy", float("nan")),
                    len(episode_failed),
                )

        # Periodic checkpoint
        if tick % 200 == 0:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            predictor.save_model(str(model_path))
            log.info("Checkpoint saved → %s", model_path)

    elapsed = time.time() - t0
    log.info("Rollout complete in %.1fs", elapsed)

    # Final save
    model_path.parent.mkdir(parents=True, exist_ok=True)
    predictor.save_model(str(model_path))
    log.info("Final model saved → %s", model_path)

    # Summary
    print("\n" + "=" * 60)
    print("NEXUS GNN Pre-training Summary")
    print("=" * 60)
    print(f"  Ticks simulated : {args.ticks}")
    print(f"  Training batches: {batch_collected}")
    print(f"  Unique failures : {len(episode_failed)}")
    print(f"  Output path     : {model_path}")
    print(f"  Wall time       : {elapsed:.1f}s")
    print("=" * 60)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Offline GNN pre-training for NEXUS failure predictor"
    )
    p.add_argument("--ticks",      type=int,   default=2000,   help="Simulation ticks")
    p.add_argument("--nodes",      type=int,   default=12,     help="Number of services")
    p.add_argument("--density",    type=float, default=0.35,   help="Graph edge density")
    p.add_argument("--fault-rate", type=float, default=0.15,   help="Fault injection probability per tick")
    p.add_argument("--epochs",     type=int,   default=50,     help="(reserved for future use)")
    p.add_argument(
        "--out",
        type=str,
        default="/tmp/nexus_models/gnn_hybrid.pt",
        help="Output model path",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pretraining(args)
