#!/usr/bin/env python3
"""
===============================================================================
NEXUS — scripts/benchmark.py
===============================================================================

Benchmarks NexusHybridPredictor (GNN + Temporal Attention) against the
baseline GraphFailurePredictor (sklearn MLP) across multiple simulation
rollouts with controlled fault injection.

Metrics reported per model:
  • Precision, Recall, F1 (node-level binary failure classification)
  • AUC-ROC (ranked probability)
  • Cascade size MAE (predicted cascade vs actual propagation)
  • Mean inference latency (ms)

Usage:
    python scripts/benchmark.py \
        --rollouts 5 \
        --ticks 500 \
        --nodes 15 \
        --density 0.4 \
        --fault-rate 0.2 \
        --output-json /tmp/nexus_benchmark.json
===============================================================================
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("nexus.benchmark")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _precision_recall_f1(tp: int, fp: int, fn: int):
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def _roc_auc(y_true: List[int], y_score: List[float]) -> float:
    """Mann-Whitney U estimator (no sklearn required)."""
    pos = [s for s, l in zip(y_score, y_true) if l == 1]
    neg = [s for s, l in zip(y_score, y_true) if l == 0]
    if not pos or not neg:
        return 0.5
    pairs = sum(1 for p in pos for n in neg if p > n) + \
            0.5 * sum(1 for p in pos for n in neg if p == n)
    return pairs / (len(pos) * len(neg))


# ---------------------------------------------------------------------------
# Single rollout evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    predictor,
    sim_nodes,
    ge,
    mg,
    ticks: int,
    fault_rate: float,
    model_name: str,
) -> Dict[str, Any]:
    from simulation.models import MetricTick
    from simulation.metrics_generator import FaultEvent

    tp = fp = fn = tn = 0
    cascade_errors: List[float] = []
    latencies_ms: List[float] = []
    y_true_all: List[int] = []
    y_score_all: List[float] = []

    for tick in range(1, ticks + 1):
        # Fault injection
        if random.random() < fault_rate:
            target = random.choice(sim_nodes).id
            mg.inject_fault(
                FaultEvent(
                    node_id=target,
                    fault_type=random.choice(["cpu_spike", "latency_spike", "error_burst"]),
                    magnitude=random.uniform(0.5, 1.0),
                    duration_ticks=random.randint(3, 8),
                )
            )

        # Generate metrics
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

        # Predict (timed)
        t0 = time.perf_counter()
        pred = predictor.predict_failure_probabilities(ge)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        probs: dict[str, float] = pred["node_failure_probabilities"]

        # Ground truth (heuristic: high cpu or high error = failed)
        for node in sim_nodes:
            m = node.current_metrics
            if not m:
                continue
            actual_failed = m.cpu_utilization > 0.82 or m.error_rate > 0.28
            predicted_failed = probs.get(node.id, 0.0) >= 0.5
            score = probs.get(node.id, 0.0)

            y_true_all.append(int(actual_failed))
            y_score_all.append(score)

            if actual_failed and predicted_failed:   tp += 1
            elif (not actual_failed) and predicted_failed:  fp += 1
            elif actual_failed and (not predicted_failed):  fn += 1
            else:                                    tn += 1

        # Cascade MAE
        predicted_cascade = pred.get("cascade_size", 0)
        actual_cascade = sum(
            1 for node in sim_nodes
            if node.current_metrics
            and (node.current_metrics.cpu_utilization > 0.82
                 or node.current_metrics.error_rate > 0.28)
        )
        cascade_errors.append(abs(predicted_cascade - actual_cascade))

    prec, rec, f1 = _precision_recall_f1(tp, fp, fn)
    auc = _roc_auc(y_true_all, y_score_all)

    return {
        "model":           model_name,
        "ticks":           ticks,
        "precision":       round(prec, 4),
        "recall":          round(rec, 4),
        "f1":              round(f1, 4),
        "auc_roc":         round(auc, 4),
        "cascade_mae":     round(sum(cascade_errors) / len(cascade_errors), 4),
        "latency_mean_ms": round(sum(latencies_ms) / len(latencies_ms), 3),
        "latency_p95_ms":  round(sorted(latencies_ms)[int(len(latencies_ms) * 0.95)], 3),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


# ---------------------------------------------------------------------------
# Main benchmark loop
# ---------------------------------------------------------------------------

def run_benchmark(args: argparse.Namespace):
    from simulation.graph_engine import GraphEngine
    from simulation.models import ServiceNode, DependencyEdge
    from simulation.metrics_generator import MetricsGenerator
    from simulation.graph_learning_model import GraphFailurePredictor
    from simulation.gnn_hybrid_model import NexusHybridPredictor

    import networkx as nx

    all_results: dict[str, list] = defaultdict(list)

    for rollout in range(1, args.rollouts + 1):
        log.info("=== Rollout %d / %d ===", rollout, args.rollouts)
        seed = 1000 + rollout
        random.seed(seed)

        # Build graph
        G = nx.erdos_renyi_graph(args.nodes, args.density, directed=True, seed=seed)
        sim_nodes = [
            ServiceNode(
                id=f"node_{i}",
                service_name=f"Service-{i}",
                criticality_score=random.choice([1.0, 1.2, 1.5, 2.0]),
            )
            for i in range(args.nodes)
        ]
        sim_edges = [
            DependencyEdge(
                source_node_id=f"node_{s}",
                target_node_id=f"node_{t}",
                amplification_factor=round(random.uniform(0.5, 1.5), 2),
            )
            for s, t in G.edges()
        ]

        # Baseline model
        ge_baseline = GraphEngine()
        ge_baseline.build_from_definitions(sim_nodes, sim_edges)
        mg_baseline = MetricsGenerator()
        baseline_pred = GraphFailurePredictor()
        random.seed(seed)

        log.info("  Evaluating baseline (sklearn MLP) …")
        baseline_result = evaluate_model(
            baseline_pred, sim_nodes, ge_baseline, mg_baseline,
            args.ticks, args.fault_rate, "sklearn_mlp_baseline"
        )
        all_results["sklearn_mlp_baseline"].append(baseline_result)
        log.info(
            "  Baseline → P=%.3f R=%.3f F1=%.3f AUC=%.3f lat=%.2fms",
            baseline_result["precision"], baseline_result["recall"],
            baseline_result["f1"], baseline_result["auc_roc"],
            baseline_result["latency_mean_ms"],
        )

        # NEXUS GNN model
        ge_nexus = GraphEngine()
        ge_nexus.build_from_definitions(sim_nodes, sim_edges)
        mg_nexus = MetricsGenerator()
        nexus_pred = NexusHybridPredictor()
        random.seed(seed)

        log.info("  Evaluating NEXUS (GNN + Temporal Attention) …")
        nexus_result = evaluate_model(
            nexus_pred, sim_nodes, ge_nexus, mg_nexus,
            args.ticks, args.fault_rate, "nexus_gnn_hybrid"
        )
        all_results["nexus_gnn_hybrid"].append(nexus_result)
        log.info(
            "  NEXUS     → P=%.3f R=%.3f F1=%.3f AUC=%.3f lat=%.2fms",
            nexus_result["precision"], nexus_result["recall"],
            nexus_result["f1"], nexus_result["auc_roc"],
            nexus_result["latency_mean_ms"],
        )

    # Aggregate
    def avg(lst, key):
        vals = [r[key] for r in lst]
        return round(sum(vals) / len(vals), 4)

    summary = {}
    for model_name, results in all_results.items():
        summary[model_name] = {
            "rollouts":        args.rollouts,
            "precision_avg":   avg(results, "precision"),
            "recall_avg":      avg(results, "recall"),
            "f1_avg":          avg(results, "f1"),
            "auc_roc_avg":     avg(results, "auc_roc"),
            "cascade_mae_avg": avg(results, "cascade_mae"),
            "latency_mean_ms": avg(results, "latency_mean_ms"),
            "latency_p95_ms":  avg(results, "latency_p95_ms"),
            "raw":             results,
        }

    # Print comparison table
    print("\n" + "=" * 72)
    print("NEXUS BENCHMARK RESULTS")
    print("=" * 72)
    fmt = "{:<30} {:>9} {:>9} {:>9} {:>9} {:>11}"
    print(fmt.format("Model", "Precision", "Recall", "F1", "AUC-ROC", "Cascade MAE"))
    print("-" * 72)
    for name, s in summary.items():
        print(fmt.format(
            name,
            f"{s['precision_avg']:.4f}",
            f"{s['recall_avg']:.4f}",
            f"{s['f1_avg']:.4f}",
            f"{s['auc_roc_avg']:.4f}",
            f"{s['cascade_mae_avg']:.4f}",
        ))
    print("=" * 72)

    # Compare GNN vs baseline
    if "nexus_gnn_hybrid" in summary and "sklearn_mlp_baseline" in summary:
        gnn = summary["nexus_gnn_hybrid"]
        base = summary["sklearn_mlp_baseline"]
        f1_delta = (gnn["f1_avg"] - base["f1_avg"]) * 100
        auc_delta = (gnn["auc_roc_avg"] - base["auc_roc_avg"]) * 100
        lat_overhead = gnn["latency_mean_ms"] - base["latency_mean_ms"]
        print(f"\n  GNN vs Baseline: F1 Δ={f1_delta:+.2f}pp  AUC Δ={auc_delta:+.2f}pp  "
              f"Latency overhead={lat_overhead:+.2f}ms")

    # Save JSON
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2))
        log.info("Results saved → %s", out_path)

    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NEXUS model benchmark")
    p.add_argument("--rollouts",     type=int,   default=3)
    p.add_argument("--ticks",        type=int,   default=500)
    p.add_argument("--nodes",        type=int,   default=15)
    p.add_argument("--density",      type=float, default=0.4)
    p.add_argument("--fault-rate",   type=float, default=0.2)
    p.add_argument("--output-json",  type=str,   default="/tmp/nexus_benchmark.json")
    return p.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
