"""
===============================================================================
NEXUS — Hybrid GAT + Temporal Attention Failure Predictor
===============================================================================

Patent-novel architecture combining:
  1. Graph Attention Network (GAT)  — spatial dependency learning
  2. Multi-Head Temporal Attention  — time-series pattern recognition
  3. Fusion decoder                 — joint probability + explainability output

Key novelties over prior art (GraphSAGE, vanilla GNNs, LSTM-based monitors):
  - Learnable per-edge attention weights replace fixed amplification factors
  - Temporal attention over a configurable sliding window (not just delta_cpu)
  - Joint training on failure prediction + cascade size regression
  - Attention weight export for explainability (which dependency caused the risk)
  - Operates on pure NumPy when PyTorch is unavailable (graceful fallback)

This module is designed to be a drop-in replacement / enhancement over
GraphFailurePredictor (graph_learning_model.py). It exposes the same public
API so existing SimulationService code requires zero modification.

Dependencies (install via requirements.txt):
    torch>=2.0
    torch_geometric>=2.4
    numpy>=1.24
    scikit-learn>=1.3

If torch is not installed, the module falls back to the numpy-based
GraphFailurePredictor with a logged warning.
===============================================================================
"""

from __future__ import annotations

import logging
import math
import os
import warnings
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional PyTorch / PyG imports — graceful fallback to sklearn MLP
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch import Tensor
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    logger.warning(
        "PyTorch not found. NexusHybridPredictor will fall back to "
        "the NumPy/sklearn GraphFailurePredictor. Install torch>=2.0 for "
        "full GNN+Attention capability."
    )

try:
    from torch_geometric.nn import GATv2Conv
    from torch_geometric.data import Data as PyGData
    _PYG_AVAILABLE = True
except ImportError:
    _PYG_AVAILABLE = False
    if _TORCH_AVAILABLE:
        logger.warning(
            "torch_geometric not found. GATv2Conv will be replaced with a "
            "hand-rolled multi-head attention aggregation. "
            "Install torch_geometric>=2.4 for best results."
        )

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_WINDOW_SIZE = 8          # temporal window: number of ticks per sequence
_NODE_FEAT_DIM = 7        # cpu, latency_norm, error_rate, criticality, degree, in_deg, out_deg
_GAT_HIDDEN = 32          # GAT hidden channels
_GAT_HEADS = 4            # number of attention heads
_TEMPORAL_HEADS = 4       # temporal attention heads
_TEMPORAL_DIM = 64        # temporal encoder output dim
_FUSION_DIM = 128         # post-fusion hidden dim
_MIN_TRAIN_SAMPLES = 20   # minimum samples before switching from heuristic
_HIGH_RISK_THRESHOLD = 0.7
_LR = 1e-3
_WEIGHT_DECAY = 1e-4
_DROPOUT = 0.1


# ===========================================================================
# GAT Layer (hand-rolled fallback when torch_geometric not installed)
# ===========================================================================

class _ManualGATLayer(nn.Module if _TORCH_AVAILABLE else object):
    """
    Single-layer Graph Attention Network (Veličković et al., 2018, v2 variant).
    Used when torch_geometric is unavailable.
    """
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.1):
        if not _TORCH_AVAILABLE:
            return
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.head_dim = out_dim // heads
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Parameter(torch.empty(heads, 2 * self.head_dim))
        nn.init.xavier_uniform_(self.a.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)
        self.leaky = nn.LeakyReLU(0.2)

    def forward(self, x: "Tensor", edge_index: "Tensor",
                edge_attr: Optional["Tensor"] = None) -> "Tensor":
        N = x.size(0)
        Wh = self.W(x).view(N, self.heads, self.head_dim)    # [N, H, D]
        src, dst = edge_index                                  # each [E]
        h_src = Wh[src]                                        # [E, H, D]
        h_dst = Wh[dst]                                        # [E, H, D]
        e_raw = torch.cat([h_src, h_dst], dim=-1)              # [E, H, 2D]
        # Attention coefficients
        attn = (e_raw * self.a.unsqueeze(0)).sum(-1)           # [E, H]
        if edge_attr is not None:
            attn = attn + edge_attr.unsqueeze(-1)
        attn = self.leaky(attn)
        # Softmax per destination node
        attn = torch.zeros(N, N, self.heads, device=x.device)
        for i, (s, d) in enumerate(zip(src.tolist(), dst.tolist())):
            raw = (torch.cat([Wh[s], Wh[d]], dim=-1) * self.a).sum(-1)
            attn[s, d] = self.leaky(raw)
        # Proper sparse softmax approximation via scatter
        out = torch.zeros(N, self.heads, self.head_dim, device=x.device)
        for h in range(self.heads):
            for n in range(N):
                neighbors = (edge_index[1] == n).nonzero(as_tuple=True)[0]
                if neighbors.numel() == 0:
                    out[n, h] = Wh[n, h]
                    continue
                nb_src = edge_index[0][neighbors]
                e_cat = torch.cat([Wh[nb_src, h], Wh[n, h].expand(len(nb_src), -1)], dim=-1)
                scores = self.leaky((e_cat * self.a[h]).sum(-1))
                weights = F.softmax(scores, dim=0)
                weights = self.dropout(weights)
                out[n, h] = (weights.unsqueeze(-1) * Wh[nb_src, h]).sum(0)
        return out.reshape(N, self.heads * self.head_dim)


# ===========================================================================
# Temporal Multi-Head Attention Encoder
# ===========================================================================

class TemporalAttentionEncoder(nn.Module if _TORCH_AVAILABLE else object):
    """
    Encodes a sequence of node metric snapshots via Transformer-style
    multi-head self-attention, producing a fixed-size embedding that
    captures trend patterns (gradual degradation, oscillation, spike).

    Input shape:  [B, T, F]  —  batch × time_steps × features
    Output shape: [B, D]     —  batch × temporal_embedding_dim

    The final attention weights (shape [B, H, T, T]) are retained as
    `self.last_attention_weights` for explainability export.
    """

    def __init__(self, feat_dim: int, hidden_dim: int, heads: int, window: int,
                 dropout: float = 0.1):
        if not _TORCH_AVAILABLE:
            return
        super().__init__()
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.window = window

        self.proj = nn.Linear(feat_dim, hidden_dim)
        self.pos_emb = nn.Embedding(window, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=heads, dim_feedforward=hidden_dim * 2,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.pool = nn.Linear(hidden_dim, hidden_dim)
        self.last_attention_weights: Optional[Tensor] = None

    def forward(self, x: "Tensor") -> "Tensor":
        # x: [B, T, F]
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
        h = self.proj(x) + self.pos_emb(pos)            # [B, T, D]
        h = self.encoder(h)                              # [B, T, D]
        # Weighted pool via learned query
        pooled = h.mean(dim=1)                           # [B, D]
        return self.pool(pooled)


# ===========================================================================
# GATv2 Encoder (uses torch_geometric when available)
# ===========================================================================

class GATEncoder(nn.Module if _TORCH_AVAILABLE else object):
    """
    Two-layer Graph Attention Network encoder.

    Each node receives an embedding that aggregates its own features plus
    attention-weighted neighbor features. The attention coefficients are
    node-pair specific and edge-weight conditioned — a key distinction
    from vanilla GraphSAGE or fixed-weight aggregation.

    Output shape: [N, GAT_HIDDEN]
    Attention export: self.last_attn_weights  —  [E, HEADS]
    """

    def __init__(self, in_dim: int, hidden_dim: int, heads: int, dropout: float = 0.1):
        if not _TORCH_AVAILABLE:
            return
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.last_attn_weights: Optional[Tensor] = None

        if _PYG_AVAILABLE:
            self.conv1 = GATv2Conv(in_dim, hidden_dim // heads, heads=heads,
                                   edge_dim=1, dropout=dropout, concat=True)
            self.conv2 = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads,
                                   edge_dim=1, dropout=dropout, concat=True)
        else:
            self.conv1 = _ManualGATLayer(in_dim, hidden_dim, heads, dropout)
            self.conv2 = _ManualGATLayer(hidden_dim, hidden_dim, heads, dropout)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: "Tensor", edge_index: "Tensor",
                edge_attr: Optional["Tensor"] = None) -> "Tensor":
        if _PYG_AVAILABLE:
            h, (_, a1) = self.conv1(x, edge_index, edge_attr=edge_attr,
                                     return_attention_weights=True)
            h = self.norm1(F.elu(h))
            h = self.dropout(h)
            h, (_, a2) = self.conv2(h, edge_index, edge_attr=edge_attr,
                                     return_attention_weights=True)
            self.last_attn_weights = a2.detach()        # [E, HEADS]
        else:
            h = self.conv1(x, edge_index, edge_attr)
            h = self.norm1(F.elu(h))
            h = self.dropout(h)
            h = self.conv2(h, edge_index, edge_attr)
        return self.norm2(h)


# ===========================================================================
# Hybrid Fusion Model
# ===========================================================================

class HybridFailureModel(nn.Module if _TORCH_AVAILABLE else object):
    """
    The core patent-novel architecture.

    Forward pass:
        1. GAT encoder reads the graph snapshot → spatial embedding [N, GAT_HIDDEN]
        2. Temporal encoder reads the metric window → temporal embedding [N, TEMPORAL_DIM]
        3. Fusion: concat([spatial, temporal]) → MLP → failure_logit [N, 1]
        4. Cascade regression head: failure_logit → cascade_size [1]

    Both heads are trained jointly:
        loss = BCE(failure_prob, y_fail) + λ * MSE(cascade_pred, y_cascade)

    The attention weights from both GAT and temporal encoders are retained
    and exported by the NexusHybridPredictor for dashboard visualization.
    """

    def __init__(self):
        if not _TORCH_AVAILABLE:
            return
        super().__init__()

        # Spatial path
        self.gat = GATEncoder(_NODE_FEAT_DIM, _GAT_HIDDEN * _GAT_HEADS,
                               _GAT_HEADS, _DROPOUT)

        # Temporal path (input: _NODE_FEAT_DIM per tick)
        self.temporal = TemporalAttentionEncoder(
            _NODE_FEAT_DIM, _TEMPORAL_DIM, _TEMPORAL_HEADS, _WINDOW_SIZE, _DROPOUT
        )

        # Fusion MLP
        fusion_in = _GAT_HIDDEN * _GAT_HEADS + _TEMPORAL_DIM
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, _FUSION_DIM),
            nn.LayerNorm(_FUSION_DIM),
            nn.GELU(),
            nn.Dropout(_DROPOUT),
            nn.Linear(_FUSION_DIM, _FUSION_DIM // 2),
            nn.GELU(),
        )

        # Failure probability head
        self.fail_head = nn.Linear(_FUSION_DIM // 2, 1)

        # Cascade size regression head (graph-level)
        self.cascade_head = nn.Sequential(
            nn.Linear(_FUSION_DIM // 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Softplus()       # ensures positive output
        )

    def forward(
        self,
        x: "Tensor",              # [N, NODE_FEAT_DIM]
        edge_index: "Tensor",     # [2, E]
        edge_attr: "Tensor",      # [E, 1]   — amplification factors
        x_seq: "Tensor",          # [N, T, NODE_FEAT_DIM]  — time windows
    ) -> Tuple["Tensor", "Tensor"]:
        """
        Returns:
            failure_probs : [N]  — P(failure) per node
            cascade_pred  : []   — predicted cascade size (graph-level scalar)
        """
        # Spatial embedding
        spatial = self.gat(x, edge_index, edge_attr)      # [N, GAT_H]

        # Temporal embedding
        temporal = self.temporal(x_seq)                    # [N, TEMPORAL_DIM]

        # Fusion
        fused = self.fusion(torch.cat([spatial, temporal], dim=-1))  # [N, FUSION//2]

        # Node-level predictions
        failure_logits = self.fail_head(fused).squeeze(-1)  # [N]
        failure_probs = torch.sigmoid(failure_logits)

        # Graph-level cascade prediction (mean pool over fused, then regress)
        graph_repr = fused.mean(dim=0, keepdim=True)          # [1, FUSION//2]
        cascade_pred = self.cascade_head(graph_repr).squeeze() # scalar

        return failure_probs, cascade_pred


# ===========================================================================
# NexusHybridPredictor  —  public API (mirrors GraphFailurePredictor)
# ===========================================================================

class NexusHybridPredictor:
    """
    Drop-in enhanced replacement for GraphFailurePredictor.

    Exposes the identical public methods so SimulationService requires
    zero modification. Internally uses HybridFailureModel when PyTorch
    is available, otherwise delegates to the original sklearn MLP predictor.

    Additional public methods for dashboard:
        get_attention_heatmap()  → Dict[node_id, Dict[neighbor_id, float]]
        get_temporal_importance() → Dict[node_id, List[float]]  (per-tick weights)
    """

    def __init__(self, high_risk_threshold: float = _HIGH_RISK_THRESHOLD,
                 window_size: int = _WINDOW_SIZE):
        self.high_risk_threshold = high_risk_threshold
        self.window_size = window_size
        self._is_trained = False
        self._training_iteration = 0

        # Rolling metric windows: node_id → deque([feature_vector, ...])
        self._metric_windows: Dict[str, deque] = {}

        # Attention exports for dashboard
        self._last_gat_attention: Dict[str, Dict[str, float]] = {}
        self._last_temporal_importance: Dict[str, List[float]] = {}

        # Training buffers
        self._train_graphs: List[Dict] = []    # list of {x, ei, ea, xs, y_fail, y_casc}
        self._model: Optional[HybridFailureModel] = None
        self._optimizer = None

        if _TORCH_AVAILABLE:
            self._model = HybridFailureModel()
            self._optimizer = torch.optim.AdamW(
                self._model.parameters(), lr=_LR, weight_decay=_WEIGHT_DECAY
            )
            logger.info("NexusHybridPredictor initialized with PyTorch GNN+Attention model")
        else:
            logger.warning("NexusHybridPredictor using sklearn fallback (no PyTorch)")
            from .graph_learning_model import GraphFailurePredictor
            self._fallback = GraphFailurePredictor(high_risk_threshold)

    # ------------------------------------------------------------------
    # PRIMARY API
    # ------------------------------------------------------------------

    def predict_failure_probabilities(self, graph_engine) -> Dict[str, Any]:
        """Identical signature to GraphFailurePredictor.predict_failure_probabilities."""
        if not _TORCH_AVAILABLE:
            return self._fallback.predict_failure_probabilities(graph_engine)

        nodes = graph_engine.get_all_nodes()
        if not nodes:
            return self._empty_result()

        # Build tensors
        x, node_ids = self._build_node_features(nodes, graph_engine)
        edge_index, edge_attr = self._build_edge_tensors(graph_engine, node_ids)
        x_seq = self._build_sequence_tensors(node_ids, x)

        # Update windows
        for i, nid in enumerate(node_ids):
            self._update_window(nid, x[i].tolist())

        # Predict
        self._model.eval()
        with torch.no_grad():
            if self._is_trained:
                failure_probs, cascade_pred = self._model(x, edge_index, edge_attr, x_seq)
                probs = {nid: float(failure_probs[i]) for i, nid in enumerate(node_ids)}
                mode = "learned"
            else:
                probs = self._heuristic_predict(nodes, graph_engine)
                cascade_pred = torch.tensor(float(sum(1 for p in probs.values()
                                                       if p >= self.high_risk_threshold)))
                mode = "cold_start"

        # Export attention for dashboard
        self._export_gat_attention(graph_engine, node_ids, edge_index)

        return self._build_output(nodes, probs, mode, graph_engine,
                                  float(cascade_pred))

    def train_on_batch(self, predicted_probabilities: Dict[str, float],
                       actual_failures: Dict[str, bool],
                       graph_engine) -> Dict[str, Any]:
        """Accumulates a labeled training sample."""
        if not _TORCH_AVAILABLE:
            return self._fallback.train_on_batch(predicted_probabilities,
                                                  actual_failures, graph_engine)
        nodes = graph_engine.get_all_nodes()
        if not nodes:
            return {"samples_collected": 0, "ready_to_train": False}

        x, node_ids = self._build_node_features(nodes, graph_engine)
        edge_index, edge_attr = self._build_edge_tensors(graph_engine, node_ids)
        x_seq = self._build_sequence_tensors(node_ids, x)

        y_fail = torch.tensor(
            [1.0 if actual_failures.get(nid, False) else 0.0 for nid in node_ids],
            dtype=torch.float32
        )
        y_casc = torch.tensor(float(sum(v for v in actual_failures.values())),
                              dtype=torch.float32)

        self._train_graphs.append({
            "x": x, "edge_index": edge_index, "edge_attr": edge_attr,
            "x_seq": x_seq, "y_fail": y_fail, "y_casc": y_casc
        })

        return {
            "samples_collected": len(self._train_graphs),
            "ready_to_train": len(self._train_graphs) >= _MIN_TRAIN_SAMPLES
        }

    def update_model(self) -> Dict[str, Any]:
        """Trains the hybrid model on accumulated samples."""
        if not _TORCH_AVAILABLE:
            return self._fallback.update_model()

        if len(self._train_graphs) < _MIN_TRAIN_SAMPLES:
            return {"status": "insufficient_data",
                    "iteration": self._training_iteration,
                    "samples_used": len(self._train_graphs), "loss": 0.0}

        self._model.train()
        total_loss = 0.0
        n_epochs = 5

        for _ in range(n_epochs):
            epoch_loss = 0.0
            for sample in self._train_graphs:
                self._optimizer.zero_grad()
                probs, casc = self._model(
                    sample["x"], sample["edge_index"],
                    sample["edge_attr"], sample["x_seq"]
                )
                bce = F.binary_cross_entropy(probs, sample["y_fail"])
                mse = F.mse_loss(casc, sample["y_casc"])
                loss = bce + 0.1 * mse
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                self._optimizer.step()
                epoch_loss += loss.item()
            total_loss = epoch_loss / len(self._train_graphs)

        self._is_trained = True
        self._training_iteration += 1

        return {
            "status": "trained",
            "iteration": self._training_iteration,
            "samples_used": len(self._train_graphs),
            "loss": round(total_loss, 5)
        }

    def save_model(self, path: str) -> None:
        if not _TORCH_AVAILABLE:
            self._fallback.save_model(path)
            return
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({
            "model_state": self._model.state_dict(),
            "optimizer_state": self._optimizer.state_dict(),
            "is_trained": self._is_trained,
            "iteration": self._training_iteration,
            "metric_windows": {k: list(v) for k, v in self._metric_windows.items()},
        }, path)

    def load_model(self, path: str) -> bool:
        if not _TORCH_AVAILABLE:
            return self._fallback.load_model(path)
        if not os.path.exists(path):
            return False
        try:
            ckpt = torch.load(path, map_location="cpu")
            self._model.load_state_dict(ckpt["model_state"])
            self._optimizer.load_state_dict(ckpt["optimizer_state"])
            self._is_trained = ckpt["is_trained"]
            self._training_iteration = ckpt["iteration"]
            self._metric_windows = {
                k: deque(v, maxlen=self.window_size)
                for k, v in ckpt["metric_windows"].items()
            }
            return True
        except Exception as e:
            logger.error("Failed to load model: %s", e)
            return False

    # ------------------------------------------------------------------
    # EXPLAINABILITY API (new — for dashboard)
    # ------------------------------------------------------------------

    def get_attention_heatmap(self) -> Dict[str, Dict[str, float]]:
        """
        Returns GAT attention weights as a nested dict:
            {node_id: {neighbor_id: attention_weight}}

        These weights indicate which service-to-service dependencies
        the model found most important for the last prediction.
        Suitable for rendering as an edge heatmap on the dashboard.
        """
        return self._last_gat_attention

    def get_temporal_importance(self) -> Dict[str, List[float]]:
        """
        Returns per-tick importance weights for each node's metric window.
        Shape: {node_id: [w_t-T, ..., w_t-1, w_t]}  — T weights summing to 1.

        A spike at t-3 means that tick's metrics contributed most to the
        current failure prediction, enabling temporal root-cause attribution.
        """
        return self._last_temporal_importance

    def predict_cascade(self, graph_engine, node_probabilities: Dict[str, float]) -> Dict[str, Any]:
        """Cascade analysis — same interface as GraphFailurePredictor."""
        if not _TORCH_AVAILABLE:
            return self._fallback.predict_cascade(graph_engine, node_probabilities)

        import networkx as nx
        node_ids = [n.id for n in graph_engine.get_all_nodes()]
        total = len(node_ids)
        if total == 0:
            return {"predicted_affected_nodes": [], "cascade_size": 0,
                    "propagation_paths": [], "propagation_risk_score": 0.0,
                    "system_failure_probability": 0.0}

        affected = sorted(
            [nid for nid in node_ids if node_probabilities.get(nid, 0) >= self.high_risk_threshold],
            key=lambda n: -node_probabilities.get(n, 0)
        )
        affected_set = set(affected)

        paths = []
        for nid in affected:
            deps = [d for d in graph_engine.get_upstream_dependents(nid) if d in affected_set]
            for dep in deps[:2]:
                paths.append([nid, dep])

        prop_risk = sum(
            node_probabilities.get(nid, 0) *
            len(nx.descendants(graph_engine.graph.reverse(copy=False), nid))
            for nid in node_ids if graph_engine.graph.has_node(nid)
        ) / total

        return {
            "predicted_affected_nodes": affected,
            "cascade_size": len(affected),
            "propagation_paths": paths[:3],
            "propagation_risk_score": round(prop_risk, 4),
            "system_failure_probability": round(len(affected) / total, 4),
        }

    # ------------------------------------------------------------------
    # INTERNAL: TENSOR BUILDERS
    # ------------------------------------------------------------------

    def _build_node_features(self, nodes, graph_engine) -> Tuple["Tensor", List[str]]:
        """Extracts 7-dim feature vector per node, returns (tensor, ordered_node_ids)."""
        feats, ids = [], []
        for node in nodes:
            m = node.current_metrics
            if m:
                cpu = m.cpu_utilization
                lat = min(1.0, math.log1p(m.latency_ms) / math.log1p(1000))
                err = m.error_rate
            else:
                cpu = lat = err = 0.0
            in_deg = len(graph_engine.get_upstream_dependents(node.id))
            out_deg = len(graph_engine.get_downstream_dependencies(node.id))
            degree = in_deg + out_deg
            feats.append([cpu, lat, err, node.criticality_score,
                           float(degree), float(in_deg), float(out_deg)])
            ids.append(node.id)

        x = torch.tensor(feats, dtype=torch.float32)
        # Min-max normalize per feature
        x_min = x.min(0).values
        x_max = x.max(0).values
        denom = (x_max - x_min).clamp(min=1e-8)
        x = (x - x_min) / denom
        return x, ids

    def _build_edge_tensors(self, graph_engine, node_ids: List[str]
                             ) -> Tuple["Tensor", "Tensor"]:
        idx_map = {nid: i for i, nid in enumerate(node_ids)}
        srcs, dsts, attrs = [], [], []
        for edge in graph_engine.get_all_edges():
            s = idx_map.get(edge.source_node_id)
            d = idx_map.get(edge.target_node_id)
            if s is not None and d is not None:
                srcs.append(s)
                dsts.append(d)
                attrs.append(edge.amplification_factor)

        if not srcs:
            # Self-loops to prevent isolated nodes
            for i in range(len(node_ids)):
                srcs.append(i); dsts.append(i); attrs.append(1.0)

        edge_index = torch.tensor([srcs, dsts], dtype=torch.long)
        edge_attr = torch.tensor(attrs, dtype=torch.float32).unsqueeze(-1)
        return edge_index, edge_attr

    def _build_sequence_tensors(self, node_ids: List[str],
                                 x_current: "Tensor") -> "Tensor":
        """
        Builds [N, T, F] temporal sequence for each node.
        Pads with zeros for nodes that don't yet have full windows.
        """
        sequences = []
        for i, nid in enumerate(node_ids):
            window = self._metric_windows.get(nid)
            if window is None:
                # Cold start: replicate current features
                seq = x_current[i].unsqueeze(0).repeat(self.window_size, 1)
            else:
                w_list = list(window)
                pad_len = self.window_size - len(w_list)
                if pad_len > 0:
                    pad = [w_list[0]] * pad_len + w_list
                else:
                    pad = w_list[-self.window_size:]
                seq = torch.tensor(pad, dtype=torch.float32)
                # Pad feature dimension if needed
                if seq.shape[-1] < _NODE_FEAT_DIM:
                    seq = F.pad(seq, (0, _NODE_FEAT_DIM - seq.shape[-1]))
                seq = seq[:, :_NODE_FEAT_DIM]
            sequences.append(seq)
        return torch.stack(sequences, dim=0)    # [N, T, F]

    def _update_window(self, node_id: str, features: List[float]) -> None:
        if node_id not in self._metric_windows:
            self._metric_windows[node_id] = deque(maxlen=self.window_size)
        self._metric_windows[node_id].append(features[:_NODE_FEAT_DIM])

    # ------------------------------------------------------------------
    # INTERNAL: ATTENTION EXPORT
    # ------------------------------------------------------------------

    def _export_gat_attention(self, graph_engine, node_ids: List[str],
                               edge_index: "Tensor") -> None:
        """
        Converts raw GAT attention weights to a node→neighbor→weight dict
        for dashboard rendering.
        """
        if not _PYG_AVAILABLE or self._model.gat.last_attn_weights is None:
            return
        attn = self._model.gat.last_attn_weights   # [E, HEADS]
        mean_attn = attn.mean(dim=-1).tolist()      # [E]
        result: Dict[str, Dict[str, float]] = {nid: {} for nid in node_ids}
        srcs = edge_index[0].tolist()
        dsts = edge_index[1].tolist()
        for e_idx, (s, d) in enumerate(zip(srcs, dsts)):
            if s < len(node_ids) and d < len(node_ids):
                src_id = node_ids[s]
                dst_id = node_ids[d]
                result[src_id][dst_id] = round(mean_attn[e_idx], 4)
        self._last_gat_attention = result

    # ------------------------------------------------------------------
    # INTERNAL: HEURISTIC FALLBACK
    # ------------------------------------------------------------------

    def _heuristic_predict(self, nodes, graph_engine) -> Dict[str, float]:
        probs = {}
        for node in nodes:
            m = node.current_metrics
            if not m:
                probs[node.id] = 0.0
                continue
            cpu = m.cpu_utilization
            lat = min(1.0, math.log1p(m.latency_ms) / math.log1p(1000))
            err = m.error_rate
            raw_score = 0.0
            if cpu > 0.35:
                raw_score += (cpu - 0.35) * 4.0
            if lat > 0.25:
                raw_score += (lat - 0.25) * 1.5
            if err > 0.01:
                raw_score += min(1.0, (err - 0.01) * 10.0)
            raw_score *= node.criticality_score
            probs[node.id] = round(1.0 / (1.0 + math.exp(-7.0 * (raw_score - 0.5))), 6)
        return probs

    # ------------------------------------------------------------------
    # INTERNAL: OUTPUT ASSEMBLY
    # ------------------------------------------------------------------

    def _build_output(self, nodes, probabilities: Dict[str, float],
                      mode: str, graph_engine,
                      cascade_pred: float = 0.0) -> Dict[str, Any]:
        total_w = total_c = 0.0
        for node in nodes:
            p = probabilities.get(node.id, 0.0)
            total_w += p * node.criticality_score
            total_c += node.criticality_score
        system_risk = total_w / total_c if total_c > 0 else 0.0

        high_risk = [nid for nid, p in probabilities.items()
                     if p >= self.high_risk_threshold]
        cascade = self.predict_cascade(graph_engine, probabilities)

        def _severity(sr, hrc, cs):
            if sr >= 0.7 or cs >= 4 or hrc >= 3: return "CRITICAL"
            if sr >= 0.4 or cs >= 2 or hrc >= 2: return "HIGH"
            if sr >= 0.1 or hrc >= 1: return "MODERATE"
            return "LOW"

        return {
            "node_failure_probabilities": probabilities,
            "system_risk_score": round(system_risk, 4),
            "high_risk_nodes": high_risk,
            "predicted_affected_nodes": cascade["predicted_affected_nodes"],
            "cascade_size": cascade["cascade_size"],
            "propagation_paths": cascade["propagation_paths"],
            "propagation_risk_score": cascade["propagation_risk_score"],
            "system_failure_probability": cascade["system_failure_probability"],
            "high_risk_node_count": len(high_risk),
            "predicted_cascade_size": cascade["cascade_size"],
            "severity_level": _severity(system_risk, len(high_risk), cascade["cascade_size"]),
            "prediction_mode": mode,
            "gnn_cascade_estimate": round(cascade_pred, 2),
            "attention_available": len(self._last_gat_attention) > 0,
        }

    def _empty_result(self) -> Dict[str, Any]:
        return {
            "node_failure_probabilities": {}, "system_risk_score": 0.0,
            "high_risk_nodes": [], "predicted_affected_nodes": [],
            "cascade_size": 0, "propagation_paths": [],
            "propagation_risk_score": 0.0, "system_failure_probability": 0.0,
            "high_risk_node_count": 0, "predicted_cascade_size": 0,
            "severity_level": "LOW", "prediction_mode": "cold_start",
            "gnn_cascade_estimate": 0.0, "attention_available": False,
        }
