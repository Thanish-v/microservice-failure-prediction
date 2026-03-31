import React from 'react';
import NexusDashboard from './components/NexusDashboard';

/**
 * NEXUS — Application root
 *
 * NexusDashboard is the single-page entry point containing:
 *   • GNN graph view (Cytoscape.js, risk-colored nodes, attention-weighted edges)
 *   • Attention heatmap panel (GAT edge weights)
 *   • RL action panel (LinUCB decisions + reward history)
 *   • Causal analysis panel (Granger edges + counterfactual query)
 *   • Observability status indicators (Prometheus / Jaeger)
 */
export default function App() {
  return <NexusDashboard />;
}
