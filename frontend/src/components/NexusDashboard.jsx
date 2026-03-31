import React, { useState, useEffect, useRef, useCallback } from 'react';
import CytoscapeComponent from 'react-cytoscapejs';

const riskColor = (prob) => {
  if (prob >= 0.7) return '#EF4444';
  if (prob >= 0.4) return '#F97316';
  if (prob >= 0.15) return '#EAB308';
  return '#10B981';
};

const severityBadge = {
  CRITICAL: 'bg-red-600 text-white',
  HIGH: 'bg-orange-500 text-white',
  MODERATE: 'bg-yellow-400 text-gray-900',
  LOW: 'bg-emerald-500 text-white',
};

const actionBadge = {
  RESTART: 'bg-red-700 text-white',
  SCALE_OUT: 'bg-blue-600 text-white',
  REROUTE: 'bg-purple-600 text-white',
  NONE: 'bg-gray-600 text-white',
};

function GNNGraphView({ graphData, attentionHeatmap, onNodeClick }) {
  const elements = [];
  if (graphData?.nodes) {
    graphData.nodes.forEach(node => {
      const prob = node.failure_probability ?? node.calculated_risk_score ?? 0;
      elements.push({ data: { id: node.id, label: node.name.replace('Service-', 'S'), prob, bgColor: riskColor(prob), size: 40 + prob * 30 } });
    });
    graphData.edges.forEach(edge => {
      const attnWeight = attentionHeatmap?.[edge.source]?.[edge.target] ?? 0;
      elements.push({ data: { source: edge.source, target: edge.target, amp: edge.amplification_factor, attn: attnWeight, lineColor: attnWeight > 0.3 ? '#F97316' : '#4b5563', lineWidth: 1 + attnWeight * 5 } });
    });
  }
  const layout = { name: 'cose', animate: true, animationDuration: 600, nodeRepulsion: 4500, padding: 40 };
  const stylesheet = [
    { selector: 'node', style: { label: 'data(label)', color: '#fff', 'background-color': 'data(bgColor)', 'text-valign': 'center', 'text-halign': 'center', 'font-size': '11px', 'font-weight': '600', width: 'data(size)', height: 'data(size)', 'border-width': 2, 'border-color': '#1f2937' } },
    { selector: 'edge', style: { width: 'data(lineWidth)', 'line-color': 'data(lineColor)', 'target-arrow-color': 'data(lineColor)', 'target-arrow-shape': 'triangle', 'curve-style': 'bezier', 'arrow-scale': 1.2 } },
    { selector: ':selected', style: { 'border-width': 4, 'border-color': '#3b82f6' } }
  ];
  return (
    <div className="w-full h-full bg-gray-900 rounded-lg border border-gray-800 overflow-hidden relative">
      <CytoscapeComponent elements={elements} style={{ width: '100%', height: '100%' }} stylesheet={stylesheet} layout={layout}
        cy={(cy) => { cy.on('tap', 'node', evt => onNodeClick?.(evt.target.data('id'))); cy.layout(layout).run(); cy.fit(); }} />
      {elements.length === 0 && <div className="absolute inset-0 flex items-center justify-center text-gray-500">Initialize a graph to begin.</div>}
      <div className="absolute bottom-2 left-2 flex gap-2 text-xs">
        {[['#10B981','Low'],['#EAB308','Moderate'],['#F97316','High'],['#EF4444','Critical']].map(([c,l]) => (
          <div key={l} className="flex items-center gap-1"><div style={{background:c}} className="w-3 h-3 rounded-full"/><span className="text-gray-400">{l}</span></div>
        ))}
        <div className="flex items-center gap-1 ml-2"><div style={{background:'#F97316',height:'2px',width:'16px'}}/><span className="text-gray-400">Attention edge</span></div>
      </div>
    </div>
  );
}

function AttentionHeatmapPanel({ heatmap, graphData }) {
  const allNodes = graphData?.nodes?.map(n => ({ id: n.id, name: n.name })) ?? [];
  if (!heatmap || Object.keys(heatmap).length === 0) return <div className="h-full flex items-center justify-center text-gray-500 text-sm">Attention weights available after model trains.</div>;
  const nodeMap = Object.fromEntries(allNodes.map(n => [n.id, n.name]));
  return (
    <div className="overflow-auto h-full">
      <p className="text-xs text-gray-400 mb-2">GAT attention weights</p>
      <table className="w-full text-xs border-collapse">
        <thead><tr className="text-gray-400"><th className="text-left pb-1 pr-2">Source</th><th className="text-left pb-1 pr-2">Target</th><th className="text-left pb-1">Attention</th></tr></thead>
        <tbody>
          {Object.entries(heatmap).flatMap(([src, targets]) => Object.entries(targets).map(([dst, weight]) => {
            const pct = Math.round(weight * 100);
            return (
              <tr key={`${src}-${dst}`} className="border-t border-gray-800">
                <td className="py-1 pr-2 text-blue-300">{nodeMap[src] ?? src}</td>
                <td className="py-1 pr-2 text-gray-300">{nodeMap[dst] ?? dst}</td>
                <td className="py-1"><div className="flex items-center gap-2"><div className="h-2 rounded" style={{width:`${pct}%`,background:`rgba(249,115,22,${0.3+weight*0.7})`,minWidth:'2px',maxWidth:'80px'}}/><span className="text-gray-400">{pct}%</span></div></td>
              </tr>
            );
          }))}
        </tbody>
      </table>
    </div>
  );
}

function RLActionPanel({ rlDecision, actionHistory }) {
  return (
    <div className="space-y-3">
      {rlDecision && (
        <div className={`rounded-lg p-3 border ${rlDecision.action_taken !== 'NONE' ? 'bg-gray-800 border-blue-600' : 'bg-gray-800 border-gray-700'}`}>
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs text-gray-400">Latest RL decision</span>
            <span className={`text-xs px-2 py-0.5 rounded font-medium ${actionBadge[rlDecision.action_taken] ?? 'bg-gray-600 text-white'}`}>{rlDecision.action_taken}</span>
          </div>
          {rlDecision.action_taken !== 'NONE' && <div className="text-xs text-blue-300 mb-2 font-medium">Action fired on: {rlDecision.target_nodes?.join(', ')}</div>}
          <div className="grid grid-cols-2 gap-1 text-xs">
            <span className="text-gray-400">Risk before:</span>
            <span className="text-white">{rlDecision.risk_before != null && !isNaN(rlDecision.risk_before) ? (rlDecision.risk_before * 100).toFixed(1) + '%' : '—'}</span>
            <span className="text-gray-400">Predicted after:</span>
            <span className="text-emerald-400">{rlDecision.predicted_risk_after != null && !isNaN(rlDecision.predicted_risk_after) ? (rlDecision.predicted_risk_after * 100).toFixed(1) + '%' : '—'}</span>
            <span className="text-gray-400">UCB score:</span>
            <span className="text-blue-300">{rlDecision.ucb_score != null ? rlDecision.ucb_score.toFixed(3) : '—'}</span>
            <span className="text-gray-400">{rlDecision.reason ? 'Reason:' : 'Targets:'}</span>
            <span className="text-gray-300 truncate">{rlDecision.reason ?? rlDecision.target_nodes?.join(', ') ?? '—'}</span>
          </div>
          {rlDecision.all_ucb_scores && (
            <div className="mt-2">
              <p className="text-xs text-gray-500 mb-1">UCB scores by action</p>
              {Object.entries(rlDecision.all_ucb_scores).map(([action, score]) => (
                <div key={action} className="flex items-center gap-2 mb-1">
                  <span className="text-xs text-gray-400 w-20">{action}</span>
                  <div className="flex-1 bg-gray-700 rounded h-1.5"><div className="h-1.5 rounded bg-blue-500" style={{width:`${Math.min(100,score*50)}%`}}/></div>
                  <span className="text-xs text-gray-400">{score.toFixed(3)}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
      <div>
        <p className="text-xs text-gray-400 mb-1">Recent actions (newest first)</p>
        <div className="space-y-1 max-h-40 overflow-y-auto">
          {(actionHistory ?? []).slice().reverse().map((record, i) => (
            <div key={i} className="flex items-center gap-2 text-xs py-1 border-b border-gray-800">
              <span className={`px-1.5 rounded text-xs ${actionBadge[record.action]}`}>{record.action}</span>
              <span className="text-gray-400">tick {record.tick_id}</span>
              <span className="text-gray-500">risk {(record.risk_before*100).toFixed(0)}%→{(record.risk_after*100).toFixed(0)}%</span>
              <span className={record.reward > 0 ? 'text-emerald-400' : 'text-red-400'}>R={record.reward?.toFixed(2)}</span>
            </div>
          ))}
          {(!actionHistory || actionHistory.length === 0) && <p className="text-gray-600 text-xs">No actions taken yet.</p>}
        </div>
      </div>
    </div>
  );
}

function CausalPanel({ causalEdges, graphData }) {
  const [queryFrom, setQueryFrom] = useState('');
  const [queryTo, setQueryTo] = useState('');
  const [cfResult, setCfResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const nodes = graphData?.nodes ?? [];
  const runCounterfactual = async () => {
    if (!queryFrom || !queryTo) return;
    setLoading(true);
    try {
      const res = await fetch('/api/causal/counterfactual/', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ intervention_node: queryFrom, outcome_node: queryTo, intervention_value: 0.0 }) });
      setCfResult(await res.json());
    } catch (e) { setCfResult({ error: e.message }); } finally { setLoading(false); }
  };
  return (
    <div className="space-y-3">
      <div>
        <p className="text-xs text-gray-400 mb-1">Discovered causal edges (Granger p &lt; 0.05)</p>
        <div className="max-h-28 overflow-y-auto space-y-1">
          {(causalEdges ?? []).filter(e => e.is_significant).slice(0, 8).map((e, i) => (
            <div key={i} className="flex items-center gap-2 text-xs py-0.5">
              <span className="text-blue-300 truncate w-24">{e.source}</span>
              <span className="text-gray-500">→</span>
              <span className="text-gray-300 truncate w-24">{e.target}</span>
              <div className="flex-1 bg-gray-700 rounded h-1.5"><div className="h-1.5 rounded bg-orange-500" style={{width:`${e.causal_effect*100}%`}}/></div>
              <span className="text-gray-400">{(e.causal_effect*100).toFixed(0)}%</span>
            </div>
          ))}
          {(causalEdges ?? []).filter(e => e.is_significant).length === 0 && <p className="text-gray-600 text-xs">Run causal discovery via POST /api/causal/discover/</p>}
        </div>
      </div>
      <div className="bg-gray-800 rounded p-2 border border-gray-700">
        <p className="text-xs text-gray-400 mb-2">Counterfactual query</p>
        <p className="text-xs text-gray-500 mb-1">If A were healthy, would B still fail?</p>
        <div className="flex gap-2 mb-2">
          <select className="flex-1 bg-gray-700 text-white text-xs rounded px-2 py-1 border border-gray-600" value={queryFrom} onChange={e => setQueryFrom(e.target.value)}>
            <option value="">Intervention (A)</option>
            {nodes.map(n => <option key={n.id} value={n.id}>{n.name}</option>)}
          </select>
          <select className="flex-1 bg-gray-700 text-white text-xs rounded px-2 py-1 border border-gray-600" value={queryTo} onChange={e => setQueryTo(e.target.value)}>
            <option value="">Outcome (B)</option>
            {nodes.map(n => <option key={n.id} value={n.id}>{n.name}</option>)}
          </select>
        </div>
        <button onClick={runCounterfactual} disabled={loading || !queryFrom || !queryTo} className="w-full bg-blue-600 text-white text-xs rounded px-3 py-1.5 hover:bg-blue-500 disabled:opacity-40 transition">
          {loading ? 'Computing...' : 'Run counterfactual'}
        </button>
        {cfResult && !cfResult.error && (
          <div className="mt-2 text-xs space-y-1">
            <div className="flex justify-between"><span className="text-gray-400">Factual risk of {cfResult.outcome_node}:</span><span className="text-white">{(cfResult.factual_risk*100).toFixed(1)}%</span></div>
            <div className="flex justify-between"><span className="text-gray-400">If {cfResult.intervention_node} healthy:</span><span className="text-emerald-400">{(cfResult.counterfactual_risk*100).toFixed(1)}%</span></div>
            <div className="flex justify-between"><span className="text-gray-400">Causal effect:</span><span className="text-orange-400">{(cfResult.causal_effect_estimate*100).toFixed(1)}%</span></div>
            <p className="text-gray-500 mt-1 leading-relaxed">{cfResult.explanation}</p>
          </div>
        )}
        {cfResult?.error && <p className="text-red-400 text-xs mt-1">{cfResult.error}</p>}
      </div>
    </div>
  );
}

function FaultPanel({ graphData, API }) {
  const [faultLog, setFaultLog] = useState([]);
  const [faultTarget, setFaultTarget] = useState('random');
  const [faultType, setFaultType] = useState('cpu_spike');
  const [faultMag, setFaultMag] = useState(1.0);
  const injectFault = async () => {
    const nodes = graphData?.nodes ?? [];
    if (!nodes.length) return;
    const shuffled = faultTarget === 'random' ? [...nodes].sort(() => Math.random() - 0.5).slice(0, 3)
      : faultTarget === 'all' ? nodes
      : nodes.filter(n => n.id === faultTarget);
    const results = await Promise.all(shuffled.map(node =>
      fetch(`${API}/fault/inject/`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ target_node_id: node.id, fault_type: faultType, magnitude: faultMag, duration_ticks: 15 }) })
        .then(r => r.ok ? node.name : null)
    ));
    const hit = results.filter(Boolean);
    setFaultLog(prev => [{ time: new Date().toLocaleTimeString(), nodes: hit.join(', '), type: faultType, mag: faultMag }, ...prev.slice(0, 4)]);
  };
  return (
    <div className="space-y-3">
      <p className="text-xs text-gray-400">Inject a fault into the service mesh</p>
      <div className="space-y-2">
        <div>
          <p className="text-xs text-gray-500 mb-1">Target node</p>
          <select className="w-full bg-gray-700 text-white text-xs rounded px-2 py-1.5 border border-gray-600" value={faultTarget} onChange={e => setFaultTarget(e.target.value)}>
            <option value="random">3 random nodes</option>
            <option value="all">All nodes (nuclear)</option>
            {(graphData?.nodes ?? []).map(n => <option key={n.id} value={n.id}>{n.name} (risk: {(n.failure_probability*100).toFixed(0)}%)</option>)}
          </select>
        </div>
        <div>
          <p className="text-xs text-gray-500 mb-1">Fault type</p>
          <select className="w-full bg-gray-700 text-white text-xs rounded px-2 py-1.5 border border-gray-600" value={faultType} onChange={e => setFaultType(e.target.value)}>
            <option value="cpu_spike">CPU spike</option>
            <option value="latency_spike">Latency spike</option>
            <option value="error_spike">Error burst</option>
          </select>
        </div>
        <div>
          <div className="flex justify-between text-xs mb-1"><span className="text-gray-500">Magnitude</span><span className="text-white font-medium">{Math.round(faultMag*100)}%</span></div>
          <input type="range" min="0.1" max="1.0" step="0.1" value={faultMag} onChange={e => setFaultMag(parseFloat(e.target.value))} className="w-full"/>
          <div className="flex justify-between text-xs text-gray-600 mt-0.5"><span>Mild</span><span>Maximum</span></div>
        </div>
        <button onClick={injectFault} disabled={!graphData} className="w-full bg-orange-700 hover:bg-orange-600 text-white text-xs font-medium rounded px-3 py-2 transition disabled:opacity-40">
          Fire Fault Injection
        </button>
      </div>
      {faultLog.length > 0 && (
        <div>
          <p className="text-xs text-gray-400 mb-1">Injection log</p>
          {faultLog.map((f, i) => (
            <div key={i} className="text-xs py-1.5 border-b border-gray-800">
              <div className="flex justify-between"><span className="text-orange-400 font-medium">{f.type.replace('_', ' ')}</span><span className="text-gray-500">{f.time}</span></div>
              <div className="text-gray-400 mt-0.5">→ {f.nodes} at {Math.round(f.mag*100)}% magnitude</div>
            </div>
          ))}
        </div>
      )}
      {faultLog.length === 0 && <div className="text-xs text-gray-600 text-center py-4">No faults injected yet.<br/>Select a target and fire.</div>}
    </div>
  );
}

function SimModal({ graphData, onClose, onPlay }) {
  const [cfg, setCfg] = useState(() => {
    const c = {};
    (graphData?.nodes ?? []).forEach(n => { c[n.id] = { magnitude: 0.8, faultType: 'cpu_spike', enabled: true }; });
    return c;
  });
  const update = (nodeId, key, value) => setCfg(prev => ({ ...prev, [nodeId]: { ...prev[nodeId], [key]: value } }));
  return (
    <div style={{position:'fixed',inset:0,background:'rgba(0,0,0,0.75)',zIndex:100,display:'flex',alignItems:'center',justifyContent:'center',padding:'20px'}}>
      <div style={{background:'#111827',border:'1px solid #374151',borderRadius:'12px',width:'100%',maxWidth:'560px',maxHeight:'85vh',display:'flex',flexDirection:'column'}}>
        <div style={{padding:'20px 24px',borderBottom:'1px solid #1f2937',display:'flex',alignItems:'center',justifyContent:'space-between'}}>
          <div>
            <div style={{fontSize:'15px',fontWeight:500,color:'#f9fafb'}}>Simulation Mode</div>
            <div style={{fontSize:'12px',color:'#6b7280',marginTop:'2px'}}>Configure per-node faults — RL engine will autonomously heal the system</div>
          </div>
          <button onClick={onClose} style={{background:'none',border:'none',color:'#6b7280',fontSize:'20px',cursor:'pointer',lineHeight:1}}>×</button>
        </div>
        <div style={{overflowY:'auto',padding:'16px 24px',flex:1}}>
          <div style={{display:'grid',gridTemplateColumns:'1fr 1fr',gap:'8px',marginBottom:'8px',paddingBottom:'8px',borderBottom:'1px solid #1f2937'}}>
            <span style={{fontSize:'11px',color:'#4b5563',fontWeight:500}}>SERVICE</span>
            <span style={{fontSize:'11px',color:'#4b5563',fontWeight:500}}>FAULT TYPE / MAGNITUDE</span>
          </div>
          {(graphData?.nodes ?? []).map(node => {
            const c = cfg[node.id] || { magnitude: 0.8, faultType: 'cpu_spike', enabled: true };
            return (
              <div key={node.id} style={{display:'grid',gridTemplateColumns:'1fr 1fr',gap:'8px',alignItems:'center',padding:'8px 0',borderBottom:'1px solid #1a2035'}}>
                <div style={{display:'flex',alignItems:'center',gap:'8px'}}>
                  <input type="checkbox" checked={c.enabled !== false} onChange={e => update(node.id, 'enabled', e.target.checked)} style={{accentColor:'#7c3aed'}}/>
                  <div>
                    <div style={{fontSize:'13px',color:'#e5e7eb',fontWeight:500}}>{node.name}</div>
                    <div style={{fontSize:'11px',color:'#6b7280'}}>criticality {node.criticality_score?.toFixed(1)}</div>
                  </div>
                </div>
                <div style={{display:'flex',flexDirection:'column',gap:'6px',opacity:c.enabled===false?0.4:1}}>
                  <select value={c.faultType} onChange={e => update(node.id, 'faultType', e.target.value)} disabled={c.enabled===false}
                    style={{background:'#1f2937',border:'1px solid #374151',borderRadius:'6px',color:'#e5e7eb',fontSize:'11px',padding:'3px 6px'}}>
                    <option value="cpu_spike">CPU spike</option>
                    <option value="latency_spike">Latency spike</option>
                    <option value="error_spike">Error burst</option>
                  </select>
                  <div style={{display:'flex',alignItems:'center',gap:'6px'}}>
                    <input type="range" min="0.1" max="1.0" step="0.1" value={c.magnitude} disabled={c.enabled===false}
                      onChange={e => update(node.id, 'magnitude', parseFloat(e.target.value))} style={{flex:1,accentColor:'#7c3aed'}}/>
                    <span style={{fontSize:'11px',color:'#9ca3af',minWidth:'30px',textAlign:'right'}}>{Math.round(c.magnitude*100)}%</span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
        <div style={{padding:'16px 24px',borderTop:'1px solid #1f2937',display:'flex',gap:'10px',alignItems:'center'}}>
          <div style={{fontSize:'12px',color:'#6b7280',flex:1}}>Faults persist until RL heals each node. Watch risk drop to zero.</div>
          <button onClick={onClose} style={{padding:'8px 16px',fontSize:'13px',background:'none',border:'1px solid #374151',borderRadius:'8px',color:'#9ca3af',cursor:'pointer'}}>Cancel</button>
          <button onClick={() => onPlay(cfg)} style={{padding:'8px 20px',fontSize:'13px',fontWeight:500,background:'#6d28d9',border:'none',borderRadius:'8px',color:'white',cursor:'pointer'}}>Play Simulation</button>
        </div>
      </div>
    </div>
  );
}

export default function NexusDashboard() {
  const [graphData, setGraphData] = useState(null);
  const [intelligence, setIntelligence] = useState(null);
  const [attentionHeatmap, setAttentionHeatmap] = useState({});
  const [rlDecision, setRlDecision] = useState(null);
  const [actionHistory, setActionHistory] = useState([]);
  const [causalEdges, setCausalEdges] = useState([]);
  const [obStatus, setObStatus] = useState(null);
  const [running, setRunning] = useState(false);
  const [tick, setTick] = useState(0);
  const [activePanel, setActivePanel] = useState('graph');
  const [selectedNode, setSelectedNode] = useState(null);
  const intervalRef = useRef(null);

  const [simMode, setSimMode] = useState(false);
  const [simModalOpen, setSimModalOpen] = useState(false);
  const [simLog, setSimLog] = useState([]);

  const API = '/api';

  const fetchGraphState = useCallback(async () => {
    const res = await fetch(`${API}/graph/`);
    if (res.ok) setGraphData(await res.json());
  }, []);

  const stopSim = useCallback(() => {
    setRunning(false);
    clearInterval(intervalRef.current);
  }, []);

  const runTick = useCallback(async () => {
    try {
      const res = await fetch(`${API}/simulation/run/`, { method: 'POST' });
      if (!res.ok) { console.warn('Tick error:', res.status); return; }
      const data = await res.json();
      setTick(data.tick ?? 0);
      setIntelligence(data.intelligence);
      if (data.rl_decision) {
        setRlDecision(data.rl_decision);
        if (simMode && data.rl_decision.action_taken !== 'NONE') {
          const d = data.rl_decision;
          setSimLog(prev => [...prev, `Tick ${data.tick}: RL fired ${d.action_taken} on ${(d.target_nodes||[]).join(', ')} — risk ${(d.risk_before*100).toFixed(0)}% → ${(d.predicted_risk_after*100).toFixed(0)}%`]);
        }
      }
      if (data.causal_edges_updated) {
        const cr = await fetch(`${API}/causal/discover/`, { method: 'POST' });
        if (cr.ok) { const cd = await cr.json(); setCausalEdges(cd.causal_edges ?? []); }
      }
      await fetchGraphState();
      const hr = await fetch(`${API}/rl/history/?n=15`);
      if (hr.ok) { const hd = await hr.json(); setActionHistory(hd.history ?? []); }
      if (data.tick % 5 === 0) {
        const ar = await fetch(`${API}/gnn/attention/`);
        if (ar.ok) { const ad = await ar.json(); if (ad.available) setAttentionHeatmap(ad.heatmap ?? {}); }
      }
    } catch (e) { console.error('Tick error', e); }
  }, [fetchGraphState, simMode]);

  const startSim = useCallback(() => {
    setRunning(true);
    intervalRef.current = setInterval(runTick, 1500);
  }, [runTick]);

  useEffect(() => {
    fetch(`${API}/observability/status/`).then(r => r.ok ? r.json() : null).then(d => setObStatus(d));
  }, []);

  const initGraph = async () => {
    const res = await fetch(`${API}/graph/init/`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ num_services: 10, density: 0.35 }) });
    if (res.ok) await fetchGraphState();
  };

  const playSimulation = async (cfg) => {
    const nodes = graphData?.nodes ?? [];
    if (!nodes.length) return;
    setSimModalOpen(false);
    setSimMode(true);
    setSimLog([]);
    const enabledNodes = nodes.filter(n => cfg[n.id]?.enabled !== false);
    await Promise.all(enabledNodes.map(node => {
      const c = cfg[node.id] || { magnitude: 0.8, faultType: 'cpu_spike' };
      return fetch(`${API}/fault/inject/`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target_node_id: node.id, fault_type: c.faultType, magnitude: c.magnitude, duration_ticks: 999 }) });
    }));
    setSimLog([`Simulation started — ${enabledNodes.length} nodes faulted. RL engine working to recover the system.`]);
    if (!running) startSim();
  };

  const stopSimMode = async () => {
    setSimMode(false);
    setSimLog([]);
    stopSim();
    await fetch(`${API}/fault/heal-all/`, { method: 'POST' });
  };

  const severityLabel = intelligence?.severity_level ?? 'LOW';
  const sysRisk = intelligence?.system_risk_score ?? 0;

  const panels = [
    { key: 'graph', label: 'GNN Graph' },
    { key: 'fault', label: 'Faults' },
    { key: 'rl', label: 'RL Actions' },
    { key: 'causal', label: 'Causal' },
  ];

  return (
    <>
      <div className="flex flex-col h-screen bg-gray-950 text-gray-100 font-sans">
        <header className="flex items-center justify-between px-6 py-3 bg-gray-900 border-b border-gray-800">
          <div className="flex items-center gap-3">
            <div className="w-2 h-2 rounded-full bg-blue-500 animate-pulse"/>
            <h1 className="text-lg font-medium tracking-tight">NEXUS — Intelligent Failure Prediction Platform</h1>
            <span className="text-xs text-gray-500">tick {tick}</span>
          </div>
          <div className="flex items-center gap-3">
            {obStatus && (
              <div className="flex gap-2 text-xs">
                <span className={obStatus.prometheus_available ? 'text-emerald-400' : 'text-gray-600'}>● Prometheus</span>
                <span className={obStatus.jaeger_available ? 'text-emerald-400' : 'text-gray-600'}>● Jaeger</span>
                <span className="text-blue-300">● {obStatus.active_source}</span>
              </div>
            )}
            <button onClick={initGraph} className="px-3 py-1.5 text-xs bg-gray-700 hover:bg-gray-600 rounded transition">Init Graph</button>
            {simMode ? (
              <button onClick={stopSimMode} className="px-3 py-1.5 text-xs bg-purple-700 hover:bg-purple-600 rounded transition font-medium">Exit Sim Mode</button>
            ) : (
              <button onClick={() => setSimModalOpen(true)} disabled={!graphData} className="px-3 py-1.5 text-xs bg-purple-700 hover:bg-purple-600 rounded transition disabled:opacity-40">Simulation Mode</button>
            )}
            <button onClick={running ? stopSim : startSim} disabled={!graphData}
              className={`px-4 py-1.5 text-xs rounded font-medium transition disabled:opacity-40 ${running ? 'bg-red-700 hover:bg-red-600' : 'bg-blue-600 hover:bg-blue-500'}`}>
              {running ? 'Stop' : 'Run'}
            </button>
          </div>
        </header>

        <div className="px-6 py-2 bg-gray-900 border-b border-gray-800 flex items-center gap-6">
          <div className="flex items-center gap-3 flex-1">
            <span className="text-xs text-gray-400">System risk</span>
            <div className="flex-1 h-2 bg-gray-700 rounded overflow-hidden max-w-xs">
              <div className="h-2 rounded transition-all duration-500" style={{width:`${sysRisk*100}%`,background:riskColor(sysRisk)}}/>
            </div>
            <span className="text-sm font-medium" style={{color:riskColor(sysRisk)}}>{(sysRisk*100).toFixed(1)}%</span>
            <span className={`text-xs px-2 py-0.5 rounded font-medium ${severityBadge[severityLabel]}`}>{severityLabel}</span>
          </div>
          {intelligence && (
            <div className="flex gap-6 text-xs text-gray-400">
              <span>Mode: <span className="text-blue-300">{intelligence.prediction_mode}</span></span>
              <span>Cascade: <span className="text-white">{intelligence.cascade_size ?? 0}</span></span>
              <span>High-risk: <span className="text-orange-400">{intelligence.high_risk_node_count ?? 0}</span></span>
            </div>
          )}
        </div>

        {simMode && (
          <div style={{background:'#1e1040',borderBottom:'1px solid #4c1d95'}} className="px-6 py-2 flex items-center gap-4">
            <div className="w-2 h-2 rounded-full bg-purple-400" style={{animation:'pulse 1s infinite'}}/>
            <span className="text-xs text-purple-300 font-medium">Simulation Mode active — RL engine self-healing</span>
            <div className="flex-1 max-w-xs">
              {simLog.length > 0 && <span className="text-xs text-purple-400 truncate block">{simLog[simLog.length-1]}</span>}
            </div>
            <span className="text-xs text-purple-500">{simLog.length} RL actions fired</span>
          </div>
        )}

        <div className="flex flex-1 overflow-hidden">
          <div className="flex-1 p-4">
            <GNNGraphView graphData={graphData} attentionHeatmap={attentionHeatmap} onNodeClick={setSelectedNode}/>
          </div>

          <div className="w-80 flex flex-col border-l border-gray-800">
            <div className="flex border-b border-gray-800">
              {panels.map(p => (
                <button key={p.key} onClick={() => setActivePanel(p.key)}
                  className={`flex-1 py-2 text-xs font-medium transition ${activePanel === p.key ? 'text-white border-b-2 border-blue-500' : 'text-gray-500 hover:text-gray-300'}`}>
                  {p.label}
                </button>
              ))}
            </div>

            <div className="flex-1 overflow-auto p-4">
              {activePanel === 'graph' && (
                <div className="space-y-3">
                  {selectedNode && graphData && (() => {
                    const node = graphData.nodes?.find(n => n.id === selectedNode);
                    if (!node) return null;
                    const prob = node.failure_probability ?? 0;
                    return (
                      <div className="bg-gray-800 rounded p-3 border border-gray-700">
                        <p className="text-sm font-medium mb-2">{node.name}</p>
                        <div className="text-xs space-y-1">
                          <div className="flex justify-between"><span className="text-gray-400">Failure probability:</span><span style={{color:riskColor(prob)}}>{(prob*100).toFixed(1)}%</span></div>
                          <div className="flex justify-between"><span className="text-gray-400">Criticality:</span><span className="text-white">{node.criticality_score?.toFixed(1)}</span></div>
                        </div>
                      </div>
                    );
                  })()}
                  <div>
                    <p className="text-xs text-gray-400 mb-2">High-risk nodes</p>
                    {(intelligence?.high_risk_nodes ?? []).map(nid => {
                      const node = graphData?.nodes?.find(n => n.id === nid);
                      const prob = intelligence?.node_failure_probabilities?.[nid] ?? 0;
                      return (
                        <div key={nid} className="flex items-center justify-between py-1 border-b border-gray-800 cursor-pointer hover:bg-gray-800" onClick={() => setSelectedNode(nid)}>
                          <span className="text-xs text-gray-300">{node?.name ?? nid}</span>
                          <span className="text-xs" style={{color:riskColor(prob)}}>{(prob*100).toFixed(0)}%</span>
                        </div>
                      );
                    })}
                    {(intelligence?.high_risk_nodes ?? []).length === 0 && <p className="text-xs text-gray-600">No high-risk nodes.</p>}
                  </div>
                  {(intelligence?.propagation_paths ?? []).length > 0 && (
                    <div>
                      <p className="text-xs text-gray-400 mb-1">Predicted cascade paths</p>
                      {intelligence.propagation_paths.map((path, i) => (
                        <div key={i} className="text-xs text-gray-500 mb-1">{path.join(' → ')}</div>
                      ))}
                    </div>
                  )}
                </div>
              )}
              {activePanel === 'fault' && <FaultPanel graphData={graphData} API={API}/>}
              {activePanel === 'rl' && <RLActionPanel rlDecision={rlDecision} actionHistory={actionHistory}/>}
              {activePanel === 'causal' && <CausalPanel causalEdges={causalEdges} graphData={graphData}/>}
            </div>
          </div>
        </div>
      </div>

      {simModalOpen && <SimModal graphData={graphData} onClose={() => setSimModalOpen(false)} onPlay={playSimulation}/>}
    </>
  );
}
