import { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Background, Handle, Position, ReactFlow } from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { Badge } from '@/components/ui/badge';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { formatDsl } from '@/lib/format-dsl';
import { projectCir } from '@/lib/project-cir';
import demo from '../demo.cir.json';
import demoSource from '../demo.statdsl?raw';
import './styles.css';

const shapes = {
  obs: 'Observation', param: 'Parameter', latent: 'Latent state', map: 'Structural map',
  kernel: 'Noise kernel', value: 'Forward value', inference: 'Inference', belief: 'Posterior belief',
  decision: 'Decision', action: 'Action',
};

function ModelNode({ data }) {
  const description = `${shapes[data.kind]}: ${data.label}. ${data.detail}`;
  return (
    <div className={`model-node kind-${data.kind}`} aria-label={description} title={description}>
      <Handle type="target" position={Position.Top} id="in" />
      <Handle type="target" position={Position.Left} id="left" />
      <Handle type="target" position={Position.Right} id="right" />
      <span className="node-glyph" aria-hidden="true" />
      <span className="node-content">
        <strong>{data.label}</strong>
        <span className="node-detail">{data.detail}</span>
      </span>
      <Handle type="source" position={Position.Bottom} id="out" />
      <Handle type="source" position={Position.Left} id="west" />
      <Handle type="source" position={Position.Right} id="east" />
    </div>
  );
}

function Band({ data }) {
  return (
    <div className={`band band-${data.id}`}>
      <div className="band-heading">
        <span className="band-number">{data.number}</span>
        <h2>{data.label}</h2>
      </div>
      <span className="band-subtitle">{data.subtitle}</span>
    </div>
  );
}

function Scan({ data }) {
  return <div className="scan-frame"><Badge className="scan-label">{data.label}</Badge></div>;
}

const nodeTypes = { model: ModelNode, band: Band, scan: Scan };
const fitOptions = { padding: 0.045, minZoom: 0.2, maxZoom: 1.25 };
const modelUrl = import.meta.env.VITE_CIR_URL;

function App() {
  const [state, setState] = useState(() => modelUrl ? {} : { graph: projectCir(demo), source: demoSource });
  useEffect(() => {
    if (!modelUrl) return;
    const controller = new AbortController();
    fetch(modelUrl, { signal: controller.signal }).then((response) => {
      if (!response.ok) throw new Error(`Could not load the model (${response.status}).`);
      return response.json();
    }).then((ir) => {
      const graph = projectCir(ir);
      setState({ graph, source: formatDsl(ir), reconstructed: true });
    }).catch((error) => {
      if (!controller.signal.aborted) setState({ error: error.message });
    });
    return () => controller.abort();
  }, []);

  return (
    <main className="model-screen" aria-label="Certified statistical model">
      {state.error ? <p className="model-status" role="alert">{state.error}</p> : state.graph ? (
        <Tabs defaultValue="graph" className="model-tabs">
          <div className="model-tab-bar">
            <TabsList aria-label="Model views">
              <TabsTrigger value="dsl">DSL</TabsTrigger>
              <TabsTrigger value="graph">Model graph</TabsTrigger>
            </TabsList>
          </div>
          <TabsContent value="dsl" className="model-panel dsl-panel">
            <div className="dsl-document">
              {state.reconstructed && <p className="dsl-caption">Reconstructed from Certified IR</p>}
              <pre aria-label="DSL source"><code>{state.source}</code></pre>
            </div>
          </TabsContent>
          <TabsContent value="graph" className="model-panel">
            <ReactFlow
              nodes={state.graph.nodes}
              edges={state.graph.edges}
              nodeTypes={nodeTypes}
              fitView
              fitViewOptions={fitOptions}
              minZoom={0.15}
              maxZoom={2.5}
              nodesDraggable={false}
              nodesConnectable={false}
              elementsSelectable={false}
              zoomOnDoubleClick={false}
              proOptions={{ hideAttribution: true }}
              aria-label="Statistical model graph"
            >
              <Background gap={20} size={1} color="#c6d1df" />
            </ReactFlow>
          </TabsContent>
        </Tabs>
      ) : <p className="model-status" role="status">Loading model…</p>}
    </main>
  );
}

createRoot(document.getElementById('root')).render(<App />);
