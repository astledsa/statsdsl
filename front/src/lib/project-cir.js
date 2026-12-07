import { CertifiedProgram } from '../../../ir/schema.js';

const WIDTH = 160;

const ROW = 64;
const LANE = 660;
const bands = [
  ['forward', '01', 'Forward model', 'Generative graph'],
  ['inference', '02', 'Inference boundary', 'Condition on observations'],
  ['decision', '03', 'Decision layer', 'Deterministic actions'],
];

const spaceLabel = (space) => space.dimension === undefined ? space.kind : `${space.kind}(${space.dimension})`;
const exprLabel = (expr) => expr.kind === 'ValueId' ? expr.name : JSON.stringify(expr.value);
const text = (expr) => {
  const label = exprLabel(expr);
  return label.length <= 24 ? label : `${label.slice(0, 21)}…`;
};

/** Project one certified program into a read-only, stratified model graph. */
export function projectCir(input) {
  const ir = CertifiedProgram.parse(input);
  const symbols = new Map(ir.symbols.map((symbol) => [symbol.name, symbol]));
  const declarations = new Map(ir.forward.map(({ name, value }) => [name, value]));
  const decisionsByBelief = new Map();
  for (const decision of ir.decision) {
    const name = decision.value.belief.name;
    const group = decisionsByBelief.get(name) ?? [];
    group.push(decision);
    decisionsByBelief.set(name, group);
  }
  const frames = [];
  const nodes = [];
  const edges = [];
  const groups = [];
  const lanes = [];
  let cursor = 0;

  function resolved(space) {
    const concrete = Object.hasOwn(ir.resolvedSpaces, space.node_id) && ir.resolvedSpaces[space.node_id];
    if (!concrete || concrete.kind !== space.kind) throw new Error(`Missing certified space: ${space.node_id}`);
    return concrete;
  }
  function follow(term, ancestors) {
    const visited = new Set(ancestors);
    while (term.kind === 'KernelId') {
      const next = declarations.get(term.name);
      if (!next || visited.has(term.name)) throw new Error(`Invalid kernel reference: ${term.name}`);
      visited.add(term.name);
      term = next;
    }
    return [term, visited];
  }
  function atoms(term, ancestors) {
    const [node, visited] = follow(term, ancestors);
    if (node.kind === 'seq') return [...atoms(node.left, visited), ...atoms(node.right, visited)];
    if (node.kind === 'scan') throw new Error('Unexpected scan inside a Phase 1 kernel');
    return [node];
  }
  function add(id, x, y, kind, label, detail, band, source = null) {

    const node = {
      id, type: 'model', position: { x: x - WIDTH / 2, y }, zIndex: 3,
      draggable: false, connectable: false, selectable: false,
      data: { kind, label, detail, band, node_id: source?.node_id ?? null },
    };
    nodes.push(node);
    return node;
  }
  function frame(id, type, x, y, width, height, data) {
    frames.push({ id, type, position: { x, y }, style: { width, height },
      zIndex: type === 'band' ? 0 : 1, draggable: false, selectable: false, focusable: false, data });
  }
  function connect(source, target, sourceHandle = 'out', targetHandle = 'in') {
    const kind = source.data.kind === 'kernel' ? 'stochastic'
      : target.data.kind === 'inference' || source.data.kind === 'inference' ? 'conditioning' : 'deterministic';
    const color = kind === 'stochastic' ? '#8257c8' : kind === 'conditioning' ? '#167a78' : '#526981';
    edges.push({ id: `${source.id}:${target.id}:${sourceHandle}`, source: source.id, target: target.id,
      sourceHandle, targetHandle, type: 'smoothstep', zIndex: 2, selectable: false, focusable: false,
      markerEnd: { type: 'arrowclosed', width: 14, height: 14, color },
      style: { stroke: color, strokeWidth: 1.45, strokeDasharray: kind === 'stochastic' ? '5 4' : undefined },
      data: { kind }, ariaLabel: `${source.data.label} to ${target.data.label} (${kind})`,
    });
  }

  const latent = ir.symbols.find(({ role }) => role === 'latent');
  if (!latent || !ir.inference.length) throw new Error('Expected a certified Phase 1 filter');
  const state = resolved(latent.space);
  let maxRows = 0;
  let maxActions = 0;
  for (const decl of ir.inference) {
    const inference = decl.value;
    const [scan, scanPath] = follow(inference.model, []);
    if (scan.kind !== 'scan') throw new Error('Expected scan at the inference boundary');
    const [step, stepPath] = follow(scan.step, scanPath);
    if (step.kind !== 'seq') throw new Error('Expected a transition and emission in scan');
    const transition = atoms(step.left, stepPath);
    const emission = atoms(step.right, stepPath);
    const observed = symbols.get(inference.observation.stream.name);
    const decisions = decisionsByBelief.get(decl.name) ?? [];
    const scanName = scan.step.kind === 'KernelId' ? scan.step.name : null;
    const intermediate = emission.length > 1 && emission.at(-1).kind === 'Gaussian';
    maxRows = Math.max(maxRows, transition.length + emission.length + 3 + Number(intermediate));
    maxActions = Math.max(maxActions, decisions.length);
    const width = Math.max(LANE, decisions.length * 182 + 32);
    lanes.push({ x: cursor + width / 2, decl, inference, scan, scanName, observed, transition, emission, intermediate, decisions });
    cursor += width;
  }


  const left = 0;
  const width = cursor;
  const forwardY = 0;
  const forwardHeight = 78 + maxRows * ROW;
  const inferenceY = forwardHeight + 18;
  const inferenceHeight = 154;
  const decisionY = inferenceY + inferenceHeight + 18;
  const decisionHeight = maxActions ? 154 : 68;
  for (const [index, [id, number, label, subtitle]] of bands.entries()) {
    frame(`band:${id}`, 'band', left, [forwardY, inferenceY, decisionY][index], width,
      [forwardHeight, inferenceHeight, decisionHeight][index], { id, number, label, subtitle });
  }

  for (const lane of lanes) {
    const { x, decl, inference, scan, scanName, observed, transition, emission, intermediate, decisions } = lane;
    const prefix = decl.node_id;
    const scanTop = 44;
    const scanWidth = 226;
    const children = [];
    frame(`scan:${prefix}`, 'scan', x - scanWidth / 2, scanTop, scanWidth, forwardHeight - scanTop - 13,
      { label: scanName ? `scan · ${scanName}` : 'scan' });
    const node = (key, x, y, kind, label, detail, band, source) =>
      add(`${prefix}:${key}`, x, y, kind, label, detail, band, source);
    let y = 66;
    let occurrence = 0;
    function inScan(key, kind, label, detail, source) {
      const result = node(key, x, y, kind, label, detail, 'forward', source);
      children.push(result.id);
      y += ROW;
      return result;
    }
    let upstream = inScan('prior', 'latent', `${latent.name}ₜ₋₁`, spaceLabel(state), latent);

    function wire(term) {
      const id = `op:${occurrence++}`;
      const slots = [];
      let label;
      let detail;
      if (term.kind === 'Lift') {
        label = term.map.kind;
        detail = term.map.kind === 'Linear' ? `weights = ${text(term.map.weights)}` : 'Identity transition';
        if (term.map.kind === 'Linear') slots.push(term.map.weights);
      } else {
        label = term.kind;
        const noise = term.kind === 'Gaussian' ? term.scale : term.covariance;
        detail = `loc=${text(term.loc)} · ${term.kind === 'Gaussian' ? 'scale' : 'cov'}=${text(noise)}`;
        slots.push(term.loc, noise);
      }
      const op = inScan(id, term.kind === 'Lift' ? 'map' : 'kernel', label, detail, term.kind === 'Lift' ? term.map : term);
      connect(upstream, op);
      const args = [...new Set(slots.filter((slot) => slot.kind === 'ValueId').map(({ name }) => name))];
      args.forEach((name, i) => {
        const symbol = symbols.get(name);
        const isLeft = args.length === 2 ? i === 0 : symbol.role === 'obs';
        const bind = node(`${id}:slot:${i}`, x + (isLeft ? -195 : 195), op.position.y,
          symbol.role, symbol.name, spaceLabel(resolved(symbol.space)), 'forward', symbol);
        connect(bind, op, isLeft ? 'east' : 'west', isLeft ? 'left' : 'right');
      });
      upstream = op;
    }

    transition.forEach(wire);
    const current = inScan('state', 'latent', `${latent.name}ₜ`, spaceLabel(state), latent);
    connect(upstream, current);
    upstream = current;
    emission.forEach((term, i) => {
      if (intermediate && i === emission.length - 1) {
        const predictor = inScan('predictor', 'value', 'Location input', 'Real · before noise');
        connect(upstream, predictor);
        upstream = predictor;
      }
      wire(term);
    });
    // Align the port that crosses the inference boundary for models with different depths.
    y = forwardHeight - 65;
    const prediction = inScan('predicted', 'value', `Predicted ${observed.name}ₜ`, spaceLabel(resolved(observed.space)));
    connect(upstream, prediction);
    groups.push({ id: `scan:${prefix}`, kind: 'scan', node_id: scan.node_id, children });

    const filter = node('filter', x, inferenceY + 36, 'inference', 'filter', `Rung ${ir.rung} · Bayes update`, 'inference', inference);
    const observation = node('obs', x - 195, inferenceY + 36, 'obs', `Observed ${observed.name}ₜ`,
      spaceLabel(resolved(observed.space)), 'inference', observed);
    connect(prediction, filter);
    connect(observation, filter, 'east', 'left');
    const belief = node('belief', x, inferenceY + 98, 'belief', `Belief · ${decl.name}`,
      `P(${latent.name}ₜ | ${observed.name}₁:ₜ)`, 'inference', decl);
    connect(filter, belief);

    decisions.forEach((decl, index) => {
      const dx = x + (index - (decisions.length - 1) / 2) * 182;
      const op = node(`decide:${decl.node_id}`, dx, decisionY + 36, 'decision', 'decide', decl.value.utility.name, 'decision', decl.value);
      const action = node(`action:${decl.node_id}`, dx, decisionY + 98, 'action', decl.name,
        spaceLabel(resolved(decl.value.action)), 'decision', decl);
      connect(belief, op);
      connect(op, action);
    });
  }
  return { nodes: [...frames, ...nodes], edges, groups };
}
