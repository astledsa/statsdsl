import { readFileSync } from 'node:fs';
import { CertifiedProgram } from '../ir/schema.js';

const runtime = readFileSync(new URL('./runtime.py', import.meta.url), 'utf8');
const str = JSON.stringify;
const tuple = (sizes) => sizes.length ? `(${sizes.join(', ')},)` : '()';
const scalar = { kind: 'Real', n: 1 };
const vector = (n) => ({ kind: 'Vector', n });
const same = (a, b) => a.kind === b.kind && a.n === b.n;

export class LoweringError extends Error {
  constructor(node, message) {
    super(message);
    this.diagnostics = [{ message, node_id: node.node_id, span: node.span }];
  }
}
const fail = (node, message) => { throw new LoweringError(node, message); };

/** Lower Lean's Phase 1 C-IR to the source of a standalone JAX Python module. */
export function emitJax(input) {
  const ir = CertifiedProgram.parse(input);
  if (ir.target !== 'JAX/Dynamax') fail(ir, `Cannot lower target '${ir.target}' to JAX`);
  const symbols = new Map(ir.symbols.map((s) => [s.name, s]));
  const forward = new Map(ir.forward.map((d) => [d.name, d.value]));
  const emitted = [runtime.trimEnd()];
  const models = [];
  const decisions = [];
  const beliefs = new Map();

  function resolved(raw) {
    const space = Object.hasOwn(ir.resolvedSpaces, raw.node_id) && ir.resolvedSpaces[raw.node_id];
    if (!space || space.kind !== raw.kind || space.node_id !== raw.node_id ||
        (typeof raw.dimension === 'number' && raw.dimension !== space.dimension)) {
      fail(raw, 'Missing or inconsistent certified space');
    }
    return space;
  }
  function port(raw) {
    const s = resolved(raw);
    if (s.kind === 'Real') return scalar;
    if (s.kind === 'Vector') return vector(s.dimension);
    return fail(raw, `Unsupported Kalman port ${s.kind}`);
  }
  function follow(node, stack) {
    let term = node;
    const seen = new Set(stack);
    while (term.kind === 'KernelId') {
      const name = term.name;
      if (seen.has(name) || !forward.has(name)) fail(term, `Invalid kernel reference '${name}'`);
      seen.add(name);
      term = forward.get(name);
    }
    return [term, seen];
  }

  function model(decl, index, state) {
    const f = decl.value;
    const stream = f.observation.stream;
    const obs = symbols.get(stream.name);
    if (obs?.role !== 'obs') fail(stream, 'Unknown observation stream');
    const output = port(obs.space);
    const inputs = new Set();
    const [scan, visited] = follow(f.model, []);
    if (scan.kind !== 'scan') fail(scan, 'Expected scan at the filter boundary');
    const [body, seen] = follow(scan.step, visited);
    if (body.kind !== 'seq') fail(body, 'Expected seq(transition, emission) in scan');

    function value(expr) {
      if (expr.kind === 'Literal') {
        const v = expr.value;
        const shape = typeof v === 'number' ? [] : Array.isArray(v[0]) ? [v.length, v[0].length] : [v.length];
        return { shape, source: `_array(${str(v)}, ${tuple(shape)}, dtype)` };
      }
      const s = symbols.get(expr.name);
      if (!s || s.role === 'latent') fail(expr, 'Kernel slots can only read parameters and exogenous streams');
      const space = resolved(s.space);
      const shape = space.kind === 'Vector' ? [space.dimension]
        : space.kind === 'PSDMatrix' ? [space.dimension, space.dimension] : [];
      let binding = 'params';
      if (s.role === 'obs') {
        if (expr.name === stream.name) fail(expr, 'A filter cannot use its current observation as a kernel parameter');
        inputs.add(expr.name);
        binding = 'inputs';
      }
      return { shape, source: `_array(${binding}[${str(expr.name)}], ${tuple(shape)}, dtype)` };
    }

    const zeros = (...sizes) => `jnp.zeros(${tuple(sizes)}, dtype=dtype)`;
    const identity = (n) => `identity_matrix(${n}, dtype)`;
    function kernel(node, inputPort, stack) {
      const [k, active] = follow(node, stack);
      const { n, kind } = inputPort;
      const triple = (out, a, b, q) => ({ out, code: `(${a}, ${b}, ${q})` });
      switch (k.kind) {
        case 'seq': {
          const a = kernel(k.left, inputPort, active);
          const b = kernel(k.right, a.out, active);
          return { out: b.out, code: `compose_affine(${a.code}, ${b.code})` };
        }
        case 'Lift': {
          if (k.map.kind === 'RandomWalk') return triple(inputPort, identity(n), zeros(n), zeros(n, n));
          const { shape, source } = value(k.map.weights);
          let out;
          if ((kind === 'Real' && shape.length === 0) || (kind === 'Vector' && shape.length === 1 && shape[0] === n)) {
            out = scalar;
          } else if (kind === 'Vector' && shape.length === 2 && shape[1] === n) {
            out = vector(shape[0]);
          } else fail(k.map, 'Linear weights do not match input shape');
          return triple(out, `${source}.reshape(${out.n}, ${n})`, zeros(out.n), zeros(out.n, out.n));
        }
        case 'Gaussian': {
          if (kind !== 'Real') fail(k, 'Gaussian requires a Real input');
          const loc = value(k.loc);
          const scale = value(k.scale);
          if (loc.shape.length || scale.shape.length) fail(k, 'Gaussian slots must be scalar');
          return triple(inputPort, identity(1), `${loc.source}.reshape(1)`, `${scale.source}.reshape(1, 1) ** 2`);
        }
        case 'MVNormal': {
          if (kind !== 'Vector') fail(k, 'MVNormal requires a Vector input');
          const zero = k.loc.kind === 'Literal' && k.loc.value === 0;
          const loc = value(k.loc);
          const cov = value(k.covariance);
          if (!zero && (loc.shape.length !== 1 || loc.shape[0] !== n)) fail(k.loc, 'Invalid MVNormal location shape');
          if (cov.shape.length !== 2 || cov.shape[0] !== n || cov.shape[1] !== n) fail(k.covariance, 'Invalid MVNormal covariance shape');
          return triple(inputPort, identity(n), zero ? zeros(n) : loc.source, cov.source);
        }
        default: return fail(k, 'Nested scan cannot be lowered as an affine kernel');
      }
    }

    const transition = kernel(body.left, state, seen);
    const emission = kernel(body.right, state, seen);
    if (!same(transition.out, state)) fail(body.left, 'Transition must preserve the state shape');
    if (!same(emission.out, output)) fail(body.right, 'Emission must match the observation shape');
    const prefix = `_model_${index}`;
    for (const [name, plan] of [['transition', transition], ['emission', emission]]) {
      emitted.push(`def ${prefix}_${name}(params, inputs, dtype):\n    return ${plan.code}`);
    }
    models.push(`    ${str(decl.name)}: {'state_dim': ${state.n}, 'observation': ${str(stream.name)}, ` +
      `'observation_shape': ${tuple(output.kind === 'Real' ? [] : [output.n])}, 'inputs': ${str([...inputs])}, ` +
      `'transition': ${prefix}_transition, 'emission': ${prefix}_emission},`);
  }

  const states = ir.symbols.filter((s) => s.role === 'latent');
  if (states.length !== 1 || !ir.inference.length) fail(ir, 'Expected one latent state and at least one filter');
  const state = port(states[0].space);
  for (const [index, decl] of ir.inference.entries()) {
    model(decl, index, state);
    beliefs.set(decl.name, state);
  }
  for (const { name, value: decision } of ir.decision) {
    if (decision.utility.name !== 'quadratic') fail(decision.utility, 'JAX supports only the quadratic utility in Phase 1');
    const action = port(decision.action);
    const belief = beliefs.get(decision.belief.name);
    if (!belief || !same(action, belief)) fail(decision.action, 'Quadratic action space must match the belief state space');
    decisions.push(`    ${str(name)}: (${str(decision.belief.name)}, ${tuple(action.kind === 'Real' ? [] : [action.n])}),`);
  }
  emitted.push(['MODELS.update({', ...models, '})'].join('\n'), ['DECISIONS.update({', ...decisions, '})'].join('\n'));
  return `${emitted.join('\n\n\n')}\n`;
}
