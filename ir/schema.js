import { z } from 'zod';

const obj = z.strictObject;
const name = z.string().regex(/^[A-Za-z_][A-Za-z_0-9]*$/);
const nodeId = z.string().min(1);
// Half-open UTF-16 offsets into the original source.
export const Span = obj({ start: z.int().nonnegative(), end: z.int().positive() })
  .refine(({ start, end }) => end > start, { message: 'Expected a nonempty source span' });
const node = { node_id: nodeId, span: Span };
const tag = (kind, fields = {}) => obj({ ...node, kind: z.literal(kind), ...fields });
const variants = (...schemas) => z.discriminatedUnion('kind', schemas);
const ref = (kind) => tag(kind, { name });
export const BeliefId = ref('BeliefId');
const KernelId = ref('KernelId');
const ObservationId = ref('ObservationId');

const dimension = z.union([z.int().positive(), name]);
export const Space = variants(tag('Real'), tag('PosReal'),
  tag('Vector', { dimension }), tag('PSDMatrix', { dimension }));

// Phase 1 expressions are only literals and symbol references, not tensor computations.
const numericLiteral = z.union([z.number(), z.array(z.number()).nonempty(),
  z.array(z.array(z.number()).nonempty()).nonempty()]);
export const Expr = variants(tag('Literal', { value: numericLiteral }), ref('ValueId'));
const scalar = (predicate, message) => Expr.refine(
  (expr) => expr.kind !== 'Literal' || (typeof expr.value === 'number' && predicate(expr.value)),
  { message });

export const Map = variants(tag('Linear', { weights: Expr }), tag('RandomWalk'));
export const Kernel = z.lazy(() => variants(
  tag('Lift', { map: Map }),
  tag('Gaussian', { loc: scalar(() => true, 'Expected a scalar location'),
    scale: scalar((value) => value > 0, 'Expected a positive scalar scale') }),
  tag('MVNormal', { loc: Expr, covariance: Expr }),
  tag('seq', { left: Kernel, right: Kernel }),
  tag('scan', { step: Kernel }),
  KernelId,
));
export const Inference = tag('filter', { model: Kernel,
  observation: tag('observe', { stream: ObservationId }) });
export const Decision = tag('decide', { belief: BeliefId, action: Space, utility: ref('UtilityId') });

const declaration = (value) => obj({ ...node, name, value });
const symbol = obj({ ...node, name, role: z.enum(['param', 'obs', 'latent']), space: Space });

export const Program = obj({ ...node, kind: z.literal('Program'),
  symbols: z.array(symbol), forward: z.array(declaration(Kernel)),
  inference: z.array(declaration(Inference)), decision: z.array(declaration(Decision)),
}).superRefine((program, ctx) => {
  const names = new globalThis.Map();
  const ids = new Set();
  const issue = (path, message) => ctx.addIssue({ code: 'custom', path, message });
  for (const group of ['symbols', 'forward', 'inference', 'decision']) {
    program[group].forEach((decl, index) => {
      const path = [group, index, 'name'];
      if (names.has(decl.name)) issue(path, `Duplicate declaration '${decl.name}'`);
      else names.set(decl.name, group === 'symbols' ? decl.role : group);
    });
  }
  const references = { KernelId: ['forward'], BeliefId: ['inference'],
    ObservationId: ['obs'], ValueId: ['param', 'obs', 'latent'] };
  function walk(value, path) {
    if (!value || typeof value !== 'object') return;
    if (Array.isArray(value)) {
      value.forEach((item, index) => walk(item, [...path, index]));
      return;
    }
    if (value.node_id !== undefined) {
      if (ids.has(value.node_id)) issue([...path, 'node_id'], `Duplicate node_id '${value.node_id}'`);
      ids.add(value.node_id);
    }
    if (Object.hasOwn(references, value.kind) && !references[value.kind].includes(names.get(value.name))) {
      issue([...path, 'name'], `'${value.name}' is not a valid ${value.kind} reference`);
    }
    for (const [key, child] of Object.entries(value)) walk(child, [...path, key]);
  }
  // C-IR annotations point back to raw nodes; they are not additional AST nodes.
  const { node_id, span, kind, symbols, forward, inference, decision } = program;
  walk({ node_id, span, kind, symbols, forward, inference, decision }, []);
});

const resolvedSpace = variants(tag('Real'), tag('PosReal'),
  tag('Vector', { dimension: z.int().positive() }), tag('PSDMatrix', { dimension: z.int().positive() }));

// Stage 2 produces this envelope; parsing it does not certify a model.
export const CertifiedProgram = Program.safeExtend({
  resolvedSpaces: z.record(nodeId, resolvedSpace),
  bijectors: z.record(nodeId, z.enum(['identity', 'positive', 'psd'])),
  rung: z.literal(1),
  target: z.enum(['RxInfer.jl', 'JAX/Dynamax']),
  topoOrder: z.array(nodeId),
  warnings: z.array(obj({ node_id: nodeId, message: z.string().min(1) })),
});
