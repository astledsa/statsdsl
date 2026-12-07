import { Program } from '../ir/schema.js';

export class TranspileError extends SyntaxError {
  constructor(diagnostics) {
    super(diagnostics.map(({ message, span }) => `${message} (offset ${span.start})`).join('\n'));
    this.name = 'TranspileError';
    this.diagnostics = diagnostics;
  }
}

const identifier = /^[A-Za-z_][A-Za-z_0-9]*$/;
const roles = new Set(['param', 'obs', 'latent']);

export function transpile(source) {
  const pattern = /(?:\s+|#[^\r\n]*|\/\/[^\r\n]*)|([A-Za-z_][A-Za-z_0-9]*|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|>>>|[=(),:;\[\]])/y;
  let offset = 0;
  let previousEnd = 0;
  let serial = 0;
  const fail = (message, span = token.span) => { throw new TranspileError([{ message, span }]); };
  function lex() {
    while (offset < source.length) {
      pattern.lastIndex = offset;
      const start = offset;
      const match = pattern.exec(source);
      if (!match) fail(`Unexpected character ${JSON.stringify(source[start])}`, { start, end: start + 1 });
      offset = pattern.lastIndex;
      if (match[1]) return { text: match[1], span: { start, end: offset } };
    }
    return { text: null, span: { start: offset, end: offset } };
  }
  let token = lex();
  const take = () => {
    const result = token;
    previousEnd = result.span.end;
    token = lex();
    return result;
  };
  const at = (text) => token.text === text;
  const accept = (text) => at(text) && take();
  const expect = (text) => accept(text) || fail(`Expected '${text}'`);
  const readName = () => identifier.test(token.text ?? '') ? take() : fail('Expected an identifier');
  const metadata = (start, end = previousEnd) => ({ node_id: `n${++serial}`, span: { start, end } });
  const node = (kind, start, fields = {}) => ({ ...metadata(start), kind, ...fields });
  const reference = (kind, id = readName()) => node(kind, id.span.start, { name: id.text });

  function number() {
    const value = token.text === null ? NaN : Number(token.text);
    if (!Number.isFinite(value)) fail('Expected a finite numeric literal');
    take();
    return value;
  }
  function array(item) {
    expect('[');
    const values = [item()];
    while (accept(',')) values.push(item());
    expect(']');
    return values;
  }
  function expr() {
    const start = token.span.start;
    if (identifier.test(token.text ?? '')) return reference('ValueId');
    if (at('[')) {
      const value = array(() => at('[') ? array(number) : number());
      return node('Literal', start, { value });
    }
    return node('Literal', start, { value: number() });
  }
  function space() {
    const { text: kind, span } = readName();
    if (kind === 'Real' || kind === 'PosReal') return node(kind, span.start);
    if (kind !== 'Vector' && kind !== 'PSDMatrix') fail(`Unsupported Phase 1 space '${kind}'`, span);
    expect('(');
    const dimension = identifier.test(token.text ?? '') ? readName().text : number();
    expect(')');
    return node(kind, span.start, { dimension });
  }
  // Named slots may be reordered; positional calls follow the README example.
  function distribution(kind, start) {
    const slots = kind === 'Gaussian' ? ['loc', 'scale'] : ['loc', 'covariance'];
    const readSlot = (slot) => { expect(slot); expect('='); return expr(); };
    let first;
    if (slots.includes(token.text)) {
      const id = readName();
      if (accept('=')) {
        const other = slots.find((slot) => slot !== id.text);
        const value = expr();
        expect(',');
        const rest = readSlot(other);
        expect(')');
        return node(kind, start, { [id.text]: value, [other]: rest });
      }
      first = reference('ValueId', id);
    } else {
      first = expr();
    }
    expect(',');
    const second = expr();
    expect(')');
    return node(kind, start, { [slots[0]]: first, [slots[1]]: second });
  }
  function kernelAtom() {
    if (accept('(')) {
      const result = kernel();
      expect(')');
      return result;
    }
    const id = readName();
    const { text: kind, span: { start } } = id;
    if (!accept('(')) return reference('KernelId', id);
    switch (kind) {
      case 'Linear': {
        const weights = expr();
        expect(')');
        return node('Lift', start, { map: node(kind, start, { weights }) });
      }
      case 'RandomWalk':
        expect(')');
        return node('Lift', start, { map: node(kind, start) });
      case 'Gaussian':
      case 'MVNormal':
        return distribution(kind, start);
      case 'seq': {
        const left = kernel();
        expect(',');
        const right = kernel();
        expect(')');
        return node(kind, start, { left, right });
      }
      case 'scan': {
        const step = kernel();
        expect(')');
        return node(kind, start, { step });
      }
      default:
        return fail(`Unsupported Phase 1 kernel '${kind}'`, id.span);
    }
  }
  function kernel() {
    const start = token.span.start;
    let left = kernelAtom();
    while (accept('>>>')) left = node('seq', start, { left, right: kernelAtom() });
    return left;
  }
  function inference() {
    const { span: { start } } = expect('filter');
    expect('(');
    const model = kernel();
    expect(',');
    const observed = expect('observe');
    expect('(');
    const stream = reference('ObservationId');
    expect(')');
    const observation = node('observe', observed.span.start, { stream });
    expect(')');
    return node('filter', start, { model, observation });
  }
  function decision() {
    const { span: { start } } = expect('decide');
    expect('(');
    const belief = reference('BeliefId');
    expect(',');
    expect('action');
    expect('=');
    const action = space();
    expect(',');
    expect('utility');
    expect('=');
    const utility = reference('UtilityId');
    expect(')');
    return node('decide', start, { belief, action, utility });
  }

  const blocks = { symbols: [], forward: [], inference: [], decision: [] };
  while (token.text !== null) {
    const start = token.span.start;
    if (roles.has(token.text)) {
      const role = take().text;
      const name = readName().text;
      expect(':');
      const domain = space();
      blocks.symbols.push({ ...metadata(start), name, role, space: domain });
    } else {
      const name = readName().text;
      expect('=');
      const [group, parse] = at('filter') ? ['inference', inference]
        : at('decide') ? ['decision', decision] : ['forward', kernel];
      const value = parse();
      blocks[group].push({ ...metadata(start), name, value });
    }
    accept(';');
  }
  if (serial === 0) fail('Expected a declaration');
  const raw = node('Program', 0, blocks);
  raw.span.end = source.length;
  const result = Program.safeParse(raw);
  if (result.success) return result.data;
  throw new TranspileError(result.error.issues.map(({ path, message }) => {
    let value = raw;
    let owner = raw;
    for (const part of path) {
      value = value?.[part];
      if (value?.node_id) owner = value;
    }
    return { message, path, node_id: owner.node_id, span: owner.span };
  }));
}
