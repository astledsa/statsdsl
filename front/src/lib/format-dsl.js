const formatSpace = ({ kind, dimension }) => dimension === undefined ? kind : `${kind}(${dimension})`;
const expr = (node) => node.kind === 'ValueId' ? node.name : JSON.stringify(node.value);

function kernel(node) {
  switch (node.kind) {
    case 'KernelId': return node.name;
    case 'Lift': return node.map.kind === 'RandomWalk' ? 'RandomWalk()' : `Linear(${expr(node.map.weights)})`;
    case 'seq': return `(${kernel(node.left)} >>> ${kernel(node.right)})`;
    case 'scan': return `scan(${kernel(node.step)})`;
    case 'Gaussian': return `Gaussian(loc=${expr(node.loc)}, scale=${expr(node.scale)})`;
    case 'MVNormal': return `MVNormal(loc=${expr(node.loc)}, covariance=${expr(node.covariance)})`;
    default: throw new Error(`Unsupported DSL kernel '${node.kind}'`);
  }
}

/** Reconstruct equivalent Phase 1 source when the original text is unavailable. */
export function formatDsl(program) {
  return [
    program.symbols.map(({ role, name, space }) => `${role} ${name} : ${formatSpace(space)}`),
    program.forward.map(({ name, value }) => `${name} = ${kernel(value)}`),
    program.inference.map(({ name, value }) => `${name} = filter(${kernel(value.model)}, observe(${value.observation.stream.name}))`),
    program.decision.map(({ name, value }) => `${name} = decide(${value.belief.name}, action=${formatSpace(value.action)}, utility=${value.utility.name})`),
  ].filter((block) => block.length).map((block) => block.join('\n')).join('\n\n') + '\n';
}
