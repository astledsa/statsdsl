import { readFileSync } from 'node:fs';
import { transpile, TranspileError } from './index.js';

try {
  const args = process.argv.slice(2);
  if (args.length > 1) throw new Error('Usage: node transpiler/cli.js [source-file|-]');
  const source = readFileSync(args.length === 0 || args[0] === '-' ? 0 : args[0], 'utf8');
  console.log(JSON.stringify(transpile(source), null, 2));
} catch (error) {
  const diagnostics = error instanceof TranspileError ? error.diagnostics : [{ message: error.message }];
  console.error(JSON.stringify({ diagnostics }));
  process.exitCode = 1;
}
