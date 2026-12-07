import { readFileSync } from 'node:fs';
import { emitJax } from './jax.js';

try {
  const [file, ...rest] = process.argv.slice(2);
  if (rest.length) throw new Error('Usage: node target/cli.js [certified.json|-]');
  const ir = JSON.parse(readFileSync(!file || file === '-' ? 0 : file, 'utf8'));
  process.stdout.write(emitJax(ir));
} catch (error) {
  console.error(JSON.stringify({ diagnostics: error.diagnostics ?? error.issues ?? [{ message: error.message }] }));
  process.exitCode = 1;
}
