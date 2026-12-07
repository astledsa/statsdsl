import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { lag, readTarget, viewDigest } from './airlock.js';
import { Certificate, CertifiedQuery, RawQuery } from './schema.js';

const verifier = fileURLToPath(new URL('../lean/.lake/build/bin/discovery', import.meta.url));
const kernel = fileURLToPath(new URL('./kernel.py', import.meta.url));

function invoke(command, args, data) {
  const result = spawnSync(command, args, { input: JSON.stringify(data), encoding: 'utf8', timeout: 60_000 });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(result.stderr.trim() || `${command} failed`);
  return JSON.parse(result.stdout);
}

function reserve(ledger, claim) {
  mkdirSync(ledger, { recursive: true });
  for (let trial = 1; ; trial++) {
    const path = join(ledger, `${trial}.json`);
    try {
      writeFileSync(path, JSON.stringify(claim), { flag: 'wx' });
      return trial;
    } catch (error) {
      if (error.code !== 'EEXIST') throw error;
    }
  }
}

function freeze(value) {
  if (value !== null && typeof value === 'object') {
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  return value;
}

/** Host entry point. Registry, cutoff, approved assumption, and ledger are not agent inputs. */
export function discover(raw, { registry, cutoff, ledger, approvedAssumption,
  entity = 'default', python = process.env.PYTHON || 'python3' }) {
  const query = RawQuery.parse(raw);
  if (query.assumption !== approvedAssumption) throw new Error('Calibration assumption requires host approval');
  if (!Number.isSafeInteger(cutoff)) throw new TypeError('Expected an integer publication cutoff');
  const claim = CertifiedQuery.parse(invoke(verifier, [], query));
  const source = registry.get(query.source.view);
  const joinSpec = query.source.asof_join;
  const anchor = joinSpec && registry.get(joinSpec.anchor);
  const target = query.target && registry.get(query.target.view);
  const inputs = {
    source: viewDigest(source),
    ...(joinSpec && { anchor: viewDigest(anchor) }),
    ...(query.target && { target: viewDigest(target) }),
  };
  const views = createHash('sha256').update(JSON.stringify({ inputs, cutoff, entity })).digest('hex');
  const { start, step, count } = query.grid;
  const x = [], y = [];
  for (let i = 0; i < count; i++) {
    const elapsed = i * step;
    const tau = start + elapsed;
    if (!Number.isSafeInteger(elapsed) || !Number.isSafeInteger(tau) || tau > cutoff) {
      throw new Error('Grid exceeds publication cutoff or timestamp range');
    }
    const { offset, buffer } = query.source;
    const row = lag(source, tau, offset, { entity, buffer });
    if (joinSpec && lag(anchor, tau, offset, { entity })?.event_time !== tau - offset) {
      throw new Error(`Missing causal join anchor at ${tau}`);
    }
    if (!row || (!joinSpec && row.event_time !== tau - offset)) throw new Error(`Missing causal source at ${tau}`);
    if (i % query.blockSize === 0) { x.push([]); y.push([]); }
    x.at(-1).push(row.value);
    if (query.target) {
      const label = readTarget(target, tau + query.target.offset, cutoff - query.target.buffer, entity);
      if (!label) throw new Error(`Missing matured target at ${tau}`);
      y.at(-1).push(label.value);
    }
  }
  const provenance = { views, inputs, entity, publicationCutoff: cutoff, partition: 'DISCOVERY' };
  const trial = reserve(ledger, { claim, provenance });
  const { diagnostics, ...evidence } = invoke(python, [kernel], { statistic: query.statistic, x, y });
  // Spend alpha_N = 0.05 / (N(N+1)); the union bound needs each trial's e-value
  // to be valid conditionally on the search history, not just marginally.
  const logThreshold = Math.max(Math.log(query.threshold), Math.log(20) + Math.log(trial) + Math.log(trial + 1));
  const certificate = Certificate.parse({ claim, provenance: { ...provenance, trial },
    evidence: { ...evidence, logThreshold }, diagnostics,
    status: evidence.logE >= logThreshold && evidence.consistency >= query.minConsistency ? 'VERIFIED' : 'REJECTED',
  });
  writeFileSync(join(ledger, `${trial}.certificate.json`), JSON.stringify(certificate), { flag: 'wx' });
  return freeze(certificate);
}
