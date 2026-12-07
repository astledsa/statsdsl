// Timestamps and durations are integer milliseconds. Input provenance (including
// true publication timestamps and partition labels) is the ingestion host's responsibility.
import { createHash } from 'node:crypto';

const views = new WeakMap();

function timestamp(value, name) {
  if (!Number.isSafeInteger(value)) throw new TypeError(`${name} must be a safe integer in milliseconds`);
  return value;
}

function duration(value, name) {
  if (timestamp(value, name) < 0) throw new RangeError(`${name} must be nonnegative`);
  return value;
}

function entityKey(entity) {
  if (typeof entity !== 'string' || !entity.length) throw new TypeError('Expected a nonempty entity key');
  return entity;
}

/** Ingest a scalar series or panel. Revisions share event_time but have distinct knowledge_time. */
export function ingest(rows, { partition } = {}) {
  if (partition !== 'DISCOVERY' && partition !== 'LOCKBOX') throw new TypeError('Expected DISCOVERY or LOCKBOX partition');
  const index = new Map();
  const keys = new Set();
  for (const { entity = 'default', event_time, knowledge_time, value } of rows) {
    entityKey(entity);
    timestamp(event_time, 'event_time');
    timestamp(knowledge_time, 'knowledge_time');
    if (knowledge_time < event_time) throw new RangeError('knowledge_time cannot precede event_time');
    if (!Number.isFinite(value)) throw new TypeError('Expected a finite numeric value');
    const key = JSON.stringify([entity, event_time, knowledge_time]);
    if (keys.has(key)) throw new Error('Duplicate entity/event_time/knowledge_time');
    keys.add(key);
    if (!index.has(entity)) index.set(entity, []);
    index.get(entity).push(Object.freeze({ entity, event_time, knowledge_time, value }));
  }
  for (const series of index.values()) {
    series.sort((a, b) => b.event_time - a.event_time || b.knowledge_time - a.knowledge_time);
  }
  const view = Object.freeze({ partition });
  views.set(view, index);
  return view;
}

function discovery(view) {
  const index = views.get(view);
  if (!index) throw new TypeError('Expected an ingested view');
  if (view.partition !== 'DISCOVERY') throw new Error('LOCKBOX views cannot be queried');
  return index;
}

function lookup(index, entity, tau, readyBy) {
  return index.get(entity)?.find((row) => row.event_time <= tau && row.knowledge_time <= readyBy) ?? null;
}

/** Latest eligible record at tau, breaking event-time ties by latest known revision. */
export function asof(view, tau, { entity = 'default', buffer = 0 } = {}) {
  const index = discovery(view);
  timestamp(tau, 'tau');
  duration(buffer, 'buffer');
  return lookup(index, entityKey(entity), tau, timestamp(tau - buffer, 'buffered cutoff'));
}

export function viewDigest(view) {
  const index = discovery(view);
  const rows = [...index.keys()].sort().flatMap((entity) => index.get(entity));
  return createHash('sha256').update(JSON.stringify(rows)).digest('hex');
}

/** Read an exact event with a separate publication cutoff, for target materialization only. */
export function readTarget(view, event, cutoff, entity = 'default') {
  const index = discovery(view);
  timestamp(event, 'target event');
  timestamp(cutoff, 'target cutoff');
  const row = lookup(index, entityKey(entity), event, cutoff);
  return row?.event_time === event ? row : null;
}

/** Look up a historical snapshot, excluding revisions unavailable at the lagged time. */
export function lag(view, tau, offset, options) {
  timestamp(tau, 'tau');
  duration(offset, 'lag');
  return asof(view, tau - offset, options);
}

/** Left join at explicit decision timestamps, within each entity; never forward-fill from the future. */
export function asofJoin(left, right, anchors, { buffer = 0 } = {}) {
  const leftIndex = discovery(left);
  const rightIndex = discovery(right);
  duration(buffer, 'buffer');
  const result = [];
  for (const { tau, entity = 'default' } of anchors) {
    timestamp(tau, 'tau');
    entityKey(entity);
    const cutoff = timestamp(tau - buffer, 'buffered cutoff');
    const a = lookup(leftIndex, entity, tau, tau);
    if (a) result.push(Object.freeze({ tau, entity, left: a, right: lookup(rightIndex, entity, tau, cutoff) }));
  }
  return Object.freeze(result);
}
