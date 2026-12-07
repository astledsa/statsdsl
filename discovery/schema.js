import { z } from 'zod';

const name = z.string().regex(/^[A-Za-z][A-Za-z0-9_-]*$/);
const nat = z.int().nonnegative();
const positive = z.int().positive();
const reference = z.strictObject({ view: name, offset: nat, buffer: nat });
const source = reference.extend({ asof_join: z.strictObject({ anchor: name }).optional() });
const ratio = z.number().min(0).max(1);
const digest = z.string().regex(/^[a-f0-9]{64}$/);
const common = {
  node_id: name,
  grid: z.strictObject({ start: z.int(), step: positive, count: positive.max(4096) }),
  source,
  blockSize: positive.min(4).max(256),
  minConsistency: z.number().min(0).max(1),
  account: z.literal('global_ledger'),
  threshold: z.number().min(1),
};
export const RawQuery = z.union([
  z.strictObject({ ...common, null: z.literal('Independent'), target: reference,
    statistic: z.enum(['Pearson', 'HSIC']), calibration: z.literal('CircularShift'),
    assumption: z.literal('ConditionalCyclicInvariance') }),
  z.strictObject({ ...common, null: z.literal('Gaussian'),
    statistic: z.literal('ScaleLR'), calibration: z.literal('Analytic'),
    assumption: z.literal('ConditionalStandardNormal') }),
  z.strictObject({ ...common, null: z.literal('Gaussian'),
    statistic: z.literal('GaussianSplitLR'), calibration: z.literal('Analytic'),
    assumption: z.literal('ConditionalIIDGaussian') }),
]);
export const CertifiedQuery = z.strictObject({ query: RawQuery, tier: z.union([z.literal(1), z.literal(2)]) })
  .refine(({ query, tier }) => tier === (query.null === 'Independent' ? 2 : 1), 'Tier does not match the query');
const shape = z.strictObject({ skewness: z.number().nullable(), excessKurtosis: z.number().nullable() });
export const Certificate = z.strictObject({
  claim: CertifiedQuery,
  provenance: z.strictObject({ views: digest,
    inputs: z.strictObject({ source: digest, anchor: digest.optional(), target: digest.optional() }),
    entity: z.string().min(1), publicationCutoff: z.int(),
    partition: z.literal('DISCOVERY'), trial: positive }),
  evidence: z.strictObject({ logE: z.number(), consistency: ratio, logThreshold: z.number(),
    blocks: z.array(z.strictObject({ logE: z.number(), orbitRank: positive.optional() })).nonempty() }),
  diagnostics: z.strictObject({ source: shape, target: shape.optional(), pearson: z.number().min(-1).max(1).optional() }),
  status: z.enum(['VERIFIED', 'REJECTED']),
});
