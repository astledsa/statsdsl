"""Deterministic block e-values. The host enforces the query/ledger boundary."""
import json
import math
import sys
from collections.abc import Callable
from typing import Literal, NotRequired, ParamSpec, TypedDict, TypeVar, cast

import jax
import jax.numpy as jnp

# JAX leaves the config arguments and parts of its transform signatures untyped.
jax.config.update('jax_enable_x64', True)  # pyright: ignore[reportUnknownMemberType]


Statistic = Literal['ScaleLR', 'GaussianSplitLR', 'Pearson', 'HSIC']
P = ParamSpec('P')
R = TypeVar('R')


class KernelInput(TypedDict):
    statistic: Statistic
    x: list[list[float]]
    y: list[list[float]]


class ShapeDiagnostics(TypedDict):
    skewness: float | None
    excessKurtosis: float | None


class Diagnostics(TypedDict):
    source: ShapeDiagnostics
    target: NotRequired[ShapeDiagnostics]
    pearson: NotRequired[float]


class BlockEvidence(TypedDict):
    logE: float
    orbitRank: NotRequired[int]


class KernelResult(TypedDict):
    logE: float
    consistency: float
    diagnostics: Diagnostics
    blocks: list[BlockEvidence]


def _jit(fn: Callable[P, R]) -> Callable[P, R]:
    return cast(Callable[P, R], jax.jit(fn))  # pyright: ignore[reportUnknownMemberType]


def _float_array(values: list[list[float]]) -> jax.Array:
    return jnp.asarray(values, dtype=jnp.float64)  # pyright: ignore[reportUnknownMemberType]


def pearson(x: jax.Array, y: jax.Array) -> jax.Array:
    x, y = x - x.mean(), y - y.mean()
    norm = jnp.linalg.vector_norm(x) * jnp.linalg.vector_norm(y)
    return jnp.where(norm > 0, jnp.dot(x, y) / norm, 0.0)


def gram(x: jax.Array) -> jax.Array:
    # Bandwidth depends only on the marginal and is invariant to cyclic shifts.
    d2 = (x[:, None] - x[None, :]) ** 2
    bandwidth = d2.mean()
    k = jnp.exp(-d2 / jnp.where(bandwidth > 0, bandwidth, 1.0))
    return k - k.mean(0) - k.mean(1)[:, None] + k.mean()


def gaussian_split(block: jax.Array) -> jax.Array:
    train, holdout = jnp.split(block, [block.size // 2])
    # This change of units depends only on training data. Its Jacobian
    # cancels between the predictive and maximized null likelihoods.
    units = jnp.max(jnp.abs(train))
    units = jnp.where(units > 0, units, 1.0)
    train, holdout = train / units, holdout / units
    location = jnp.median(train)
    scale = jnp.maximum(jnp.mean(jnp.abs(train - location)), 1e-6)
    log_alternative = -holdout.size * math.log(2) - holdout.size * jnp.log(scale)
    log_alternative -= jnp.sum(jnp.abs(holdout - location) / scale)
    variance = jnp.var(holdout)
    log_null = -0.5 * holdout.size * (math.log(2 * math.pi) + jnp.log(variance) + 1)
    # An exactly constant holdout has unbounded Gaussian likelihood.
    log_ratio = jnp.where(jnp.all(holdout == holdout[0]), -jnp.inf, log_alternative - log_null)
    return jnp.logaddexp(0.0, log_ratio) - math.log(2)


def shape(x: jax.Array) -> ShapeDiagnostics:
    scale = jnp.max(jnp.abs(x))
    x = x / jnp.where(scale > 0, scale, 1.0)
    x = x - x.mean()
    spread = jnp.max(jnp.abs(x))
    if float(spread) == 0.0:
        return {'skewness': None, 'excessKurtosis': None}
    x = x / spread
    z = x / jnp.sqrt(jnp.mean(x**2))
    return {'skewness': float(jnp.mean(z**3)), 'excessKurtosis': float(jnp.mean(z**4)) - 3}


def result(
    logs: jax.Array, consistency: jax.Array, diagnostics: Diagnostics,
    ranks: jax.Array | None = None,
) -> KernelResult:
    blocks: list[BlockEvidence] = [{'logE': float(log_e)} for log_e in logs]
    if ranks is not None:
        for block, rank in zip(blocks, ranks, strict=True):
            block['orbitRank'] = int(rank)
    return {'logE': float(logs.sum()), 'consistency': float(consistency),
            'diagnostics': diagnostics, 'blocks': blocks}


def execute(data: KernelInput) -> KernelResult:
    x = _float_array(data['x'])
    diagnostics: Diagnostics = {'source': shape(x)}
    if data['statistic'] == 'ScaleLR':
        # N(0,4) versus the simple N(0,1) null; product across blocks.
        logs = jnp.sum(0.375 * x**2 - math.log(2), axis=1)
        return result(logs, jnp.mean(logs > 0), diagnostics)
    if data['statistic'] == 'GaussianSplitLR':
        logs = _jit(jax.vmap(gaussian_split))(x)
        return result(logs, jnp.mean(logs > 0), diagnostics)
    y = _float_array(data['y'])
    diagnostics['target'] = shape(y)
    n = x.shape[1]
    indices = jnp.arange(n)  # pyright: ignore[reportUnknownMemberType]
    shifts = (indices[:, None] + indices) % n

    def block(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        # Normalize before computing scores to avoid overflow on large finite inputs.
        a = a / jnp.maximum(1.0, jnp.max(jnp.abs(a)))
        b = b / jnp.maximum(1.0, jnp.max(jnp.abs(b)))
        if data['statistic'] == 'HSIC':
            ka, kb = gram(a), gram(b)

            def score_hsic(idx: jax.Array) -> jax.Array:
                return jnp.mean(ka * kb[idx[:, None], idx])

            scores = jax.vmap(score_hsic)(shifts)
        else:
            def score_pearson(idx: jax.Array) -> jax.Array:
                return jnp.abs(pearson(a, b[idx]))

            scores = jax.vmap(score_pearson)(shifts)
        # Mixture of cash and a bet on being the unique orbit maximum. Ties
        # lose the bet. The tolerance conservatively treats near ties as ties.
        rank = 1 + jnp.sum(scores[1:] + 1e-12 >= scores[0])
        return jnp.log(0.5 + 0.5 * n * (rank == 1)), pearson(a, b), rank

    logs, signs, ranks = _jit(jax.vmap(block))(x, y)
    consistency = jnp.maximum(jnp.mean(signs > 0), jnp.mean(signs < 0))
    diagnostics['pearson'] = float(jnp.clip(jnp.mean(signs), -1.0, 1.0))
    return result(logs, consistency, diagnostics, ranks)


if __name__ == '__main__':
    # The JS host materializes these arrays from the certified query.
    print(json.dumps(execute(cast(KernelInput, json.load(sys.stdin))), allow_nan=False))
