"""Generated Phase 1 StatDSL backend. Requires JAX."""

from collections.abc import Callable, Mapping
from typing import TypedDict

import jax
import jax.numpy as jnp
from numpy import dtype, generic


Values = Mapping[str, object]
DType = dtype[generic]
Posterior = tuple[jax.Array, jax.Array]
Affine = tuple[jax.Array, jax.Array, jax.Array]
Kernel = Callable[[Values, Values, DType], Affine]


class ModelSpec(TypedDict):
    state_dim: int
    observation: str
    observation_shape: tuple[int, ...]
    inputs: list[str]
    transition: Kernel
    emission: Kernel


# Populated by the generated module after its model functions are defined.
MODELS: dict[str, ModelSpec] = {}
DECISIONS: dict[str, tuple[str, tuple[int, ...]]] = {}


# JAX's device annotations are partially unknown; these helpers expose only the array API we use.
def _as_array(value: object, dtype: DType | None = None) -> jax.Array:
    return jnp.asarray(value, dtype=dtype)  # pyright: ignore[reportUnknownMemberType]


def identity_matrix(size: int, dtype: DType) -> jax.Array:
    return jnp.eye(size, dtype=dtype)  # pyright: ignore[reportUnknownMemberType]


def _array(value: object, shape: tuple[int, ...], dtype: DType) -> jax.Array:
    result = _as_array(value, dtype)
    if result.shape != shape:
        raise ValueError(f"Expected shape {shape}, got {result.shape}")
    return result


def compose_affine(first: Affine, second: Affine) -> Affine:
    """Compose two (matrix, offset, covariance) triples in graph order."""
    a, b, q = first
    c, d, r = second
    return c @ a, c @ b + d, c @ q @ c.T + r


def _prior(spec: ModelSpec, prior: tuple[object, object]) -> Posterior:
    mean, covariance = prior
    dtype = jnp.result_type(_as_array(mean), _as_array(covariance), jnp.float32)
    n = spec['state_dim']
    return _array(mean, (n,), dtype), _array(covariance, (n, n), dtype)


def _update(
    spec: ModelSpec, prior: Posterior, params: Values, inputs: Values, observation: object,
) -> Posterior:
    mean, covariance = prior
    dtype = mean.dtype
    f, b, q = spec['transition'](params, inputs, dtype)
    h, d, r = spec['emission'](params, inputs, dtype)
    observation = _array(observation, spec['observation_shape'], dtype).reshape(-1)
    predicted = f @ mean + b
    p = f @ covariance @ f.T + q
    pht = p @ h.T
    innovation_cov = h @ pht + r
    # The pseudoinverse also supports consistent observations of degenerate PSD models.
    gain = pht @ jnp.linalg.pinv(innovation_cov, hermitian=True)
    posterior = predicted + gain @ (observation - h @ predicted - d)
    residual = identity_matrix(mean.size, dtype) - gain @ h
    updated_cov = residual @ p @ residual.T + gain @ r @ gain.T
    return posterior, (updated_cov + updated_cov.T) / 2


def step(
    model: str, prior: tuple[object, object], params: Values, inputs: Values, observation: object,
) -> Posterior:
    """Advance one observation; return (posterior mean, posterior covariance)."""
    spec = MODELS[model]
    return _update(spec, _prior(spec, prior), params, inputs, observation)


def run(
    model: str, prior: tuple[object, object], params: Values, streams: Values,
) -> tuple[Posterior, Posterior]:
    """Return (final posterior, (stacked means, stacked covariances))."""
    spec = MODELS[model]
    observation = spec['observation']
    names = spec['inputs']
    ys = _as_array(streams[observation])
    if ys.ndim == 0 or ys.shape[1:] != spec['observation_shape']:
        raise ValueError(f"Invalid observation stream shape for {observation!r}: {ys.shape}")
    xs = {name: _as_array(streams[name]) for name in names}
    for name, values in xs.items():
        if values.ndim == 0 or values.shape[0] != ys.shape[0]:
            raise ValueError(f"Stream {name!r} must have {ys.shape[0]} observations")

    def body(carry: Posterior, tick: tuple[jax.Array, dict[str, jax.Array]]) -> tuple[Posterior, Posterior]:
        y, inputs = tick
        posterior = _update(spec, carry, params, inputs, y)
        return posterior, posterior

    return jax.lax.scan(body, _prior(spec, prior), (ys, xs))


def decide(name: str, beliefs: Mapping[str, Posterior]) -> jax.Array:
    """Minimize posterior expected squared error in the declared action space."""
    belief, shape = DECISIONS[name]
    mean, _ = beliefs[belief]
    return jnp.reshape(mean, shape)
