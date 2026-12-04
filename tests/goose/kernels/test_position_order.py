"""
Regression tests for liesel-devs/liesel#452.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

import liesel.goose as gs

SD = {"a": jnp.array([10.0, 5.0]), "b": jnp.array(0.1)}
VAR = {"a": [100.0, 25.0], "b": [0.01]}
STATE = {"a": jnp.zeros(2), "b": jnp.array(0.0)}
ORDERS = [("a", "b"), ("b", "a")]
KERNELS = [gs.HMCKernel, gs.NUTSKernel]


def log_prob(state):
    return sum(-0.5 * jnp.sum((state[k] / SD[k]) ** 2) for k in SD)


@pytest.mark.parametrize("keys", ORDERS)
@pytest.mark.parametrize("kernel_cls", KERNELS)
def test_blackjax_position_follows_position_keys(kernel_cls, keys):
    state = {"a": jnp.array([1.0, 2.0]), "b": jnp.array(3.0)}
    kernel = kernel_cls(keys)
    kernel.set_model(gs.DictInterface(log_prob))

    flat, _ = ravel_pytree(kernel._blackjax_state(state).position)
    expected = jnp.concatenate([jnp.atleast_1d(state[k]) for k in keys])
    np.testing.assert_array_equal(flat, expected)


@pytest.mark.parametrize("keys", ORDERS)
@pytest.mark.parametrize("mm_diag", [True, False])
@pytest.mark.parametrize("kernel_cls", KERNELS)
def test_tuned_inverse_mass_matrix(kernel_cls, mm_diag, keys):
    builder = gs.EngineBuilder(seed=0, num_chains=2)
    builder.set_model(gs.DictInterface(log_prob))
    builder.set_initial_values(STATE)
    kwargs = {}
    if kernel_cls is gs.HMCKernel:
        # with the default of 10 steps, the fixed trajectory length can be
        # near-periodic on a Gaussian target, which biases the posterior sd
        kwargs["num_integration_steps"] = 3
    builder.add_kernel(kernel_cls(keys, mm_diag=mm_diag, **kwargs))
    builder.set_duration(warmup_duration=1000, posterior_duration=1000)
    builder.show_progress = False
    engine = builder.build()
    engine.sample_all_epochs()

    expected = np.concatenate([VAR[k] for k in keys]) + 0.001
    inv_mm = np.asarray(engine._kernel_states[0].inverse_mass_matrix)
    for chain in inv_mm:
        diag = chain if mm_diag else np.diag(chain)
        np.testing.assert_allclose(diag, expected, rtol=0.6)

    samples = engine.get_results().get_posterior_samples()
    np.testing.assert_allclose(np.std(samples["a"], axis=(0, 1)), SD["a"], rtol=0.25)
    np.testing.assert_allclose(np.std(samples["b"]), SD["b"], rtol=0.25)
