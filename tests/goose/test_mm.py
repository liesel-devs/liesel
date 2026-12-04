import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

import liesel.goose as gs
from liesel.goose.mm import tune_inv_mm_diag, tune_inv_mm_full


def _history() -> dict[str, jax.Array]:
    return {
        "y": 0.1 * jax.random.normal(jax.random.key(1), (500,)),
        "x": 10.0 * jax.random.normal(jax.random.key(2), (500,)),
    }


@pytest.mark.parametrize("kernel_type", [gs.HMCKernel, gs.NUTSKernel])
@pytest.mark.parametrize("mm_diag", [True, False])
def test_tuned_inv_mm_ignores_position_key_order(kernel_type, mm_diag):
    # Regression test for liesel-devs/liesel#452: blackjax flattens the position
    # with sorted keys, so the tuned matrix must not follow position_keys order.
    interface = gs.DictInterface(lambda state: 0.0)
    state = {"x": jnp.array(0.0), "y": jnp.array(0.0)}
    key = jax.random.key(0)
    epoch = gs.EpochConfig(gs.EpochType.SLOW_ADAPTATION, 500, 1, None).to_state(1, 0)

    tuned = {}
    for keys in (("x", "y"), ("y", "x")):
        kernel = kernel_type(list(keys), initial_step_size=0.1, mm_diag=mm_diag)
        kernel.set_model(interface)
        kernel_state = kernel.init_state(key, state)
        outcome = kernel.tune(key, kernel_state, state, epoch, _history())
        tuned[keys] = outcome.kernel_state.inverse_mass_matrix

    np.testing.assert_allclose(tuned["y", "x"], tuned["x", "y"])

    diag = tuned["y", "x"] if mm_diag else jnp.diag(tuned["y", "x"])
    assert diag[0] > 50.0  # x
    assert diag[1] < 0.1  # y


def test_tuners_follow_ravel_pytree_layout():
    history = {
        "b": jax.random.normal(jax.random.key(1), (2000, 2, 3)),
        "a": 10.0 * jax.random.normal(jax.random.key(2), (2000,)),
    }
    # ravel_pytree puts "a" first, then the six entries of "b"
    position = {k: v[0] for k, v in history.items()}
    assert ravel_pytree(position)[0][0] == history["a"][0]

    diag = tune_inv_mm_diag(history)
    full = tune_inv_mm_full(history)

    assert diag.shape == (7,)
    assert full.shape == (7, 7)
    np.testing.assert_allclose(diag[0], 100.0, rtol=0.1)
    np.testing.assert_allclose(diag[1:], 1.0, rtol=0.1)
    np.testing.assert_allclose(jnp.diag(full), diag, rtol=1e-5)
