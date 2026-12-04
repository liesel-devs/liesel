"""
Inverse mass matrix tuner.

This module uses the error codes 70-79.
"""

from collections.abc import Mapping

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jax.typing import ArrayLike


def _history_to_matrix(history: Mapping[str, ArrayLike]) -> jax.Array:
    # Flatten each draw the way the HMC and NUTS kernels flatten the position,
    # so that the columns are in the same (sorted-key) order.
    return jax.vmap(lambda draw: ravel_pytree(draw)[0])(dict(history))


def tune_inv_mm_diag(history: Mapping[str, ArrayLike]) -> jax.Array:
    """
    Tunes an inverse mass vector with the sample variances of the history.

    The entries follow the flattened position, with the keys in sorted order, as
    in :func:`jax.flatten_util.ravel_pytree`.

    Parameters
    ----------
    history
            Holds the history of the position. It is to be understood as in
            :meth:`~liesel.goose.Kernel.tune`. Each value must be an array
            with a leading sample axis, rather than a nested pytree.
    """

    matrix = _history_to_matrix(history)
    var = jnp.var(matrix, axis=0, ddof=1)
    var = jnp.atleast_1d(var)
    var = var + 0.001

    return var


def tune_inv_mm_full(history: Mapping[str, ArrayLike]) -> jax.Array:
    """
    Tunes an inverse mass matrix with the sample variance-covariance matrix of
    the history.

    The rows and columns follow the flattened position, with the keys in sorted
    order, as in :func:`jax.flatten_util.ravel_pytree`.

    Parameters
    ----------
    history
            Holds the history of the position. It is to be understood as in
            :meth:`~liesel.goose.Kernel.tune`. Each value must be an array
            with a leading sample axis, rather than a nested pytree.

    """

    matrix = _history_to_matrix(history)
    cov = jnp.cov(matrix, rowvar=False)
    cov = jnp.atleast_2d(cov)

    # stan regularization, see:
    # https://github.com/stan-dev/stan/blob/v2.28.2/src/stan/mcmc/covar_adaptation.hpp#L27-L29

    # n = matrix.shape[0]
    # cov = (n / (n + 5.0)) * cov
    # cov = cov.at[jnp.diag_indices_from(cov)].add(0.001 * (5.0 / (n + 5.0)))
    cov = cov.at[jnp.diag_indices_from(cov)].add(0.001)

    return cov
