"""
Hamiltonian/Hybrid Monte Carlo (HMC).
"""

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from blackjax import hmc as hmc_kernel
from blackjax.adaptation.step_size import find_reasonable_step_size
from blackjax.mcmc import hmc
from jax.flatten_util import ravel_pytree
from jax.typing import ArrayLike

from .da import (
    DualAvgState,
    da_finalize,
    da_init,
    da_step,
)
from .epoch import EpochState
from .kernel import (
    DefaultTransitionInfo,
    DefaultTuningInfo,
    ModelMixin,
    ReprMixin,
    TransitionMixin,
    TransitionOutcome,
    TuningMixin,
    TuningOutcome,
    WarmupOutcome,
)
from .mm import tune_inv_mm_diag, tune_inv_mm_full
from .pytree import register_dataclass_as_pytree
from .types import KernelTarget, KeyArray, ModelState, Position, PositionInput, Scalar


@register_dataclass_as_pytree
@dataclass
class HMCKernelState:
    """
    A dataclass for the state of a :class:`~liesel.goose.HMCKernel`, implementing the
    :class:`~liesel.goose.da.DAKernelState` protocol.
    """

    step_size: Scalar
    inverse_mass_matrix: jax.Array | np.ndarray
    da_state: DualAvgState | None = None

    def __post_init__(self):
        if self.da_state is None:
            self.da_state = DualAvgState.from_step_size(self.step_size)


@register_dataclass_as_pytree
@dataclass
class HMCTransitionInfo(DefaultTransitionInfo):
    error_code: ArrayLike
    acceptance_prob: ArrayLike
    position_moved: ArrayLike
    divergent: bool
    """
    Whether the difference in energy between the original and the new state exceeded
    the divergence threshold of 1000.
    """


def _goose_info(hmc_info: hmc.HMCInfo) -> HMCTransitionInfo:
    error_code = 1 * hmc_info.is_divergent
    acceptance_prob = hmc_info.acceptance_rate
    position_moved = hmc_info.is_accepted

    return HMCTransitionInfo(
        error_code,
        acceptance_prob,
        position_moved,
        hmc_info.is_divergent,
    )


HMCTuningInfo = DefaultTuningInfo


class HMCKernel(
    ModelMixin,
    TransitionMixin[HMCKernelState, HMCTransitionInfo],
    TuningMixin[HMCKernelState, HMCTuningInfo],
    ReprMixin,
):
    """
    A HMC kernel with dual averaging and an inverse mass matrix tuner,
    implementing the :class:`~liesel.goose.Kernel` protocol.

    Parameters
    ----------
    position_keys
        Sequence of position keys (variable names) handled by this kernel.
    initial_step_size
        Value at which to start step size tuning.
    initial_inverse_mass_matrix
        Starting value for the inverse mass matrix (the precision matrix of the
        momentum). If ``None``, an identity matrix will be used here.
        Entries follow the order of position_keys.
    num_integration_steps
        Number of integration steps used in the leapfrog algorithm. Corresponds to
        ``L`` in the Stan reference manual [#stan]_.
    da_target_accept
        Target acceptance probability for dual averaging algorithm.
    da_gamma
        The adaptation regularization scale.
    da_kappa
        The adaptation relaxation exponent.
    da_t0
        The adaptation iteration offset.
    mm_diag
        Whether to use a diagonal mass matrix for drawing the momentum vector.
        If True, the inverse mass matrix will be tuned during adaptation using
        :func:`~liesel.goose.mm.tune_inv_mm_diag`. If set to False, the mass matrix will
        be tuned
        using :func:`~liesel.goose.mm.tune_inv_mm_full` instead.
    identifier
        An string acting as a unique identifier for this kernel.
    target
        Log-probability this kernel targets instead of the model's, e.g. from
        :meth:`~liesel.model.Model.target`. Defaults to the model's log-probability.

    Notes
    -----
    For more information on step size tuning via dual averaging,
    see :func:`~liesel.goose.da.da_step` and :class:`~liesel.goose.da.DAKernelState`.

    .. [#stan] `Stan Development Team, Stan Reference Manual (2021), Chapter 15.2
       <https://mc-stan.org/docs/2_28/reference-manual/hmc-algorithm-parameters.html>`_.
    """

    error_book: ClassVar[dict[int, str]] = {0: "no errors", 1: "divergent transition"}
    """Dict of error codes and their meaning."""
    needs_history: ClassVar[bool] = True
    """Whether this kernel needs its history for tuning."""
    identifier: str = ""
    """Kernel identifier, set by :class:`~liesel.goose.EngineBuilder`"""
    position_keys: tuple[str, ...]
    """Tuple of position keys handled by this kernel."""

    if TYPE_CHECKING:
        da_gamma: float
        """The adaptation regularization scale."""
        da_kappa: float
        """The adaptation relaxation exponent."""
        da_t0: int
        """The adaptation iteration offset."""
        da_target_accept: float
        """Target acceptance probability for dual averaging algorithm."""
        initial_inverse_mass_matrix: ArrayLike | None
        """
        Starting value for the inverse mass matrix (the precision matrix of the
        momentum).
        """
        initial_step_size: float | None
        """Value at which to start step size tuning."""
        mm_diag: bool
        """Whether to use a diagonal mass matrix for drawing the momentum vector."""
        num_integration_steps: int
        """Number of integration steps used in the leapfrog algorithm."""

    def __init__(
        self,
        position_keys: Sequence[str],
        initial_step_size: float | None = None,
        initial_inverse_mass_matrix: ArrayLike | None = None,
        num_integration_steps: int = 10,
        da_target_accept: float = 0.8,
        da_gamma: float = 0.05,
        da_kappa: float = 0.75,
        da_t0: int = 10,
        mm_diag: bool = True,
        identifier: str = "",
        target: KernelTarget | None = None,
    ):
        self.position_keys = tuple(position_keys)
        self._model = None

        self.initial_step_size = initial_step_size
        self.initial_inverse_mass_matrix = initial_inverse_mass_matrix
        self.num_integration_steps = num_integration_steps

        self.da_target_accept = da_target_accept
        self.da_gamma = da_gamma
        self.da_kappa = da_kappa
        self.da_t0 = da_t0

        self.mm_diag = mm_diag
        self.identifier = identifier
        self.target = target

    def _blackjax_state(self, model_state: ModelState) -> hmc.HMCState:
        # blackjax flattens the position with ravel_pytree, which sorts the keys of a
        # plain dict. an ordered dict keeps the order of the position keys, so the flat
        # position matches the inverse mass matrix from mm.py
        position = self.position(model_state)
        position = OrderedDict((key, position[key]) for key in self.position_keys)
        return hmc.init(position, self.log_prob_fn(model_state))

    @property
    def _blackjax_kernel(self) -> Callable:
        return hmc_kernel

    def init_state(self, prng_key, model_state):
        """
        Initializes the kernel state with an identity inverse mass matrix
        and a reasonable step size (unless explicit arguments were provided
        by the user).
        """

        if self.initial_inverse_mass_matrix is None:
            flat_position, _ = ravel_pytree(self.position(model_state))

            if self.mm_diag:
                inverse_mass_matrix = jnp.ones_like(flat_position)
            else:
                inverse_mass_matrix = jnp.eye(flat_position.size)
        else:
            inverse_mass_matrix = jnp.asarray(self.initial_inverse_mass_matrix)

        if self.initial_step_size is None:
            blackjax_kernel = self._blackjax_kernel
            blackjax_state = self._blackjax_state(model_state)
            log_prob_fn = self.log_prob_fn(model_state)

            def kernel_generator(step_size: float) -> Callable:
                return blackjax_kernel(
                    logdensity_fn=log_prob_fn,
                    step_size=step_size,
                    inverse_mass_matrix=inverse_mass_matrix,
                    num_integration_steps=self.num_integration_steps,
                ).step

            step_size = find_reasonable_step_size(
                prng_key,
                kernel_generator,
                blackjax_state,
                initial_step_size=0.001,
                target_accept=self.da_target_accept,
            )
        else:
            step_size = self.initial_step_size

        return HMCKernelState(step_size, inverse_mass_matrix)

    def _standard_transition(
        self,
        prng_key: KeyArray,
        kernel_state: HMCKernelState,
        model_state: ModelState,
        epoch: EpochState,
    ) -> TransitionOutcome[HMCKernelState, HMCTransitionInfo]:
        """
        Performs an MCMC transition *without* dual averaging.
        """

        blackjax_state = self._blackjax_state(model_state)
        log_prob_fn = self.log_prob_fn(model_state)

        blackjax_kernel = self._blackjax_kernel(
            logdensity_fn=log_prob_fn,
            step_size=kernel_state.step_size,
            inverse_mass_matrix=kernel_state.inverse_mass_matrix,
            num_integration_steps=self.num_integration_steps,
        )

        blackjax_state, blackjax_info = blackjax_kernel.step(prng_key, blackjax_state)

        info = _goose_info(blackjax_info)
        model_state = self.model.update_state(blackjax_state.position, model_state)
        return TransitionOutcome(info, kernel_state, model_state)

    def _adaptive_transition(
        self,
        prng_key: KeyArray,
        kernel_state: HMCKernelState,
        model_state: ModelState,
        epoch: EpochState,
    ) -> TransitionOutcome[HMCKernelState, HMCTransitionInfo]:
        """
        Performs an MCMC transition *with* dual averaging.
        """

        outcome = self._standard_transition(prng_key, kernel_state, model_state, epoch)

        da_step(
            outcome.kernel_state,
            outcome.info.acceptance_prob,
            epoch.time_in_epoch,
            self.da_target_accept,
            self.da_gamma,
            self.da_kappa,
            self.da_t0,
        )

        return outcome

    def _tune_fast(
        self,
        prng_key: KeyArray,
        kernel_state: HMCKernelState,
        model_state: ModelState,
        epoch: EpochState,
        history: PositionInput | None = None,
    ) -> TuningOutcome[HMCKernelState, HMCTuningInfo]:
        """
        Currently does nothing.
        """

        info = HMCTuningInfo(error_code=0, time=epoch.time)
        return TuningOutcome(info, kernel_state)

    def _tune_slow(
        self,
        prng_key: KeyArray,
        kernel_state: HMCKernelState,
        model_state: ModelState,
        epoch: EpochState,
        history: PositionInput | None = None,
    ) -> TuningOutcome[HMCKernelState, HMCTuningInfo]:
        """
        Tunes the inverse mass vector or matrix using the samples from the last epoch.
        """

        if history is not None:
            history = Position({k: history[k] for k in self.position_keys})
            old_inv_mm = kernel_state.inverse_mass_matrix

            if self.mm_diag:
                new_inv_mm = tune_inv_mm_diag(history)
                old_trace = jnp.sum(old_inv_mm)
                new_trace = jnp.sum(new_inv_mm)
            else:
                new_inv_mm = tune_inv_mm_full(history)
                old_trace = jnp.trace(old_inv_mm)
                new_trace = jnp.trace(new_inv_mm)

            adjustment = jnp.sqrt(old_trace / new_trace)
            kernel_state.step_size = adjustment * kernel_state.step_size

            kernel_state.inverse_mass_matrix = new_inv_mm

        return self._tune_fast(prng_key, kernel_state, model_state, epoch, history)

    def start_epoch(
        self,
        prng_key: KeyArray,
        kernel_state: HMCKernelState,
        model_state: ModelState,
        epoch: EpochState,
    ) -> HMCKernelState:
        """
        Resets the state of the dual averaging algorithm.
        """

        da_init(kernel_state)
        return kernel_state

    def end_epoch(
        self,
        prng_key: KeyArray,
        kernel_state: HMCKernelState,
        model_state: ModelState,
        epoch: EpochState,
    ) -> HMCKernelState:
        """
        Sets the step size as found by the dual averaging algorithm.
        """

        da_finalize(kernel_state)
        return kernel_state

    def end_warmup(
        self,
        prng_key: KeyArray,
        kernel_state: HMCKernelState,
        model_state: ModelState,
        tuning_history: HMCTuningInfo | None,
    ) -> WarmupOutcome[HMCKernelState]:
        """
        Currently does nothing.
        """

        return WarmupOutcome(error_code=0, kernel_state=kernel_state)
