"""Optimizer wrappers used by :class:`~liesel.optim.OptimEngine`.

The classes in this module adapt Optax gradient transformations to the
position-dictionary workflow used by the experimental optimizer engine. Each
optimizer owns a subset of parameter keys and updates only that subset during an
engine step.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any, Protocol, cast

import jax
import jax.numpy as jnp
import optax

from .loss import Loss, _all_finite, _check_evaluation
from .types import Position

if TYPE_CHECKING:
    from .state import OptimCarry


class OptimizerLike(Protocol):
    """Structural interface consumed by :class:`~liesel.optim.OptimEngine`."""

    @property
    def position_keys(self) -> Sequence[str]:
        """Names of the parameter entries owned by this optimizer."""
        ...

    @property
    def identifier(self) -> str:
        """Identifier used to store this optimizer's state."""
        ...

    @identifier.setter
    def identifier(self, value: str) -> None: ...

    @property
    def activate_after_epochs(self) -> int:
        """Number of completed epochs before this optimizer becomes active."""
        ...

    def position(self, position: Position) -> Position:
        """Extract the entries owned by this optimizer."""
        ...

    def not_position(self, position: Position) -> Position:
        """Extract the entries not owned by this optimizer."""
        ...

    def init(self, position: Position) -> Any:
        """Initialize optimizer state from a full position."""
        ...

    def step(
        self, position: Position, loss: Loss, carry: OptimCarry
    ) -> tuple[OptimCarry, jax.Array]:
        """Run one optimizer step and return its pre-update scalar loss.

        The scalar and gradient use the same mini-batch, supplied parameter
        position, PRNG key, and stochastic objective draw.
        """
        ...


@dataclass
class Optimizer[T: optax.GradientTransformation = optax.GradientTransformation]:
    """
    Wraps an Optax gradient transformation for selected position entries.

    :class:`~liesel.optim.Optimizer` is the default adapter used by
    :class:`~liesel.optim.OptimEngine`. It extracts
    the entries named in :attr:`~liesel.optim.Optimizer.position_keys`, differentiates
    the configured loss
    with respect to only those entries, applies an Optax update, and merges the
    updated subset back into the full engine position.

    Parameters
    ----------
    position_keys
        Names of the parameter entries owned by this optimizer.
    optimizer
        Optax gradient transformation, for example ``optax.adam(...)`` or
        ``optax.sgd(...)``.
    identifier
        Optional identifier used to store this optimizer's state in
        ``OptimCarry``. Missing identifiers are filled by
        :class:`~liesel.optim.OptimEngine`.
    activate_after_epochs
        Number of completed epochs required before this optimizer participates in
        batch updates. ``0`` activates it from the first epoch.

    Notes
    -----
    Multiple optimizers can be used in the same engine, but their
    :attr:`~liesel.optim.Optimizer.position_keys` and identifiers must be disjoint after
    automatic naming.
    ``position_keys`` are normalized to a tuple during initialization.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import optax
    >>> from liesel.optim import Optimizer
    >>> from liesel.optim.types import Position
    >>> optimizer = Optimizer(["x"], optax.sgd(0.1), identifier="x_opt")
    >>> position = Position({"x": jnp.array(1.0), "y": jnp.array(2.0)})
    >>> optimizer.position(position)["x"].tolist()
    1.0
    >>> sorted(optimizer.not_position(position))
    ['y']
    >>> repr(optimizer)
    "Optimizer(('x',), identifier=x_opt)"
    """

    position_keys: Sequence[str]
    """Names of the parameter entries owned by this optimizer."""
    optimizer: T
    """
    Optax gradient transformation, for example ``optax.adam(...)`` or
    ``optax.sgd(...)``.
    """
    identifier: str = ""
    """
    Optional identifier used to store this optimizer's state in ``OptimCarry``.
    """
    activate_after_epochs: int = 0
    """
    Number of completed epochs required before this optimizer participates in batch
    updates. ``0`` activates it from the first epoch.
    """

    def __post_init__(self) -> None:
        """
        Validates and normalizes :attr:`~liesel.optim.Optimizer.position_keys`.

        Raises
        ------
        ValueError
            If no position keys are supplied or if any key is duplicated.
        """
        self.position_keys = tuple(self.position_keys)

        if (
            not isinstance(self.activate_after_epochs, Integral)
            or isinstance(self.activate_after_epochs, bool)
            or self.activate_after_epochs < 0
        ):
            raise ValueError("activate_after_epochs must be a non-negative integer.")
        self.activate_after_epochs = int(self.activate_after_epochs)

        if len(self.position_keys) == 0:
            raise ValueError("position_keys must not be empty.")

        duplicates = sorted(
            {key for key in self.position_keys if self.position_keys.count(key) > 1}
        )
        if duplicates:
            raise ValueError(f"Duplicate position_keys are not allowed: {duplicates}.")

    def position(self, position: Position) -> Position:
        """
        Extracts the subset of ``position`` owned by this optimizer.

        Parameters
        ----------
        position
            Full optimizer position.

        Returns
        -------
        Position
            Mapping containing only keys listed in
            :attr:`~liesel.optim.Optimizer.position_keys`. Values are
            converted with :func:`jax.numpy.asarray`.

        Raises
        ------
        KeyError
            If any key listed in :attr:`~liesel.optim.Optimizer.position_keys` is
            missing from ``position``.
        """
        missing = [key for key in self.position_keys if key not in position]
        if missing:
            raise KeyError(f"Position is missing keys claimed by optimizer: {missing}.")

        pos = Position({k: jnp.asarray(position[k]) for k in self.position_keys})

        return pos

    def not_position(self, position: Position) -> Position:
        """
        Extracts the subset of ``position`` not owned by this optimizer.

        Parameters
        ----------
        position
            Full optimizer position.

        Returns
        -------
        Position
            Mapping containing entries whose keys are not in
            :attr:`~liesel.optim.Optimizer.position_keys`.
            During engine updates, this subset is exposed as
            ``carry.fixed_position`` so losses can still evaluate the full position.
        """
        pos = Position(
            {k: v for k, v in position.items() if k not in self.position_keys}
        )
        return pos

    def init(self, position: Position) -> Any:
        """
        Initializes the wrapped Optax transformation.

        Parameters
        ----------
        position
            Full optimizer position. Only :attr:`~liesel.optim.Optimizer.position_keys`
            are passed to the
            Optax transformation.

        Returns
        -------
        optax.OptState
            Initial optimizer state.
        """
        pos = self.position(position)
        return self.optimizer.init(pos)

    def step(
        self, position: Position, loss: Loss, carry: OptimCarry
    ) -> tuple[OptimCarry, jax.Array]:
        """
        Runs one optimizer step on ``position``.

        :meth:`Loss.value_and_grad <liesel.optim.Loss.value_and_grad>` computes the
        returned loss and gradient
        together, using the same mini-batch, parameter position, PRNG key, and
        stochastic objective draw.

        Parameters
        ----------
        position
            Parameter subset owned by this optimizer.
        loss
            Loss object providing :meth:`~liesel.optim.Loss.value_and_grad`.
        carry
            Current optimizer carry. The optimizer state for this object is read from
            and written to ``carry.optimizer_states[self.identifier]``.

        Returns
        -------
        tuple[OptimCarry, jax.Array]
            Updated carry and the scalar loss evaluated at the supplied position
            before the update.
        """
        pos = position

        opt_state = carry.optimizer_states[self.identifier]
        (value, proposal), grad = loss.value_and_grad(pos, carry)
        carry = _check_evaluation(loss, carry, value, proposal, grad)
        try:
            updates, opt_state = self.optimizer.update(grad, opt_state, params=pos)
        except TypeError as error:
            raise TypeError(
                "Optax update failed with gradients, state and parameters only. "
                "If the transformation requires objective evaluations, use "
                "optimizers='lbfgs' or a custom OptimizerLike. "
                f"Original error: {error}"
            ) from error
        updated_position = cast(Position, optax.apply_updates(pos, updates))

        if carry.loss_state is not None:
            carry = carry._record_failure(
                jnp.where(_all_finite(updated_position), 0, -4), proposal
            )

        carry.position = Position(carry.position | updated_position)
        carry.optimizer_states[self.identifier] = opt_state
        return carry, value

    def _tree_flatten(self):
        """Flattens the optimizer as a JAX pytree node with static metadata."""
        children = ()
        aux_data = {
            "position_keys": self.position_keys,
            "identifier": self.identifier,
            "optimizer": self.optimizer,
            "activate_after_epochs": self.activate_after_epochs,
        }
        return (children, aux_data)

    @classmethod
    def _tree_unflatten(cls, aux_data, children):
        """Reconstructs the optimizer from JAX pytree metadata."""
        bi = cls(*children, **aux_data)
        return bi

    def __repr__(self) -> str:
        """Returns a compact representation with position keys and identifier."""
        name = type(self).__name__
        delay = (
            f", activate_after_epochs={self.activate_after_epochs}"
            if self.activate_after_epochs
            else ""
        )
        return f"{name}({self.position_keys}, identifier={self.identifier}{delay})"


jax.tree_util.register_pytree_node(
    Optimizer, Optimizer._tree_flatten, Optimizer._tree_unflatten
)


@dataclass(repr=False)
class LBFGS(Optimizer[optax.GradientTransformationExtraArgs]):
    """
    Optimizer wrapper using Optax L-BFGS.

    :class:`~liesel.optim.LBFGS` behaves like :class:`~liesel.optim.Optimizer` but uses
    :func:`optax.value_and_grad_from_state` inside :meth:`~liesel.optim.LBFGS.step`,
    which lets Optax
    reuse value/gradient information stored by the L-BFGS transformation.
    Stateful losses recompute value and gradient with the current committed seed.
    Stateful losses stop with ``status="numerical_failure"`` on non-finite
    evaluations or a line search that finds no finite trial. Safe finite fallback
    steps remain valid when the search budget is exhausted.

    L-BFGS requires full-data batches, a deterministic objective, and must be the
    sole optimizer. Other parameter updates would invalidate its cached objective
    and curvature history. Use one joint L-BFGS for all selected parameters;
    unselected parameters stay fixed. The engine rejects mini-batches and mixed
    optimizer configurations, but cannot detect stochastic objective evaluations.
    For a deterministic objective, the returned scalar is the value used for the
    update at the supplied pre-update position.

    Parameters
    ----------
    position_keys
        Names of the parameter entries owned by this optimizer.
    optimizer
        Optax L-BFGS transformation. Defaults to ``optax.lbfgs()``.
    identifier
        Optional optimizer-state identifier filled by :class:`~liesel.optim.OptimEngine`
        when
        omitted.
    activate_after_epochs
        Number of completed epochs required before this optimizer participates in
        batch updates. ``0`` activates it from the first epoch.

    Examples
    --------
    >>> from liesel.optim import LBFGS
    >>> lbfgs = LBFGS(["loc"], identifier="loc_lbfgs")
    >>> lbfgs.position_keys
    ('loc',)
    >>> lbfgs.identifier
    'loc_lbfgs'
    >>> repr(lbfgs)
    "LBFGS(('loc',), identifier=loc_lbfgs)"
    """

    position_keys: Sequence[str]
    """Names of the parameter entries owned by this optimizer."""
    optimizer: optax.GradientTransformationExtraArgs = optax.lbfgs()  # noqa: RUF009
    """Optax L-BFGS transformation."""
    identifier: str = ""
    """
    Optional optimizer-state identifier filled by :class:`~liesel.optim.OptimEngine`
    when omitted.
    """

    def step(
        self, position: Position, loss: Loss, carry: OptimCarry
    ) -> tuple[OptimCarry, jax.Array]:
        """
        Runs one L-BFGS optimizer step on ``position``.

        Parameters
        ----------
        position
            Parameter subset owned by this optimizer.
        loss
            Loss object providing :meth:`~liesel.optim.Loss.loss_train_batched`.
        carry
            Current optimizer carry. The L-BFGS state is read from and written to
            ``carry.optimizer_states[self.identifier]``.

        Returns
        -------
        tuple[OptimCarry, jax.Array]
            Updated carry and the scalar loss used for the update, evaluated at
            the supplied position before the update.
        """
        pos = position
        opt_state = carry.optimizer_states[self.identifier]

        def loss_fn(candidate: Position) -> jax.Array:
            # Line-search step sizes can promote float32 parameters under x64.
            candidate = jax.tree.map(
                lambda value, ref: jnp.asarray(value, dtype=jnp.asarray(ref).dtype),
                candidate,
                pos,
            )
            return loss.loss_train_batched(candidate, carry)[0]

        if carry.loss_state is not None:
            (value, proposal), grad = loss.value_and_grad(pos, carry)
            carry = _check_evaluation(loss, carry, value, proposal, grad)
        else:
            value_and_grad = optax.value_and_grad_from_state(loss_fn)
            value, grad = value_and_grad(pos, state=opt_state)
        updates, opt_state = self.optimizer.update(
            grad, opt_state, params=pos, value=value, grad=grad, value_fn=loss_fn
        )

        updated_position = cast(Position, optax.apply_updates(pos, updates))

        if carry.loss_state is not None:
            # Optax may retain a safe sufficient-decrease step when its search
            # budget is exhausted. Positive diagnostic errors alone are not a
            # numerical failure, and a stationary zero step is valid too.
            decrease_error = optax.tree.get(opt_state, "decrease_error", default=0.0)
            candidate_value = optax.tree.get(opt_state, "value", default=value)
            candidate_grad = optax.tree.get(opt_state, "grad", default=grad)
            moved = jnp.any(
                jnp.array([jnp.any(updated_position[k] != pos[k]) for k in pos])
            )
            stationary = jnp.all(
                jnp.array([jnp.all(g == 0) for g in jax.tree.leaves(grad)])
            )
            valid_step = _all_finite(
                (updated_position, candidate_value, candidate_grad)
            ) & ~(jnp.isinf(decrease_error) & ~moved & ~stationary)
            reason = jnp.where(valid_step, 0, -3)

            def failed_candidate(carry):
                _, failed_state = loss.loss_train_batched(updated_position, carry)
                return carry._record_failure(reason, failed_state)

            carry = jax.lax.cond(
                (reason != 0) & (carry._numerical_failure == 0),
                failed_candidate,
                lambda c: c,
                carry,
            )

        carry.position = Position(carry.position | updated_position)
        carry.optimizer_states[self.identifier] = opt_state
        return carry, cast(jax.Array, value)


jax.tree_util.register_pytree_node(LBFGS, LBFGS._tree_flatten, LBFGS._tree_unflatten)
