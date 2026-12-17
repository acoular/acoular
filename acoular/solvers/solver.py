# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""Solver backends for least-squares-style inverse problems.

.. autosummary::
    :toctree: generated/

    LeastSquaresSolver
    BackendDispatchSolver
    LassoDispatchSolver
    NNLSSolver
    LassoLarsSolver
    LassoLarsBICSolver
    OMPCVSolver
    LBFGSBSolver
    FISTALassoSolver
    SplitBregmanLassoSolver
"""

from abc import abstractmethod

from acoular.base import AcoularBase

from .backends import get_solver_backend
from .base import SolverBase

import numpy as np
from traits.api import Dict, Int, Property, Str


class LeastSquaresSolver(SolverBase):
    """Semantic base class for least-squares-style solvers."""


class BackendDispatchSolver(LeastSquaresSolver):
    """Base class for solvers that dispatch to a registered backend by family name."""

    @abstractmethod
    def _family(self):
        """Solver family used for backend registry lookups. Subclasses must override this."""

    #: Private storage for :attr:`backend`.
    # Subclasses override the default via re-declaration.
    _backend = Str()

    #: Name of the registered backend implementation to use.
    backend = Property(depends_on=['_backend'])

    #: Additional backend-specific keyword arguments.
    backend_kwargs = Dict()

    #: Unique identifier for this solver configuration. (read-only)
    digest = Property(fget=AcoularBase._get_digest, depends_on=['_backend', 'backend_kwargs'])

    def _get_backend(self):
        return self._backend

    def _set_backend(self, value):
        get_solver_backend(self._family, value)
        self._backend = value

    def solve(self, problem, dictionary, data):
        """Solve the problem by dispatching to the selected registered backend.

        The backend receives the dictionary and data unchanged with the signature
        ``(dictionary, data, nonnegative, backend_kwargs)``.
        Backend options are passed as a shallow copy.
        Set an initial guess in ``backend_kwargs`` where supported.

        Parameters
        ----------
        problem : BaseProblem
            Problem instance that delegates to this solver. Its ``nonnegative`` flag
            is forwarded unchanged, or ``None`` if the problem has no such flag.
            The backend decides how to handle ``None`` and rejects unsupported values.
        dictionary : array-like of shape (n_data, n_sources)
            Dictionary matrix for one frequency bin.
        data : array-like of shape (n_data,)
            Measurement data for one frequency bin.

        Returns
        -------
        SolverOutput
            Solved source strengths (in `.solution`) plus optional backend
            diagnostics (in `.info`), in the coordinates of the supplied inputs.
        """
        backend_func = get_solver_backend(self._family, self.backend)
        return backend_func(
            dictionary,
            data,
            nonnegative=getattr(problem, 'nonnegative', None),
            backend_kwargs=dict(self.backend_kwargs),
        )


class LassoDispatchSolver(BackendDispatchSolver):
    """Base class for backend-dispatched Lasso solvers."""

    def _get_backend_alpha(self, problem, dictionary, data):
        """Multiply the problem's regularization parameter by the zero threshold."""
        m = len(data)
        corr = dictionary.conj().T @ data
        corr = corr.real if problem.nonnegative else np.abs(corr)
        alpha_max = max(0.0, float(np.max(corr))) / m
        return problem.alpha * alpha_max

    def solve(self, problem, dictionary, data):
        """Dispatch the scaled inputs unchanged, along with the regularization parameter.

        When the backend uses ``alpha`` to set the L1 penalty, dispatch multiplies the
        problem's regularization parameter by the theoretical zero threshold (``alpha_max``)
        for the uncentered, no-intercept formulation. If the backend fits an intercept,
        the actual threshold for zero source strengths may differ. The BIC solver passes
        the problem's regularization parameter unchanged so the backend can warn if it is
        nonzero; the information criterion determines the L1 penalty.

        The backend signature is
        ``(dictionary, data, alpha, nonnegative, backend_kwargs)``.
        Backend options are passed as a shallow copy, separate from ``alpha``.
        For a fixed initial guess with a PyLops backend, set ``backend_kwargs['x0']``.
        """
        alpha = self._get_backend_alpha(problem, dictionary, data)
        backend_func = get_solver_backend(self._family, self.backend)
        return backend_func(
            dictionary, data, alpha=alpha, nonnegative=problem.nonnegative, backend_kwargs=dict(self.backend_kwargs)
        )


class NNLSSolver(BackendDispatchSolver):
    """Non-negative least-squares solver.

    Dispatches to a registered backend.
    """

    _family = 'nnls'
    _backend = Str('sklearn')


class LassoLarsSolver(LassoDispatchSolver):
    """Lasso (L1-regularized least squares) solver via LARS.

    Dispatches to a registered backend.
    """

    _family = 'lasso_lars'
    _backend = Str('sklearn')


class LassoLarsBICSolver(LassoDispatchSolver):
    """Lasso solver via LARS with information-criterion selection (BIC by default).

    Dispatches to a registered backend, which uses the information criterion to set the
    L1 penalty. The solver passes the problem's regularization parameter unchanged so the
    backend can warn if it is nonzero.
    """

    _family = 'lasso_lars_bic'
    _backend = Str('sklearn')

    def _get_backend_alpha(self, problem, dictionary, data):  # noqa: ARG002
        return getattr(problem, 'alpha', 0.0)


class OMPCVSolver(BackendDispatchSolver):
    """Orthogonal Matching Pursuit (cross-validated) solver.

    Dispatches to a registered backend.
    """

    _family = 'ompcv'
    _backend = Str('sklearn')


class LBFGSBSolver(BackendDispatchSolver):
    """L-BFGS-B constrained optimization solver.

    Dispatches to a registered backend.
    """

    _family = 'lbfgsb'
    _backend = Str('scipy')


class FISTALassoSolver(LassoDispatchSolver):
    """L1-regularized least squares solver via FISTA.

    Dispatches to a registered backend.
    """

    _family = 'fista_lasso'
    _backend = Str('pylops')

    #: Maximum number of iterations. Passed to the backend as the ``n_iter``
    #: argument; backends map it to their native parameter (PyLops FISTA: ``niter``).
    n_iter = Int(10)

    #: Unique identifier for this solver configuration. (read-only)
    digest = Property(fget=AcoularBase._get_digest, depends_on=['_backend', 'backend_kwargs', 'n_iter'])

    def solve(self, problem, dictionary, data):
        """Dispatch with :attr:`n_iter` as its own backend argument.

        The backend signature for the ``'fista_lasso'`` family is
        ``(dictionary, data, alpha, nonnegative, n_iter, backend_kwargs)``.
        """
        alpha = self._get_backend_alpha(problem, dictionary, data)
        backend_func = get_solver_backend(self._family, self.backend)
        return backend_func(
            dictionary,
            data,
            alpha=alpha,
            nonnegative=problem.nonnegative,
            n_iter=self.n_iter,
            backend_kwargs=dict(self.backend_kwargs),
        )


class SplitBregmanLassoSolver(LassoDispatchSolver):
    """L1-regularized least squares solver via PyLops Split Bregman.

    Dispatches to a registered backend.
    """

    _family = 'split_bregman_lasso'
    _backend = Str('pylops')
