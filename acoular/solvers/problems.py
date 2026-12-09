# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""Abstract problem interfaces for inverse methods.

.. autosummary::
    :toctree: generated/

    BaseProblem
    LeastSquaresProblem
    L1RegularizedLeastSquaresProblem
"""

from acoular.internal import digest

from .base import SolverBase
from .scalings import get_problem_scaling

import numpy as np
from traits.api import ABCHasStrictTraits, Bool, Float, Instance, Property, Range, Str, cached_property


class BaseProblem(ABCHasStrictTraits):
    """Common interface for inverse problems that delegate solving to an attached solver.

    A problem defines the mathematical interpretation of the assembled inputs.
    The attached solver performs the numerical solve.
    """

    #: Solver instance used to solve the assembled inverse problem.
    solver = Instance(SolverBase)

    #: Unique identifier for this problem configuration. (read-only)
    digest = Property(depends_on=['solver.digest'])

    @cached_property
    def _get_digest(self):
        return digest(self)

    def solve(self, dictionary_matrix, data, start_value=None):
        """Solve for one frequency bin by delegating to the attached solver.

        Parameters
        ----------
        dictionary_matrix : array-like
            Assembled dictionary matrix for one frequency bin.
        data : array-like
            Measurement data for one frequency bin.
        start_value : array-like, optional
            Solver-specific numerical start value.

        Returns
        -------
        SolverOutput
            Solver output produced by the attached solver.

        Raises
        ------
        ValueError
            If no solver is attached to this problem.
        """
        if self.solver is None:
            msg = 'No solver attached to this problem instance.'
            raise ValueError(msg)
        return self.solver.solve(self, dictionary_matrix, data, start_value=start_value)


class LeastSquaresProblem(BaseProblem):
    """Least-squares inverse problem with configurable dictionary scaling.

    The problem solves a single-frequency system ``dictionary_matrix * x = data``.
    Dictionary columns are scaled by name, registered via
    :func:`~acoular.solvers.register_problem_scaling`. The data is always
    normalized by its infinity norm before solving.
    """

    #: If True, constrain the source strengths to be non-negative.
    nonnegative = Bool(False)

    #: Working-unit multiplier applied to scaled data before solving, preserving
    #: historical Acoular behavior. Not a registered scaling transform.
    unit_mult = Float(1)

    #: Private storage for :attr:`dictionary_scaling`.
    _dictionary_scaling = Str('none')

    #: Name of the scaling transform applied to dictionary columns.
    dictionary_scaling = Property(depends_on=['_dictionary_scaling'])

    #: Unique identifier for this problem configuration. (read-only)
    digest = Property(depends_on=['solver.digest', 'nonnegative', '_dictionary_scaling', 'unit_mult'])

    @cached_property
    def _get_digest(self):
        return digest(self)

    def _get_dictionary_scaling(self):
        get_problem_scaling(self._dictionary_scaling)
        return self._dictionary_scaling

    def _set_dictionary_scaling(self, value):
        get_problem_scaling(value)
        self._dictionary_scaling = value

    def _validate_inputs(self, dictionary_matrix, data):
        """Validate the single-frequency least-squares input shapes."""
        if dictionary_matrix.ndim != 2:
            msg = 'dictionary_matrix must be 2-dimensional.'
            raise ValueError(msg)
        if data.ndim != 1:
            msg = 'data must be 1-dimensional.'
            raise ValueError(msg)
        if dictionary_matrix.shape[0] != data.shape[0]:
            msg = 'dictionary_matrix and data must have the same number of rows.'
            raise ValueError(msg)

    def scale_dictionary(self, dictionary_matrix):
        """Scale sensing-matrix columns according to :attr:`dictionary_scaling`.

        Parameters
        ----------
        dictionary_matrix : array-like of shape (n_data, n_sources)
            Dictionary matrix for one frequency bin.

        Returns
        -------
        array-like of shape (n_data, n_sources)
            Scaled dictionary matrix.
        float or array-like
            Dictionary scale factor used to recover source strengths.
        """
        scaling = get_problem_scaling(self.dictionary_scaling)
        return scaling(dictionary_matrix, axis=0)

    def solve(self, dictionary_matrix, data, start_value=None):
        """Scale dictionary and data, solve via the attached solver, then rescale the result.

        The dictionary columns are scaled according to :attr:`dictionary_scaling`,
        and the data is divided by its infinity norm (left unchanged if the norm is
        zero). Both factors are removed from the solution afterward.
        The optional *start_value* is forwarded to the attached solver. It does
        not define a warm-start policy in the problem itself.

        Parameters
        ----------
        dictionary_matrix : array-like of shape (n_data, n_sources)
            Dictionary matrix for one frequency bin.
        data : array-like of shape (n_data,)
            Measurement data for one frequency bin.
        start_value : array-like of shape (n_sources,), optional
            Solver-specific numerical start value.

        Returns
        -------
        SolverOutput
            Solver output with `.solution` rescaled to the unscaled problem coordinates.

        Raises
        ------
        ValueError
            If the input shapes do not match the single-frequency least-squares
            contract, or if no solver is attached to this problem.
        """
        self._validate_inputs(dictionary_matrix, data)
        dictionary_matrix_scaled, dictionary_scale = self.scale_dictionary(dictionary_matrix)

        data_scale = np.linalg.norm(data, np.inf)
        if data_scale == 0:
            data_scale = 1.0
        data_scaled = data / data_scale
        data_work = data_scaled * self.unit_mult

        solver_output = super().solve(dictionary_matrix_scaled, data_work, start_value=start_value)
        solver_output.solution = solver_output.solution / dictionary_scale * data_scale / self.unit_mult
        return solver_output


class L1RegularizedLeastSquaresProblem(LeastSquaresProblem):
    """Least-squares inverse problem with an added L1 regularization term.

    Adds :attr:`alpha`, the relative weight of the L1 penalty in ``[0, 1]``.
    :attr:`alpha` = 1 corresponds to :meth:`_get_implicit_alpha`'s threshold, the
    smallest value for which the nonnegative LASSO solution is all-zero.
    """

    #: Weight of the L1 regularization term.
    alpha = Range(low=0.0, high=1.0, value=0)

    def _get_implicit_alpha(self, dictionary_matrix_scaled, data_scaled):
        """Return :attr:`alpha` as a fraction of the smallest alpha that gives an all-zero solution.

        Computed for the canonical objective
        ``(1 / (2*m)) * ||dictionary_matrix_scaled @ x - data_scaled||^2 + lambda * ||x||_1``.
        The result is in that objective's units; a backend using a different
        convention must rescale it by its own backend-specific factor.
        """
        m = data_scaled.shape[0]
        corr = dictionary_matrix_scaled.conj().T @ data_scaled
        corr = corr.real if self.nonnegative else np.abs(corr)
        alpha_max = max(0.0, float(np.max(corr))) / m
        return self.alpha * alpha_max

    #: Unique identifier for this problem configuration. (read-only)
    digest = Property(depends_on=['solver.digest', 'nonnegative', '_dictionary_scaling', 'alpha', 'unit_mult'])

    @cached_property
    def _get_digest(self):
        return digest(self)
