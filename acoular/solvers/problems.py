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
from traits.api import ABCHasStrictTraits, Bool, Instance, Property, Range, Str, cached_property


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

    def solve(self, dictionary, data):
        """Solve for one frequency bin by delegating to the attached solver.

        Parameters
        ----------
        dictionary : array-like
            Assembled dictionary matrix for one frequency bin.
        data : array-like
            Measurement data for one frequency bin.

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
        return self.solver.solve(self, dictionary, data)


class LeastSquaresProblem(BaseProblem):
    """Least-squares inverse problem with configurable dictionary scaling.

    The problem solves a single-frequency system ``dictionary * x = data``.
    Dictionary columns are scaled by name, registered via
    :func:`~acoular.solvers.register_problem_scaling`. The data is always
    normalized by its infinity norm before solving.
    """

    #: If True, constrain the source strengths to be non-negative.
    nonnegative = Bool(False)

    #: Private storage for :attr:`dictionary_scaling`.
    _dictionary_scaling = Str('none')

    #: Name of the scaling transform applied to dictionary columns.
    dictionary_scaling = Property(depends_on=['_dictionary_scaling'])

    #: Unique identifier for this problem configuration. (read-only)
    digest = Property(depends_on=['solver.digest', 'nonnegative', '_dictionary_scaling'])

    @cached_property
    def _get_digest(self):
        return digest(self)

    def _get_dictionary_scaling(self):
        get_problem_scaling(self._dictionary_scaling)
        return self._dictionary_scaling

    def _set_dictionary_scaling(self, value):
        get_problem_scaling(value)
        self._dictionary_scaling = value

    def _validate_inputs(self, dictionary, data):
        """Validate the single-frequency least-squares input shapes."""
        if dictionary.ndim != 2:
            msg = 'dictionary must be 2-dimensional.'
            raise ValueError(msg)
        if data.ndim != 1:
            msg = 'data must be 1-dimensional.'
            raise ValueError(msg)
        if dictionary.shape[0] != data.shape[0]:
            msg = 'dictionary and data must have the same number of rows.'
            raise ValueError(msg)

    def scale_dictionary(self, dictionary):
        """Scale sensing-matrix columns according to :attr:`dictionary_scaling`.

        Parameters
        ----------
        dictionary : array-like of shape (n_data, n_sources)
            Dictionary matrix for one frequency bin.

        Returns
        -------
        array-like of shape (n_data, n_sources)
            Scaled dictionary matrix.
        float or array-like
            Dictionary scale factor used to recover source strengths.
        """
        scaling = get_problem_scaling(self.dictionary_scaling)
        return scaling(dictionary, axis=0)

    def solve(self, dictionary, data):
        """Scale dictionary and data, solve via the attached solver, then rescale the result.

        The dictionary columns are scaled according to :attr:`dictionary_scaling`,
        and the data is divided by its infinity norm (left unchanged if the norm is
        zero). Both factors are removed from the solution afterward.

        Parameters
        ----------
        dictionary : array-like of shape (n_data, n_sources)
            Dictionary matrix for one frequency bin.
        data : array-like of shape (n_data,)
            Measurement data for one frequency bin.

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
        self._validate_inputs(dictionary, data)
        dictionary_scaled, dictionary_scale = self.scale_dictionary(dictionary)

        data_scale = np.linalg.norm(data, np.inf)
        if data_scale == 0:
            data_scale = 1.0
        data_scaled = data / data_scale

        solver_output = super().solve(dictionary_scaled, data_scaled)
        solver_output.solution = solver_output.solution / dictionary_scale * data_scale
        return solver_output


class L1RegularizedLeastSquaresProblem(LeastSquaresProblem):
    r"""L1-regularized least squares with the following reference objective.

    .. math::

        \min_x \frac{1}{2m}\lVert Ax-y\rVert_2^2 + \lambda\lVert x\rVert_1

    Here :math:`m` is the number of rows of the dictionary :math:`A`,
    :math:`y` is the data, and :math:`x` is the vector of source
    strengths. If :attr:`~acoular.solvers.LeastSquaresProblem.nonnegative` is true,
    the minimization is subject to :math:`x \ge 0`.

    :attr:`alpha` is the regularization parameter in :math:`[0, 1]`.
    When the solver uses :attr:`alpha` to set the L1 penalty,
    :meth:`~acoular.solvers.LassoDispatchSolver.solve` multiplies it by the zero
    threshold: :math:`\lambda = \alpha \lambda_{\max}`. Here :math:`\lambda_{\max}`
    is the smallest value of :math:`\lambda` for which :math:`x = 0` is optimal
    for the reference objective under the selected constraint.
    :class:`~acoular.solvers.LassoLarsBICSolver` instead uses an information criterion
    (BIC by default) to set the L1 penalty. It passes :attr:`alpha` unchanged so
    the backend can warn if the value is nonzero.

    :meth:`~acoular.solvers.LeastSquaresProblem.solve` scales the dictionary according
    to :attr:`~acoular.solvers.LeastSquaresProblem.dictionary_scaling`, normalizes the
    data by its infinity norm if nonzero, and passes the scaled inputs to the attached
    :attr:`~acoular.solvers.BaseProblem.solver`. It rescales the solution
    to the original coordinates.
    """

    #: Regularization parameter in [0, 1], defaulting to 0.0.
    #: When used to set the L1 penalty, 0 gives no L1 penalty and 1 gives the zero
    #: threshold for the reference objective. Information-criterion solvers select
    #: their own penalty.
    alpha = Range(low=0.0, high=1.0, value=0)

    #: Unique identifier for this problem configuration. (read-only)
    digest = Property(depends_on=['solver.digest', 'nonnegative', '_dictionary_scaling', 'alpha'])

    @cached_property
    def _get_digest(self):
        return digest(self)
