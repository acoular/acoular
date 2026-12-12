# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""SciPy-backed solver backend implementations.

.. autosummary::
    :toctree: generated/

    scipy_nnls_backend
    scipy_lbfgsb_backend
"""

from acoular.solvers.base import SolverOutput

from .backends import register_solver_backend

import numpy as np
from scipy.optimize import fmin_l_bfgs_b, nnls


# ------------------------------------------------------------------------------
def scipy_nnls_backend(dictionary, data, *, nonnegative, backend_kwargs):
    """Solve non-negative least squares via :func:`scipy.optimize.nnls`.

    Parameters
    ----------
    dictionary : array-like of shape (n_data, n_sources)
        Scaled dictionary matrix for one frequency bin.
    data : array-like of shape (n_data,)
        Scaled measurement data for one frequency bin.
    nonnegative : bool or None
        Must be True or ``None``; SciPy NNLS always constrains the source strengths
        to be nonnegative.
    backend_kwargs : dict
        Additional options for :func:`scipy.optimize.nnls`.

    Returns
    -------
    SolverOutput
        Solved source strengths in `.solution` and the 2-norm of the residual
        in scaled problem coordinates in `.info['rnorm']`.

    Raises
    ------
    ValueError
        If ``nonnegative=False``.
    """
    if nonnegative is False:
        msg = 'SciPy NNLS does not support nonnegative=False.'
        raise ValueError(msg)
    x, rnorm = nnls(dictionary, data, **backend_kwargs)
    return SolverOutput(solution=x, info={'rnorm': rnorm})


# second registered backend for 'nnls', alongside sklearn_backends.py's 'sklearn' one
register_solver_backend('nnls', 'scipy', scipy_nnls_backend, dependency='scipy')


# ------------------------------------------------------------------------------
def scipy_lbfgsb_backend(dictionary, data, *, nonnegative, backend_kwargs):
    """Solve via scipy's L-BFGS-B constrained optimizer.

    Reproduces the current CMF fmin_l_bfgs_b behavior.

    Parameters
    ----------
    dictionary : array-like of shape (n_data, n_sources)
        Scaled dictionary matrix for one frequency bin.
    data : array-like of shape (n_data,)
        Scaled measurement data for one frequency bin.
    nonnegative : bool or None
        Whether to constrain the source strengths to be nonnegative by default.
        ``None`` (no flag given by the problem) leaves them unconstrained.
    backend_kwargs : dict
        Additional options for :func:`scipy.optimize.fmin_l_bfgs_b`.
        An explicit ``bounds`` option overrides the bounds derived from ``nonnegative``.
        Set ``x0`` to override the initial guess, which defaults to an all-ones
        vector in scaled problem coordinates.

    Returns
    -------
    SolverOutput
        Solved source strengths in `.solution`. `.info` contains the return values
        of :func:`scipy.optimize.fmin_l_bfgs_b` under their documented names: the
        objective value at the minimum (``f``) and the information dictionary
        (``d``), passed unchanged. Both refer to the scaled problem.
    """
    num_points = dictionary.shape[1]
    data_column = data[:, np.newaxis]

    def function(x):
        func = x.T @ dictionary.T @ dictionary @ x - 2 * data.T @ dictionary @ x + data.T @ data
        der = 2 * dictionary.T @ dictionary @ x.T[:, np.newaxis] - 2 * dictionary.T @ data_column
        return func, der[:, 0]

    lower = 0.0 if nonnegative else -np.inf
    bounds = np.tile((lower, np.inf), (num_points, 1))
    kwargs = {'x0': np.ones(num_points), 'bounds': bounds, **backend_kwargs}
    x, f, d = fmin_l_bfgs_b(function, **kwargs)
    return SolverOutput(solution=x, info={'f': f, 'd': d})


register_solver_backend('lbfgsb', 'scipy', scipy_lbfgsb_backend, dependency='scipy')
