# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""PyLops-backed solver backend implementations.

.. autosummary::
    :toctree: generated/

    pylops_fista_lasso_backend
    pylops_split_bregman_lasso_backend
"""

from acoular.solvers.base import SolverOutput

from .backends import register_solver_backend


# ------------------------------------------------------------------------------
def pylops_fista_lasso_backend(dictionary, data, alpha, nonnegative, n_iter, backend_kwargs):
    """Solve L1-regularized least squares via PyLops FISTA.

    The backend multiplies the regularization parameter ``alpha`` by ``2 * m``
    (``m`` is the number of data points) and passes the result as ``eps`` to
    match FISTA's objective ``||Ax - y||^2 + eps * ||x||_p``, which has no
    ``1/(2m)`` prefactor.
    The conversion assumes the default ``threshkind='soft'`` (``p=1``).

    Parameters
    ----------
    dictionary : array-like of shape (n_data, n_sources)
        Scaled dictionary matrix for one frequency bin.
    data : array-like of shape (n_data,)
        Scaled measurement data for one frequency bin.
    alpha : float
        Regularization parameter in the reference objective ``||Ax - y||² / (2m) + alpha * ||x||₁``.
    nonnegative : bool
        Must be false; this backend solves the unconstrained problem.
    n_iter : int
        Maximum number of iterations; mapped to PyLops' ``niter``.
    backend_kwargs : dict
        Options for PyLops FISTA. ``backend_kwargs['alpha']`` is the PyLops
        step size, not Acoular's regularization parameter.

    Returns
    -------
    SolverOutput
        Solved source strengths in `.solution`; `.info` contains the effective iteration
        count (``niter``) and the cost history (``cost``) for the scaled problem.

    Raises
    ------
    ValueError
        If ``nonnegative=True``.
    """
    if nonnegative:
        msg = 'PyLops FISTA does not support nonnegative=True.'
        raise ValueError(msg)

    from pylops import MatrixMult
    from pylops.optimization.sparsity import fista

    operator = MatrixMult(dictionary)
    m = data.shape[0]
    eps = alpha * 2 * m
    xinv, niter, cost = fista(Op=operator, y=data, eps=eps, niter=n_iter, **backend_kwargs)
    return SolverOutput(solution=xinv, info={'niter': niter, 'cost': cost})


register_solver_backend('fista_lasso', 'pylops', pylops_fista_lasso_backend, dependency='pylops')


# ------------------------------------------------------------------------------
def pylops_split_bregman_lasso_backend(dictionary, data, alpha, nonnegative, backend_kwargs):
    """Solve L1-regularized least squares via PyLops Split Bregman.

    The backend multiplies the regularization parameter ``alpha`` by ``m``
    (``m`` is the number of data points) and uses the single L1 regularizer
    ``(alpha * m) * Identity``. With ``mu=1`` and ``epsRL1s=[1]``, this matches
    the objective ``0.5 * ||Ax - y||^2 + (alpha * m) * ||x||_1``.

    Parameters
    ----------
    dictionary : array-like of shape (n_data, n_sources)
        Scaled dictionary matrix for one frequency bin.
    data : array-like of shape (n_data,)
        Scaled measurement data for one frequency bin.
    alpha : float
        Regularization parameter in the reference objective ``||Ax - y||² / (2m) + alpha * ||x||₁``.
    nonnegative : bool
        Must be false; this backend solves the unconstrained problem.
    backend_kwargs : dict
        Options for PyLops Split Bregman.

    Returns
    -------
    SolverOutput
        Solved source strengths in `.solution`; `.info` contains the outer iteration
        count (``itn_out``) and the cost history (``cost``) for the scaled problem.

    Raises
    ------
    ValueError
        If ``nonnegative=True``.
    """
    if nonnegative:
        msg = 'PyLops Split Bregman does not support nonnegative=True.'
        raise ValueError(msg)

    from pylops import Identity, MatrixMult
    from pylops.optimization.sparsity import splitbregman

    num_points = dictionary.shape[1]
    operator = MatrixMult(dictionary)
    m = data.shape[0]
    regularizer = alpha * m * Identity(num_points)
    kwargs = {'epsRL1s': [1], **backend_kwargs}
    xinv, itn_out, cost = splitbregman(Op=operator, RegsL1=[regularizer], y=data, **kwargs)
    return SolverOutput(solution=xinv, info={'itn_out': itn_out, 'cost': cost})


register_solver_backend('split_bregman_lasso', 'pylops', pylops_split_bregman_lasso_backend, dependency='pylops')
