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
def pylops_fista_lasso_backend(solver, problem, dictionary_matrix, data, start_value=None):  # noqa: ARG001
    """Solve L1-regularized least squares via PyLops FISTA.

    `problem.alpha` is converted to pylops FISTA's own regularization
    convention via :meth:`~acoular.solvers.L1RegularizedLeastSquaresProblem._get_implicit_alpha`,
    scaled by ``2 * m`` (`m` = number of data points) to match FISTA's native
    objective ``||Ax - y||^2 + eps * ||x||_p``, which has no ``1/(2m)`` prefactor.
    This backend never overrides ``threshkind``, so it stays at pylops' default
    (``'soft'``), making ``p=1`` — the L1 case the alpha conversion is derived for.

    Parameters
    ----------
    solver : FISTALassoSolver
        Solver instance carrying :attr:`~acoular.solvers.FISTALassoSolver.backend_kwargs`.
    problem : L1RegularizedLeastSquaresProblem
        Problem instance carrying `alpha`.
    dictionary_matrix : array-like of shape (n_data, n_sources)
        Scaled dictionary matrix for one frequency bin.
    data : array-like of shape (n_data,)
        Scaled measurement data for one frequency bin.
    start_value : array-like of shape (n_sources,), optional
        Unused by this backend.

    Returns
    -------
    SolverOutput
        Solved source strengths in `.solution`; iteration/cost diagnostics in `.info`.
    """
    from pylops import MatrixMult
    from pylops.optimization.sparsity import fista

    operator = MatrixMult(dictionary_matrix)
    kwargs = {'tol': 1e-10, 'show': False}
    kwargs.update(solver.backend_kwargs)
    m = data.shape[0]
    eps = problem._get_implicit_alpha(dictionary_matrix, data) * 2 * m
    solution, iterations, cost = fista(Op=operator, y=data, eps=eps, alpha=None, **kwargs)
    return SolverOutput(solution=solution, info={'iterations': iterations, 'scaled_cost': cost})


register_solver_backend('fista_lasso', 'pylops', pylops_fista_lasso_backend, dependency='pylops')


# ------------------------------------------------------------------------------
def pylops_split_bregman_lasso_backend(solver, problem, dictionary_matrix, data, start_value=None):  # noqa: ARG001
    """Solve L1-regularized least squares via PyLops Split Bregman.

    `problem.alpha` is converted to pylops splitbregman's own regularization
    convention via :meth:`~acoular.solvers.L1RegularizedLeastSquaresProblem._get_implicit_alpha`,
    scaled by ``m`` (`m` = number of data points) to match this call's native
    objective ``0.5 * ||Ax - y||^2 + alpha * ||x||_1`` (with ``mu=1``, a single
    L1 regularizer ``alpha * Identity``, weight ``epsRL1s=[1]``).

    Parameters
    ----------
    solver : SplitBregmanLassoSolver
        Solver instance carrying :attr:`~acoular.solvers.SplitBregmanLassoSolver.backend_kwargs`.
    problem : L1RegularizedLeastSquaresProblem
        Problem instance carrying `alpha`.
    dictionary_matrix : array-like of shape (n_data, n_sources)
        Scaled dictionary matrix for one frequency bin.
    data : array-like of shape (n_data,)
        Scaled measurement data for one frequency bin.
    start_value : array-like of shape (n_sources,), optional
        Unused by this backend.

    Returns
    -------
    SolverOutput
        Solved source strengths in `.solution`; iteration/cost diagnostics in `.info`.
    """
    from pylops import Identity, MatrixMult
    from pylops.optimization.sparsity import splitbregman

    num_points = dictionary_matrix.shape[1]
    operator = MatrixMult(dictionary_matrix)
    m = data.shape[0]
    regularizer = problem._get_implicit_alpha(dictionary_matrix, data) * m * Identity(num_points)
    kwargs = {
        'niter_inner': 5,
        'RegsL2': None,
        'dataregsL2': None,
        'mu': 1.0,
        'epsRL1s': [1],
        'tol': 1e-10,
        'tau': 1.0,
        'show': False,
    }
    kwargs.update(solver.backend_kwargs)
    solution, iterations, cost = splitbregman(Op=operator, RegsL1=[regularizer], y=data, **kwargs)
    return SolverOutput(solution=solution, info={'iterations': iterations, 'scaled_cost': cost})


register_solver_backend('split_bregman_lasso', 'pylops', pylops_split_bregman_lasso_backend, dependency='pylops')
