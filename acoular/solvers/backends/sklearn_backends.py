# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------

"""Scikit-learn-backed solver backend implementations.

.. autosummary::
    :toctree: generated/

    sklearn_nnls_backend
    sklearn_lasso_lars_backend
    sklearn_lasso_lars_ic_backend
    sklearn_ompcv_backend
"""

from warnings import warn

from acoular.solvers.base import SolverOutput

from .backends import register_solver_backend

from sklearn.linear_model import LassoLars, LassoLarsIC, LinearRegression, OrthogonalMatchingPursuitCV


# ------------------------------------------------------------------------------
def sklearn_nnls_backend(dictionary, data, nonnegative, backend_kwargs):
    """Solve least squares via scikit-learn's LinearRegression.

    Parameters
    ----------
    dictionary : array-like of shape (n_data, n_sources)
        Scaled dictionary matrix for one frequency bin.
    data : array-like of shape (n_data,)
        Scaled measurement data for one frequency bin.
    nonnegative : bool or None
        Whether to constrain the source strengths to be nonnegative.
        ``None`` (no flag given by the problem) constrains them, as for NNLS.
    backend_kwargs : dict
        Additional options for scikit-learn's LinearRegression.
        ``fit_intercept`` defaults to ``False`` and cannot be set to ``True``.

    Returns
    -------
    SolverOutput
        Solved source strengths in `.solution` and the fitted LinearRegression
        estimator for the scaled problem in `.info['model']`.
    """
    positive = True if nonnegative is None else nonnegative
    kwargs = {'fit_intercept': False, **backend_kwargs}
    model = LinearRegression(positive=positive, **kwargs)
    model.fit(dictionary, data)
    return SolverOutput(solution=model.coef_, info={'model': model})


# Default backend for NNLSSolver, also used by BeamformerCMF(method='NNLS').
register_solver_backend('nnls', 'sklearn', sklearn_nnls_backend, dependency='sklearn')


# ------------------------------------------------------------------------------
def sklearn_lasso_lars_backend(dictionary, data, alpha, nonnegative, backend_kwargs):
    """Solve L1-regularized least squares via scikit-learn's LassoLars.

    The model is fitted without an intercept, matching the uncentered objective.

    Parameters
    ----------
    dictionary : array-like of shape (n_data, n_sources)
        Scaled dictionary matrix for one frequency bin.
    data : array-like of shape (n_data,)
        Scaled measurement data for one frequency bin.
    alpha : float
        Regularization parameter in the reference objective ``||Ax - y||² / (2m) + alpha * ||x||₁``.
    nonnegative : bool
        Whether to constrain the source strengths to be nonnegative.
    backend_kwargs : dict
        Additional options for scikit-learn's LassoLars.

    Returns
    -------
    SolverOutput
        Solved source strengths in `.solution` and the fitted LassoLars
        estimator for the scaled problem in `.info['model']`.
    """
    kwargs = {'fit_intercept': False, **backend_kwargs}
    model = LassoLars(alpha=alpha, positive=nonnegative, **kwargs)
    model.fit(dictionary, data)
    return SolverOutput(solution=model.coef_, info={'model': model})


# default (and currently only) backend for LassoLarsSolver --
# required to reproduce legacy CMF LassoLars behavior exactly
register_solver_backend('lasso_lars', 'sklearn', sklearn_lasso_lars_backend, dependency='sklearn')


# ------------------------------------------------------------------------------
def sklearn_lasso_lars_ic_backend(dictionary, data, alpha, nonnegative, backend_kwargs):
    """Solve L1-regularized least squares via scikit-learn's LassoLarsIC.

    LassoLarsIC uses an information criterion (BIC by default) to select the
    regularization parameter rather than using the value passed by the solver.

    Parameters
    ----------
    dictionary : array-like of shape (n_data, n_sources)
        Scaled dictionary matrix for one frequency bin.
    data : array-like of shape (n_data,)
        Scaled measurement data for one frequency bin.
    alpha : float
        The problem's regularization parameter, passed unchanged by the solver.
        The backend uses it only to warn if the value is nonzero.
    nonnegative : bool
        Whether to constrain the source strengths to be nonnegative.
    backend_kwargs : dict
        Additional options for scikit-learn's LassoLarsIC, including ``criterion``.

    Returns
    -------
    SolverOutput
        Solved source strengths in `.solution` and the fitted LassoLarsIC
        estimator for the scaled problem in `.info['model']`.
    """
    if alpha != 0:
        warn(
            'For LassoLarsBIC, alpha has no effect because the selected information criterion sets the penalty. See '
            'https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LassoLarsIC.html',
            stacklevel=5,
        )
    kwargs = {'criterion': 'bic', 'fit_intercept': False, **backend_kwargs}
    model = LassoLarsIC(positive=nonnegative, **kwargs)
    model.fit(dictionary, data)
    return SolverOutput(solution=model.coef_, info={'model': model})


# default (and currently only) backend for LassoLarsBICSolver --
# required to reproduce legacy CMF LassoLarsBIC behavior exactly
register_solver_backend('lasso_lars_bic', 'sklearn', sklearn_lasso_lars_ic_backend, dependency='sklearn')


# ------------------------------------------------------------------------------
def sklearn_ompcv_backend(dictionary, data, nonnegative, backend_kwargs):
    """Solve via scikit-learn's cross-validated Orthogonal Matching Pursuit.

    Parameters
    ----------
    dictionary : array-like of shape (n_data, n_sources)
        Scaled dictionary matrix for one frequency bin.
    data : array-like of shape (n_data,)
        Scaled measurement data for one frequency bin.
    nonnegative : bool or None
        Must be False or ``None``; OMPCV does not support a non-negativity constraint.
    backend_kwargs : dict
        Additional options for scikit-learn's OrthogonalMatchingPursuitCV.

    Returns
    -------
    SolverOutput
        Solved source strengths in `.solution` and the fitted
        OrthogonalMatchingPursuitCV estimator for the scaled problem in `.info['model']`.

    Raises
    ------
    ValueError
        If ``nonnegative=True``.
    """
    if nonnegative:
        msg = 'scikit-learn OMPCV does not support nonnegative=True.'
        raise ValueError(msg)
    kwargs = {'fit_intercept': False, **backend_kwargs}
    model = OrthogonalMatchingPursuitCV(**kwargs)
    model.fit(dictionary, data)
    return SolverOutput(solution=model.coef_, info={'model': model})


# default (and currently only) backend for OMPCVSolver --
# required to reproduce legacy CMF OMPCV behavior exactly
register_solver_backend('ompcv', 'sklearn', sklearn_ompcv_backend, dependency='sklearn')
