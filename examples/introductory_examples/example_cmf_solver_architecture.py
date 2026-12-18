# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
# %%
"""CMF solver architecture -- Problem and Solver, composed.
============================================================

:class:`~acoular.fbeamform.BeamformerCMF` fits a modeled cross-spectral
matrix to measured data for each frequency bin. Solving that fit is split
into two parts: a :class:`~acoular.solvers.LeastSquaresProblem` describes
*what* is being solved (non-negativity, scaling, an optional L1 penalty),
while a :class:`~acoular.solvers.SolverBase` describes *how* the numbers
are actually computed. Choosing a built-in ``method=`` on ``BeamformerCMF``
just configures one of each.

This example first shows what that configuration can do, then shows that
every part of it is extensible: a new solver class, a new scaling, and a
new numerical backend can each be added without changing BeamformerCMF or
any of the existing solvers.
"""

from acoular.solvers import (
    LeastSquaresProblem,
    LeastSquaresSolver,
    NNLSSolver,
    SolverOutput,
)
from acoular.solvers.backends import register_solver_backend
from acoular.solvers.scalings import register_problem_scaling, unit_l2_scaling

import numpy as np
from sklearn.linear_model import LinearRegression

# %%
# A single-frequency-bin CMF problem: ``dictionary @ x = data``.
# ``A`` stands in for the steering-vector dictionary, ``data`` for one row
# of the vectorized cross-spectral matrix.
A = np.random.randn(40, 12)
x_true = np.zeros(12)
x_true[[2, 7, 11]] = [3.0, 1.5, 6]
data = A @ x_true + 0.01 * np.random.randn(40)


# %%
# Internal check, not part of the published user guide: confirming that
# ``Problem.solve()`` matches a plain scikit-learn fit done by hand (scale
# the dictionary columns, normalize the data, fit through the origin, then
# undo both scalings).
A_scaled, dictionary_scale = unit_l2_scaling(A, axis=0)
data_scale = np.linalg.norm(data, np.inf) or 1.0
model = LinearRegression(positive=True, fit_intercept=False).fit(A_scaled, data / data_scale)
x_manual = model.coef_ / dictionary_scale * data_scale
problem = LeastSquaresProblem(solver=NNLSSolver(), nonnegative=True, dictionary_scaling='unit_l2')
x_problem = problem.solve(A, data).solution
print('Equivalent to the manual fit:', np.allclose(x_manual, x_problem))

# %%
# A method's numerical library is a backend choice, not something baked
# into the method itself. The same ``'nnls'`` method has two registered
# backends here; choosing between them is one keyword.
same_via_sklearn = LeastSquaresProblem(
    solver=NNLSSolver(backend='sklearn', backend_kwargs={'fit_intercept': False}),
    nonnegative=True,
    dictionary_scaling='unit_l2',
)
same_via_scipy = LeastSquaresProblem(solver=NNLSSolver(backend='scipy'), nonnegative=True, dictionary_scaling='unit_l2')
x_sklearn = same_via_sklearn.solve(A, data).solution
x_scipy = same_via_scipy.solve(A, data).solution
print('Same method, two backends, same answer:', np.allclose(x_sklearn, x_scipy))


# %%
# Adding a solver that was never one of the 7 built-in methods only needs a
# subclass of :class:`~acoular.solvers.LeastSquaresSolver` implementing
# ``solve()`` and returning a :class:`~acoular.solvers.SolverOutput`.
class RidgeSolver(LeastSquaresSolver):
    def solve(self, problem, dictionary, data):  # noqa: ARG002
        n = dictionary.shape[1]
        sol = np.linalg.solve(dictionary.T @ dictionary + 0.1 * np.eye(n), dictionary.T @ data)
        return SolverOutput(solution=sol)


custom = LeastSquaresProblem(solver=RidgeSolver(), dictionary_scaling='unit_l2')
print('Custom solver, same interface:', np.round(custom.solve(A, data).solution, 2))


# %%
# A custom scaling is just a function with the same
# ``(array, axis) -> (scaled_array, scale)`` signature as the built-ins,
# registered under a name.


@register_problem_scaling('max_abs')
def max_abs_scaling(array, axis=None):
    scale = np.max(np.abs(array), axis=axis)
    return array / scale, scale


custom_scaling = LeastSquaresProblem(solver=NNLSSolver(), nonnegative=True, dictionary_scaling='max_abs')
print('Custom scaling:', np.round(custom_scaling.solve(A, data).solution, 2))


# %%
# A custom backend accepts the inputs for its solver family. For NNLS, the solver
# passes ``dictionary`` and ``data`` positionally and ``nonnegative`` and
# ``backend_kwargs`` by name.
# (Illustrative only -- lstsq + clipping is not a correct NNLS solver.)


def naive_nnls_backend(dictionary, data, nonnegative, backend_kwargs):
    kwargs = {'rcond': None, **backend_kwargs}
    solution, *_ = np.linalg.lstsq(dictionary, data, **kwargs)
    if nonnegative:
        solution = np.clip(solution, 0, None)
    return SolverOutput(solution=solution)


register_solver_backend('nnls', 'naive', naive_nnls_backend)
custom_backend = LeastSquaresProblem(solver=NNLSSolver(backend='naive'), nonnegative=True, dictionary_scaling='unit_l2')
print('Custom backend:', np.round(custom_backend.solve(A, data).solution, 2))
