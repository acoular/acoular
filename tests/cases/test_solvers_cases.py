# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""Reusable solver test cases."""

from acoular.solvers import FISTALassoSolver, LassoLarsSolver, SplitBregmanLassoSolver

from pytest_cases import parametrize


class Solvers:
    """Test cases that return configured solver instances."""

    @parametrize(
        ('solver_cls', 'backend_kwargs'),
        [
            (LassoLarsSolver, {}),
            (FISTALassoSolver, {}),
            # The PyLops default of 3 outer iterations is too few to converge at the zero threshold.
            (SplitBregmanLassoSolver, {'niter_outer': 30}),
        ],
        ids=['LassoLars', 'FISTA', 'SplitBregman'],
    )
    def case_lasso(self, solver_cls, backend_kwargs):
        return solver_cls(backend_kwargs=backend_kwargs)
