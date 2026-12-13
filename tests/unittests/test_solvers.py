# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""Tests for the problem/solver interface abstractions and scaling registry."""

import acoular as ac
from acoular.solvers import (
    BackendDispatchSolver,
    BaseProblem,
    FISTALassoSolver,
    L1RegularizedLeastSquaresProblem,
    LassoLarsBICSolver,
    LassoLarsSolver,
    LBFGSBSolver,
    LeastSquaresProblem,
    LeastSquaresSolver,
    NNLSSolver,
    OMPCVSolver,
    SolverOutput,
    SplitBregmanLassoSolver,
    available_problem_scalings,
    available_solver_backends,
    get_problem_scaling,
    get_solver_backend,
    register_problem_scaling,
    register_solver_backend,
    registered_solver_backends,
    solver_backend_info,
)

from tests.cases.test_solvers_cases import Solvers

import numpy as np
import pytest
from pytest_cases import parametrize_with_cases
from traits.api import Any, Bool, TraitError


class _EchoSolver(LeastSquaresSolver):
    """Record call args and return the data as the solution unless overridden.

    It can test data normalization and delegation, but not dictionary scaling,
    since it never inverts the dictionary.
    """

    last_call = Any()
    solution_override = Any()

    def solve(self, problem, dictionary, data):
        self.last_call = (problem, dictionary, data)
        solution = data if self.solution_override is None else self.solution_override
        return SolverOutput(solution=solution, info={'echoed': True})


class _LstsqSolver(LeastSquaresSolver):
    """Solves via ordinary least squares; used to test dictionary-scaling round-trips."""

    def solve(self, problem, dictionary, data):  # noqa: ARG002
        solution, *_ = np.linalg.lstsq(dictionary, data, rcond=None)
        return SolverOutput(solution=solution, info={})


# ---------------------------------------------------------------------------
# SolverOutput
# ---------------------------------------------------------------------------


def test_solver_output_holds_solution_and_info():
    output = SolverOutput(solution=np.array([1.0, 2.0]), info={'iterations': 3})
    np.testing.assert_allclose(output.solution, [1.0, 2.0])
    assert output.info == {'iterations': 3}


# ---------------------------------------------------------------------------
# SolverBase / digest
# ---------------------------------------------------------------------------


def test_solver_digest_changes_with_backend():
    solver = _EchoSolver()
    digest1 = solver.digest
    solver.backend = 'some_backend'
    assert solver.digest != digest1


def test_solver_digest_changes_with_backend_kwargs():
    solver = _EchoSolver()
    digest1 = solver.digest
    solver.backend_kwargs = {'max_iter': 10}
    assert solver.digest != digest1


# ---------------------------------------------------------------------------
# BaseProblem
# ---------------------------------------------------------------------------


def test_base_problem_raises_without_solver():
    problem = BaseProblem()
    with pytest.raises(ValueError, match='No solver attached'):
        problem.solve(np.zeros((2, 2)), np.zeros(2))


def test_base_problem_delegates():
    dictionary = np.array([[1.0, 2.0], [3.0, 4.0]])
    data = np.array([5.0, 6.0])
    solver = _EchoSolver()
    problem = BaseProblem(solver=solver)

    result = problem.solve(dictionary=dictionary, data=data)

    assert solver.last_call[0] is problem
    assert solver.last_call[1] is dictionary
    assert solver.last_call[2] is data
    assert result.solution is data
    assert result.info == {'echoed': True}


# ---------------------------------------------------------------------------
# LeastSquaresProblem
# ---------------------------------------------------------------------------


def test_least_squares_problem_normalizes_data_and_rescales_solution():
    dictionary = np.array([[1.0, 2.0], [3.0, 4.0]])
    data = np.array([-6.0, 3.0])
    solver = _EchoSolver()
    problem = LeastSquaresProblem(solver=solver)

    result = problem.solve(dictionary, data)

    np.testing.assert_array_equal(solver.last_call[2], [-1.0, 0.5])
    np.testing.assert_array_equal(result.solution, data)
    assert result.info == {'echoed': True}


def test_least_squares_problem_uses_unit_data_scale_for_zero_data():
    dictionary = np.eye(2)
    data = np.zeros(2)
    sentinel = np.array([3.0, -4.0])
    solver = _EchoSolver(solution_override=sentinel.copy())
    problem = LeastSquaresProblem(solver=solver)

    result = problem.solve(dictionary, data)

    np.testing.assert_array_equal(solver.last_call[2], [0.0, 0.0])
    np.testing.assert_array_equal(result.solution, sentinel)


def test_least_squares_problem_unit_l2_scaling_matches_unscaled_lstsq():
    dictionary = np.array([[1.0, 4.0], [3.0, 8.0], [2.0, 1.0]])  # non-uniform column norms
    data = np.array([5.0, 6.0, 1.0])
    solver = _LstsqSolver()
    problem = LeastSquaresProblem(solver=solver, dictionary_scaling='unit_l2')

    result = problem.solve(dictionary, data)

    expected, *_ = np.linalg.lstsq(dictionary, data, rcond=None)
    np.testing.assert_allclose(result.solution, expected)


def test_least_squares_problem_validates_scaling_name_immediately():
    problem = LeastSquaresProblem()
    with pytest.raises(ValueError):
        problem.dictionary_scaling = 'not_a_real_scaling'


@pytest.mark.parametrize('cls', [LeastSquaresProblem, L1RegularizedLeastSquaresProblem])
def test_least_squares_problem_rejects_unit_mult(cls):
    with pytest.raises(TraitError, match='unit_mult'):
        cls(unit_mult=2e9)


def test_least_squares_problem_digest_changes_with_dictionary_scaling():
    problem = LeastSquaresProblem()
    digest1 = problem.digest
    problem.dictionary_scaling = 'unit_l2'
    assert problem.digest != digest1


def test_least_squares_problem_rejects_bad_shapes():
    problem = LeastSquaresProblem(solver=_EchoSolver())
    with pytest.raises(ValueError):
        problem.solve(np.zeros(3), np.zeros(3))  # dictionary not 2D
    with pytest.raises(ValueError):
        problem.solve(np.zeros((3, 2)), np.zeros((3, 1)))  # data not 1D
    with pytest.raises(ValueError):
        problem.solve(np.zeros((3, 2)), np.zeros(4))  # mismatched rows


# ---------------------------------------------------------------------------
# L1RegularizedLeastSquaresProblem
# ---------------------------------------------------------------------------


def test_l1_problem_digest_changes_with_alpha():
    problem = L1RegularizedLeastSquaresProblem()
    digest1 = problem.digest
    problem.alpha = 0.5
    assert problem.digest != digest1


@pytest.mark.parametrize('nonnegative', [True, False], ids=['nonnegative-True', 'nonnegative-False'])
@parametrize_with_cases('solver', cases=Solvers, glob='lasso')
def test_l1_problem_alpha_threshold(solver, nonnegative):
    rng = np.random.default_rng(0)
    dictionary = rng.standard_normal((20, 8))
    x_true = np.zeros(8)
    x_true[[1, 5]] = [3.0, 1.5]
    data = dictionary @ x_true

    problem = L1RegularizedLeastSquaresProblem(solver=solver, alpha=1.0, nonnegative=nonnegative)

    if nonnegative and solver.backend == 'pylops':
        backend_name = 'FISTA' if isinstance(solver, FISTALassoSolver) else 'Split Bregman'
        with pytest.raises(ValueError, match=rf'PyLops {backend_name}.*nonnegative=True'):
            problem.solve(dictionary, data)
        return

    result = problem.solve(dictionary, data)
    np.testing.assert_allclose(result.solution, 0.0, atol=1e-6)

    problem.alpha = 0.99
    result = problem.solve(dictionary, data)
    assert np.max(np.abs(result.solution)) > 1e-6


def test_sklearn_lasso_lars_backend_enforces_nonnegative():
    problem = L1RegularizedLeastSquaresProblem(solver=LassoLarsSolver(), alpha=0.25, nonnegative=True)

    result = problem.solve(np.eye(2), np.array([2.0, -4.0]))

    assert result.solution[0] > 0.0
    assert result.solution[1] == 0.0


@pytest.mark.parametrize(
    ('criterion_kwargs', 'expected_coefficient'),
    [pytest.param({}, 0.0, id='default-bic'), pytest.param({'criterion': 'aic'}, 1.0, id='aic-override')],
)
def test_lasso_lars_bic_information_criterion(criterion_kwargs, expected_coefficient):
    data = np.zeros(20)
    data[:2] = [1.0, -1.0]
    solver = LassoLarsBICSolver(backend_kwargs={'noise_variance': 0.8, **criterion_kwargs})
    problem = L1RegularizedLeastSquaresProblem(solver=solver)

    result = problem.solve(data[:, np.newaxis], data)

    np.testing.assert_allclose(result.solution, [expected_coefficient])


@pytest.mark.parametrize('data_scale', [0.0, 2.0], ids=['zero-data', 'nonzero-data'])
def test_lasso_lars_bic_warns_only_for_configured_alpha(data_scale, recwarn):
    dictionary = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    data = data_scale * dictionary[:, 0]
    solver = LassoLarsBICSolver(backend_kwargs={'noise_variance': 1.0})
    problem = L1RegularizedLeastSquaresProblem(solver=solver, nonnegative=True)

    default_result = problem.solve(dictionary, data)
    assert not recwarn

    problem.alpha = 0.5
    with pytest.warns(
        UserWarning, match='alpha has no effect because the selected information criterion sets the penalty'
    ) as warning_records:
        configured_result = problem.solve(dictionary, data)

    assert 'https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LassoLarsIC.html' in str(
        warning_records[0].message
    )
    np.testing.assert_array_equal(configured_result.solution, default_result.solution)


def test_lasso_lars_bic_supports_problem_without_alpha(recwarn):
    solver = LassoLarsBICSolver(backend_kwargs={'noise_variance': 1.0})
    problem = LeastSquaresProblem(solver=solver)

    result = problem.solve(np.eye(2), np.zeros(2))

    assert not recwarn
    np.testing.assert_array_equal(result.solution, np.zeros(2))


def test_pylops_fista_lasso_backend_reports_native_diagnostics():
    pytest.importorskip('pylops')
    problem = L1RegularizedLeastSquaresProblem(solver=FISTALassoSolver(), alpha=0.25)

    result = problem.solve(np.eye(2), np.array([2.0, 1.0]))

    assert set(result.info) == {'niter', 'cost'}
    assert result.solution.shape == (2,)
    assert np.isfinite(result.solution).all()
    assert result.info['niter'] > 0
    assert result.info['cost'].shape == (result.info['niter'],)
    assert np.isfinite(result.info['cost']).all()


def test_pylops_split_bregman_lasso_backend_reports_native_diagnostics():
    pytest.importorskip('pylops')
    problem = L1RegularizedLeastSquaresProblem(solver=SplitBregmanLassoSolver(), alpha=0.25)

    result = problem.solve(np.eye(2), np.array([2.0, 1.0]))

    assert set(result.info) == {'itn_out', 'cost'}
    assert result.solution.shape == (2,)
    assert np.isfinite(result.solution).all()
    assert result.info['itn_out'] > 0
    assert result.info['cost'].shape == (result.info['itn_out'],)
    assert np.isfinite(result.info['cost']).all()


def test_lasso_dispatch_solver_passes_backend_inputs_only(monkeypatch):
    initial_guess = [0.1, 0.2]
    configured_kwargs = {'alpha': 0.125, 'niter': 7, 'x0': initial_guess}
    lasso_solver = FISTALassoSolver(backend_kwargs=configured_kwargs)
    lasso_problem = L1RegularizedLeastSquaresProblem(alpha=0.5, nonnegative=True)
    input_dictionary = np.eye(2)
    measurements = np.array([2.0, 1.0])
    expected = SolverOutput(solution=np.zeros(2), info={})

    def backend(dictionary, data, alpha, nonnegative, backend_kwargs):
        assert dictionary is input_dictionary
        assert data is measurements
        assert alpha == 0.5
        assert nonnegative is True
        assert backend_kwargs == configured_kwargs
        assert backend_kwargs['x0'] is initial_guess
        backend_kwargs.pop('alpha')
        return expected

    monkeypatch.setattr('acoular.solvers.solver.get_solver_backend', lambda *_: backend)

    result = lasso_solver.solve(lasso_problem, dictionary=input_dictionary, data=measurements)

    assert result is expected
    assert lasso_solver.backend_kwargs == configured_kwargs


@pytest.mark.parametrize(
    ('problem', 'expected'),
    [
        pytest.param(
            LeastSquaresProblem(solver=NNLSSolver(backend='scipy'), nonnegative=True, dictionary_scaling='unit_l2'),
            [3.0, 0.0, 1.0],
            id='scipy-nnls',
        ),
        pytest.param(
            L1RegularizedLeastSquaresProblem(
                solver=LassoLarsSolver(backend='sklearn'), alpha=0.25, nonnegative=True, dictionary_scaling='unit_l2'
            ),
            # With orthonormal columns after scaling, L1 shrinks the positive coefficients
            # by 0.25 * 6.0 before dividing by their column norms (2.0 and 4.0).
            [2.25, 0.0, 0.625],
            id='sklearn-lasso-lars',
        ),
    ],
)
@pytest.mark.parametrize('data_multiplier', [1e-12, 1.0, 1e12])
def test_least_squares_solution_scales_with_data_magnitude(problem, expected, data_multiplier):
    dictionary = np.diag([2.0, 8.0, 4.0])
    data = np.array([6.0, 0.0, 4.0])

    result = problem.solve(dictionary, data * data_multiplier)

    np.testing.assert_allclose(result.solution / data_multiplier, expected, rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# Scaling registry
# ---------------------------------------------------------------------------


def test_register_problem_scaling_decorator():
    @register_problem_scaling('test_decorator_scaling')
    def _scaling(array, axis=None):  # noqa: ARG001
        return array, 1.0

    assert 'test_decorator_scaling' in available_problem_scalings()
    assert get_problem_scaling('test_decorator_scaling') is _scaling


def test_register_problem_scaling_rejects_duplicate_name():
    def _scaling(array, axis=None):  # noqa: ARG001
        return array, 1.0

    register_problem_scaling('test_duplicate_scaling', _scaling)
    with pytest.raises(ValueError):
        register_problem_scaling('test_duplicate_scaling', _scaling)


def test_get_problem_scaling_unknown_name_raises():
    with pytest.raises(ValueError, match='not_registered_anywhere'):
        get_problem_scaling('not_registered_anywhere')


# ---------------------------------------------------------------------------
# Solver backend registry
# ---------------------------------------------------------------------------


def _dummy_backend(dictionary, data, nonnegative, backend_kwargs):  # noqa: ARG001
    return 'dummy result'


def test_register_solver_backend_and_lookup():
    register_solver_backend('test_family', 'test_backend', _dummy_backend, dependency=None)

    assert 'test_backend' in registered_solver_backends('test_family')
    assert get_solver_backend('test_family', 'test_backend') is _dummy_backend


def test_register_solver_backend_rejects_duplicate():
    register_solver_backend('test_family_dup', 'test_backend', _dummy_backend)
    with pytest.raises(ValueError):
        register_solver_backend('test_family_dup', 'test_backend', _dummy_backend)


def test_register_solver_backend_rejects_non_callable():
    with pytest.raises(TypeError):
        register_solver_backend('test_family_bad', 'test_backend', 'not_a_function')


def test_get_solver_backend_unknown_raises():
    with pytest.raises(ValueError, match='unknown_family'):
        get_solver_backend('unknown_family', 'unknown_backend')


def test_registered_vs_available_solver_backends():
    register_solver_backend(
        'test_family_avail', 'fake_backend', _dummy_backend, dependency='not_a_real_installed_package'
    )
    register_solver_backend('test_family_avail', 'real_backend', _dummy_backend, dependency=None)

    assert set(registered_solver_backends('test_family_avail')) == {'fake_backend', 'real_backend'}
    # fake_backend's dependency isn't importable, so it's registered but not available
    assert 'fake_backend' not in available_solver_backends('test_family_avail')
    assert 'real_backend' in available_solver_backends('test_family_avail')


def test_solver_backend_info_reports_dependency_and_availability():
    register_solver_backend('test_family_info', 'sklearn_like', _dummy_backend, dependency='sklearn')

    info = solver_backend_info('test_family_info', 'sklearn_like')

    assert info['dependency'] == 'sklearn'
    assert info['available'] is True


# ---------------------------------------------------------------------------
# Generic least-squares backend dispatch
# ---------------------------------------------------------------------------


def test_backend_dispatch_solver_forwards_inputs_and_copies_backend_kwargs():
    class _RegisteredBackendSolver(BackendDispatchSolver):
        _family = 'test_dispatch_inputs'

    nested_option = [1, 2]
    configured_kwargs = {'option': nested_option}
    input_dictionary = np.eye(2)
    measurements = np.array([2.0, -1.0])
    expected = SolverOutput(solution=measurements)

    def backend(dictionary, data, nonnegative, backend_kwargs):
        assert dictionary is input_dictionary
        assert data is measurements
        assert nonnegative is True
        assert backend_kwargs == configured_kwargs
        assert backend_kwargs.pop('option') is nested_option
        return expected

    register_solver_backend('test_dispatch_inputs', 'test_backend', backend)
    solver = _RegisteredBackendSolver(backend='test_backend', backend_kwargs=configured_kwargs)
    problem = LeastSquaresProblem(nonnegative=True)

    result = solver.solve(problem, dictionary=input_dictionary, data=measurements)

    assert result is expected
    assert solver.backend_kwargs == configured_kwargs


def test_backend_dispatch_solver_passes_none_without_nonnegative_flag():
    class _RegisteredBackendSolver(BackendDispatchSolver):
        _family = 'test_dispatch_no_flag'

    received = {}

    def backend(dictionary, data, nonnegative, backend_kwargs):  # noqa: ARG001
        received['nonnegative'] = nonnegative
        return SolverOutput(solution=data)

    register_solver_backend('test_dispatch_no_flag', 'test_backend', backend)
    problem = BaseProblem(solver=_RegisteredBackendSolver(backend='test_backend'))

    problem.solve(np.eye(2), np.array([2.0, -4.0]))

    assert received['nonnegative'] is None


def test_sklearn_nnls_backend_defaults_to_nonnegative_for_base_problem():
    problem = BaseProblem(solver=NNLSSolver(backend='sklearn', backend_kwargs={'fit_intercept': False}))

    result = problem.solve(np.eye(2), np.array([2.0, -4.0]))

    np.testing.assert_allclose(result.solution, [2.0, 0.0], atol=1e-8)


@pytest.mark.parametrize('backend_kwargs', [{}, {'fit_intercept': False}], ids=['default', 'explicit-false'])
def test_sklearn_nnls_backend_fits_through_origin(backend_kwargs):
    problem = LeastSquaresProblem(solver=NNLSSolver(backend='sklearn', backend_kwargs=backend_kwargs), nonnegative=True)
    dictionary = np.array([[1.0], [2.0]])
    data = np.array([1.0, 1.0])

    result = problem.solve(dictionary, data)

    np.testing.assert_allclose(result.solution, [0.6])


def test_sklearn_nnls_backend_rejects_fit_intercept_true():
    solver = NNLSSolver(backend='sklearn', backend_kwargs={'fit_intercept': True})
    problem = LeastSquaresProblem(solver=solver, nonnegative=True)

    with pytest.raises(ValueError, match=r'fit_intercept=True.*least-squares problem does not support an intercept'):
        problem.solve(np.array([[1.0], [2.0]]), np.array([1.0, 1.0]))


def test_scipy_nnls_backend_defaults_to_nonnegative_for_base_problem():
    problem = BaseProblem(solver=NNLSSolver(backend='scipy'))

    result = problem.solve(np.eye(2), np.array([2.0, -4.0]))

    np.testing.assert_array_equal(result.solution, [2.0, 0.0])
    assert result.info['rnorm'] == pytest.approx(4.0)


def test_sklearn_ompcv_backend_defaults_to_unconstrained_for_base_problem():
    solver = OMPCVSolver(backend_kwargs={'fit_intercept': False, 'cv': 2, 'max_iter': 2})
    problem = BaseProblem(solver=solver)
    dictionary = np.random.default_rng(0).normal(size=(20, 4))
    expected = np.array([2.0, -4.0, 0.0, 0.0])

    result = problem.solve(dictionary, dictionary @ expected)

    np.testing.assert_allclose(result.solution, expected)


def test_scipy_nnls_backend_rejects_nonnegative_false():
    problem = LeastSquaresProblem(solver=NNLSSolver(backend='scipy'), nonnegative=False)

    with pytest.raises(ValueError, match='nonnegative=False'):
        problem.solve(np.eye(2), np.array([2.0, -4.0]))


def test_sklearn_ompcv_backend_rejects_nonnegative_true():
    problem = LeastSquaresProblem(solver=OMPCVSolver(backend_kwargs={'cv': 2, 'max_iter': 1}), nonnegative=True)
    dictionary = np.random.default_rng(0).normal(size=(20, 4))

    with pytest.raises(ValueError, match='nonnegative=True'):
        problem.solve(dictionary, -4.0 * dictionary[:, 0])


@pytest.mark.parametrize(
    'solver',
    [NNLSSolver(backend='sklearn', backend_kwargs={'fit_intercept': False}), LBFGSBSolver(backend='scipy')],
    ids=['sklearn-nnls', 'scipy-lbfgsb'],
)
@pytest.mark.parametrize(('nonnegative', 'expected'), [(True, [2.0, 0.0]), (False, [2.0, -4.0])])
def test_least_squares_backends_honor_nonnegative(solver, nonnegative, expected):
    problem = LeastSquaresProblem(solver=solver, nonnegative=nonnegative)

    result = problem.solve(np.eye(2), np.array([2.0, -4.0]))

    np.testing.assert_allclose(result.solution, expected, atol=1e-8)


def test_sklearn_ompcv_backend_supports_nonnegative_false():
    solver = OMPCVSolver(backend_kwargs={'fit_intercept': False, 'cv': 2, 'max_iter': 1})
    problem = LeastSquaresProblem(solver=solver, nonnegative=False)
    dictionary = np.random.default_rng(0).normal(size=(20, 4))

    result = problem.solve(dictionary, -4.0 * dictionary[:, 0])

    np.testing.assert_allclose(result.solution, [-4.0, 0.0, 0.0, 0.0])


def test_scipy_lbfgsb_backend_custom_bounds_override_nonnegative():
    solver = LBFGSBSolver(backend_kwargs={'bounds': [(0.0, 0.25), (-0.5, 0.0)], 'x0': np.array([0.25, -0.5])})
    problem = LeastSquaresProblem(solver=solver, nonnegative=True)

    result = problem.solve(np.eye(2), np.array([2.0, -4.0]))

    np.testing.assert_array_equal(result.solution, [1.0, -2.0])
    assert set(result.info) == {'f', 'd'}
    assert result.info['f'] == pytest.approx(0.3125)
    assert {'grad', 'task', 'funcalls', 'nit', 'warnflag'} <= set(result.info['d'])
    assert result.info['d']['nit'] == 0
    assert result.info['d']['warnflag'] == 0


_SKLEARN_DICTIONARY = np.random.default_rng(0).normal(size=(20, 4))


@pytest.mark.parametrize(
    ('solver', 'problem', 'model_type'),
    [
        (
            NNLSSolver(backend='sklearn'),
            LeastSquaresProblem(nonnegative=True),
            'LinearRegression',
        ),
        (
            LassoLarsSolver(),
            L1RegularizedLeastSquaresProblem(alpha=0.1, nonnegative=True),
            'LassoLars',
        ),
        (
            LassoLarsBICSolver(),
            L1RegularizedLeastSquaresProblem(nonnegative=True),
            'LassoLarsIC',
        ),
        (
            OMPCVSolver(backend_kwargs={'cv': 2, 'max_iter': 2}),
            LeastSquaresProblem(nonnegative=False),
            'OrthogonalMatchingPursuitCV',
        ),
    ],
    ids=['nnls', 'lasso_lars', 'lasso_lars_ic', 'ompcv'],
)
def test_sklearn_backends_return_fitted_model(solver, problem, model_type):
    data = _SKLEARN_DICTIONARY @ np.array([2.0, 0.0, 1.0, 0.0])

    result = solver.solve(problem, _SKLEARN_DICTIONARY, data)

    assert set(result.info) == {'model'}
    model = result.info['model']
    assert type(model).__name__ == model_type
    assert result.solution is model.coef_


def test_scipy_nnls_backend_reports_scaled_residual_norm():
    problem = LeastSquaresProblem(solver=NNLSSolver(backend='scipy'), nonnegative=True)

    result = problem.solve(np.eye(2), np.array([2.0, -4.0]))

    np.testing.assert_array_equal(result.solution, [2.0, 0.0])
    assert result.info == {'rnorm': 1.0}


def test_nnls_solver_scipy_backend_raises_on_bad_kwarg():
    dictionary = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    data = np.array([2.0, 3.0, 5.0])
    # atol isn't accepted by this scipy version's nnls() (only maxiter is) —
    # a real example of backend_kwargs drifting across scipy versions
    solver = NNLSSolver(backend='scipy', backend_kwargs={'atol': 1e-12})
    problem = LeastSquaresProblem(solver=solver, nonnegative=True)
    with pytest.raises((TypeError, DeprecationWarning)):
        problem.solve(dictionary, data)


def test_nnls_solver_sklearn_backend_raises_on_bad_kwarg():
    dictionary = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    data = np.array([2.0, 3.0, 5.0])
    # normalize was a real LinearRegression parameter, removed in sklearn >= 1.2 —
    # the legacy _calc code even has a comment about this exact removal
    solver = NNLSSolver(backend='sklearn', backend_kwargs={'normalize': True})
    problem = LeastSquaresProblem(solver=solver, nonnegative=True)
    with pytest.raises(TypeError):
        problem.solve(dictionary, data)


# ---------------------------------------------------------------------------
# BeamformerCMF dispatch
# ---------------------------------------------------------------------------


def test_cmf_lasso_lars_bic_problem_uses_legacy_alpha():
    bf = ac.BeamformerCMF(method='LassoLarsBIC', alpha=0.5)

    problem = bf._get_problem_for_method()

    assert isinstance(problem.solver, LassoLarsBICSolver)
    assert problem.alpha == bf.alpha


def _small_cmf(method, **kwargs):
    mics = ac.MicGeom(pos_total=np.zeros((3, 2)))
    grid = ac.RectGrid(x_min=0, x_max=1, y_min=0, y_max=0, z=0.5, increment=1)
    steer = ac.SteeringVector(grid=grid, mics=mics)
    csm = np.array([[2 + 0j, 1 - 1j], [1 + 1j, 3 + 0j]])
    freq_data = ac.PowerSpectraImport(csm=csm[np.newaxis, :, :], frequencies=np.array([1000.0]))
    bf = ac.BeamformerCMF(freq_data=freq_data, steer=steer, r_diag=False, method=method, cached=False, **kwargs)
    return bf, csm


class _SpySolver(LeastSquaresSolver):
    called = Bool(False)

    def solve(self, problem, dictionary, data):  # noqa: ARG002
        self.called = True
        return SolverOutput(solution=np.zeros(dictionary.shape[1]), info={})


def test_calc_dispatches_through_problem_solve():
    spy = _SpySolver()
    bf, csm = _small_cmf('NNLS', problem=LeastSquaresProblem(solver=spy))

    bf.result[0]

    assert spy.called
