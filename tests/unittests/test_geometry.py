# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""Tests for the Geometry class."""

import pickle

import acoular as ac

import numpy as np
import pytest
from traits.trait_errors import TraitError


def _sample_points():
    """Return a non-Cartesian set of 5 explicit 3D coordinates."""
    return np.array(
        [
            [-1.0, 0.0, 0.25, 1.0, 2.0],
            [0.0, 0.5, -0.25, 0.5, 0.0],
            [0.0, 0.1, 0.2, 0.3, 0.4],
        ],
        dtype=float,
    )


def test_default_empty_geometry():
    """Default Geometry has zero active points and shape (3, 0)."""
    geom = ac.Geometry()
    assert geom.pos_total.shape == (3, 0)
    assert geom.pos_total.dtype == float
    assert geom.pos.shape == (3, 0)
    assert geom.pos.dtype == float
    assert geom.size == 0
    assert geom.shape == (0,)
    assert geom.center is None
    assert geom.aperture is None
    assert isinstance(geom.digest, str)
    assert geom.digest != ''

    # Distinct instances must not share the same default pos_total buffer.
    other = ac.Geometry()
    assert geom.pos_total is not other.pos_total


def test_explicit_coordinates_and_flat_shape():
    """Explicit coordinates preserve column order and never infer Cartesian shape."""
    # Even when coordinates form a regular 2x2 Cartesian grid, shape stays flat (4,).
    cartesian_like = np.array(
        [
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    geom = ac.Geometry(pos_total=cartesian_like)
    np.testing.assert_array_equal(geom.pos_total, cartesian_like)
    np.testing.assert_array_equal(geom.pos, cartesian_like)
    assert geom.size == 4
    assert geom.shape == (4,)
    np.testing.assert_allclose(geom.center, [0.5, 0.5, 0.0])
    assert np.isclose(geom.aperture, np.sqrt(2.0))

    # Returned pos and center arrays are read-only so cached values cannot drift from pos_total.
    with pytest.raises(ValueError, match='read-only'):
        geom.pos[0, 0] = 999.0
    with pytest.raises(ValueError, match='read-only'):
        geom.center[0] = 999.0
    assert geom.pos_total[0, 0] == 0.0
    assert geom.pos[0, 0] == 0.0
    np.testing.assert_allclose(geom.center, [0.5, 0.5, 0.0])


def test_origin_point_center_and_aperture():
    """A single active point at the origin has valid center and zero aperture."""
    geom = ac.Geometry(pos_total=np.zeros((3, 1)))
    assert geom.size == 1
    assert geom.shape == (1,)
    np.testing.assert_array_equal(geom.center, np.zeros(3))
    assert geom.aperture == 0.0


@pytest.mark.parametrize(
    'bad_pos',
    [
        np.zeros((2, 3)),
        np.zeros((4, 2)),
        np.zeros((3,)),
        np.zeros((3, 2, 1)),
    ],
)
def test_invalid_pos_total_shape_raises(bad_pos):
    """Non-(3, N) coordinate arrays are rejected."""
    with pytest.raises(TraitError):
        ac.Geometry(pos_total=bad_pos)


def test_excluded_points_index_pos_total_and_preserve_order():
    """excluded_points always indexes pos_total independently of other exclusions."""
    pts = _sample_points()
    geom = ac.Geometry(pos_total=pts, excluded_points=[3, 1, 3])
    np.testing.assert_array_equal(geom.pos_total, pts)
    np.testing.assert_array_equal(geom.pos, pts[:, [0, 2, 4]])
    assert geom.size == 3
    assert geom.shape == (3,)

    # Appending another index excludes that column of pos_total, not of pos.
    geom.excluded_points.append(4)
    np.testing.assert_array_equal(geom.pos, pts[:, [0, 2]])
    assert geom.size == 2
    assert geom.shape == (2,)

    # Removing an exclusion restores the point in its original column order.
    geom.excluded_points.remove(1)
    np.testing.assert_array_equal(geom.pos, pts[:, [0, 1, 2]])
    assert geom.size == 3


def test_coincident_points_retain_separate_identities():
    """Coincident columns remain distinct under exclusions and sector selection."""
    pts = np.array(
        [
            [0.5, 0.5, 2.0, 0.5],
            [0.5, 0.5, 0.0, 0.5],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    geom = ac.Geometry(pos_total=pts)
    assert geom.size == 4

    # Exclude only column 0; columns 1 and 3 stay active with identical coordinates.
    geom.excluded_points = [0]
    assert geom.size == 3
    np.testing.assert_array_equal(geom.pos, pts[:, [1, 2, 3]])

    sector = ac.RectSector(x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0, default_nearest=False)
    (indices,) = geom.subdomain(sector)
    np.testing.assert_array_equal(indices, np.array([0, 2]))

    # Excluding column 3 leaves column 1 active.
    geom.excluded_points = [0, 3]
    assert geom.size == 2
    np.testing.assert_array_equal(geom.pos, pts[:, [1, 2]])
    (indices_after,) = geom.subdomain(sector)
    np.testing.assert_array_equal(indices_after, np.array([0]))


def test_all_points_excluded_yields_zero_active():
    """Excluding every point yields pos shape (3, 0) and size 0."""
    pts = _sample_points()
    geom = ac.Geometry(pos_total=pts, excluded_points=[0, 1, 2, 3, 4])
    assert geom.pos.shape == (3, 0)
    assert geom.pos.dtype == float
    assert geom.size == 0
    assert geom.shape == (0,)
    assert geom.center is None
    assert geom.aperture is None

    # Restoring points recomputes all dependent properties cleanly.
    geom.excluded_points = [0, 1, 2, 3]
    assert geom.size == 1
    assert geom.shape == (1,)
    np.testing.assert_allclose(geom.pos, pts[:, [4]])
    np.testing.assert_allclose(geom.center, pts[:, 4])
    assert geom.aperture == 0.0


def test_whole_array_replacement_and_exclusion_invalidate_dependents():
    """Replacing pos_total or updating excluded_points invalidates all dependent properties."""
    pts1 = np.array(
        [
            [0.0, 2.0, 4.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    geom = ac.Geometry(pos_total=pts1)
    d1 = geom.digest
    c1 = geom.center.copy()
    a1 = geom.aperture
    assert geom.size == 3
    assert geom.shape == (3,)
    np.testing.assert_allclose(c1, [2.0, 0.0, 0.0])
    assert np.isclose(a1, 4.0)

    # Whole-array replacement with the same shape but different coordinates.
    pts2 = np.array(
        [
            [0.0, 3.0, 6.0],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    geom.pos_total = pts2
    d2 = geom.digest
    assert d2 != d1
    np.testing.assert_array_equal(geom.pos, pts2)
    np.testing.assert_allclose(geom.center, [3.0, 1.0, 0.0])
    assert np.isclose(geom.aperture, 6.0)

    # Exclusion list reassignment invalidates cached properties.
    geom.excluded_points = [2]
    d3 = geom.digest
    assert d3 != d2
    assert geom.size == 2
    assert geom.shape == (2,)
    np.testing.assert_allclose(geom.center, [1.5, 1.0, 0.0])
    assert np.isclose(geom.aperture, 3.0)

    # In-place mutation of excluded_points invalidates cached properties.
    geom.excluded_points.append(0)
    d4 = geom.digest
    assert d4 != d3
    assert geom.size == 1
    assert geom.shape == (1,)
    np.testing.assert_allclose(geom.center, [3.0, 1.0, 0.0])
    assert geom.aperture == 0.0

    # Whole-array replacement with empty (3, 0) array.
    geom.pos_total = np.empty((3, 0), dtype=float)
    d5 = geom.digest
    assert d5 != d4
    assert geom.size == 0
    assert geom.shape == (0,)
    assert geom.pos.shape == (3, 0)
    assert geom.center is None
    assert geom.aperture is None


def test_subdomain_returns_flat_indices_into_pos():
    """subdomain(sector) returns a 1-tuple of flat indices into active pos."""
    pts = _sample_points()
    geom = ac.Geometry(pos_total=pts, excluded_points=[0])
    # Active points are columns [1, 2, 3, 4]: x = [0.0, 0.25, 1.0, 2.0]
    rect = ac.RectSector(x_min=-0.1, x_max=0.5, y_min=-0.5, y_max=0.6, default_nearest=False)
    sub = geom.subdomain(rect)
    assert isinstance(sub, tuple)
    assert len(sub) == 1
    np.testing.assert_array_equal(sub[0], np.array([0, 1]))
    np.testing.assert_array_equal(geom.pos[:, sub[0]], pts[:, [1, 2]])

    # 3D sector filtering on z.
    rect3d = ac.RectSector3D(
        x_min=-0.1,
        x_max=1.5,
        y_min=-0.5,
        y_max=0.6,
        z_min=0.15,
        z_max=0.35,
        default_nearest=False,
    )
    np.testing.assert_array_equal(geom.subdomain(rect3d)[0], np.array([1, 2]))

    # Circular sector.
    circ = ac.CircSector(x=0.0, y=0.5, r=0.1, default_nearest=False)
    np.testing.assert_array_equal(geom.subdomain(circ)[0], np.array([0]))

    # Base Sector includes all active points.
    np.testing.assert_array_equal(geom.subdomain(ac.Sector())[0], np.array([0, 1, 2, 3]))

    # MultiSector combines multiple sectors.
    multi = ac.MultiSector(
        sectors=[
            ac.CircSector(x=0.0, y=0.5, r=0.1, default_nearest=False),
            ac.CircSector(x=2.0, y=0.0, r=0.1, default_nearest=False),
        ]
    )
    np.testing.assert_array_equal(geom.subdomain(multi)[0], np.array([0, 3]))

    # Empty sector with default_nearest=True returns the nearest active point index.
    far_sector = ac.RectSector(x_min=10.0, x_max=11.0, y_min=0.0, y_max=1.0, default_nearest=True)
    np.testing.assert_array_equal(geom.subdomain(far_sector)[0], np.array([3]))

    # Non-Sector argument raises TypeError.
    with pytest.raises(TypeError, match='Sector'):
        geom.subdomain('not-a-sector')


@pytest.mark.parametrize(
    'sector',
    [
        ac.Sector(),
        ac.RectSector(x_min=-1.0, x_max=1.0, y_min=-1.0, y_max=1.0, default_nearest=True),
        ac.RectSector3D(x_min=-1.0, x_max=1.0, y_min=-1.0, y_max=1.0, z_min=-1.0, z_max=1.0, default_nearest=True),
        ac.CircSector(x=0.0, y=0.0, r=1.0, default_nearest=True),
        ac.PolySector(edges=[0.0, 0.0, 1.0, 0.0, 0.0, 1.0], default_nearest=True),
        ac.ConvexSector(edges=[0.0, 0.0, 1.0, 0.0, 0.0, 1.0], default_nearest=True),
        ac.MultiSector(sectors=[ac.RectSector(x_min=-1.0, x_max=1.0, y_min=-1.0, y_max=1.0, default_nearest=True)]),
    ],
)
def test_subdomain_on_empty_geometry_never_crashes(sector):
    """subdomain(sector) on zero-active geometry returns empty integer index tuple."""
    empty_default = ac.Geometry()
    all_excluded = ac.Geometry(pos_total=_sample_points(), excluded_points=[0, 1, 2, 3, 4])

    for geom in (empty_default, all_excluded):
        sub = geom.subdomain(sector)
        assert isinstance(sub, tuple)
        assert len(sub) == 1
        assert sub[0].shape == (0,)
        assert np.issubdtype(sub[0].dtype, np.integer)
        assert geom.pos[:, sub[0]].shape == (3, 0)


def test_geometry_pickle_roundtrip():
    """Geometry pickles and restores pos_total, excluded_points, pos, and digest."""
    geom = ac.Geometry(pos_total=_sample_points(), excluded_points=[1, 3])
    restored = pickle.loads(pickle.dumps(geom))
    assert isinstance(restored, ac.Geometry)
    np.testing.assert_array_equal(restored.pos_total, geom.pos_total)
    assert restored.excluded_points == geom.excluded_points
    np.testing.assert_array_equal(restored.pos, geom.pos)
    assert restored.size == geom.size
    assert restored.shape == geom.shape
    assert restored.digest == geom.digest
