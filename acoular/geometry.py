# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""
Implements explicit point-cloud geometry support for arrays and grids.

.. autosummary::
    :toctree: generated/

    Geometry
"""

# acoular imports
from .base import AcoularBase
from .grids import Sector

import numpy as np
from scipy.spatial.distance import cdist
from traits.api import (
    CArray,
    Int,
    List,
    Property,
    cached_property,
)


class Geometry(AcoularBase):
    """
    Provide an explicit, ordered set of 3D coordinates with optional exclusions.

    This class stores explicit 3D point coordinates in :attr:`pos_total` and exposes the active
    subset in :attr:`pos` after excluding indices listed in :attr:`excluded_points`. It supports
    whole-array coordinate replacement, sector selection via :meth:`subdomain`, and empty active
    geometries without inferring Cartesian grid structure.

    .. _units_note_geometry:
    .. admonition:: Unit of length

      The source code is agnostic to the unit of length. Coordinates are assumed to be in meters,
      consistent with :class:`~acoular.environments.Environment`.

    Notes
    -----
    - Indices in :attr:`excluded_points` always refer to columns of :attr:`pos_total`, independent
      of any other exclusions. Coincident coordinates remain distinct points.
    - Explicit coordinates always report a flat 1D :attr:`shape` of ``(size,)`` and do not infer
      Cartesian grid dimensions.
    - Small numerical values in :attr:`center` with magnitude below ``1e-16`` are set to zero.

    Examples
    --------
    Create a geometry from explicit 3D coordinates and exclude one point:

    >>> import acoular as ac
    >>> import numpy as np
    >>> points = np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    >>> geom = ac.Geometry(pos_total=points)
    >>> geom.size
    3
    >>> geom.shape
    (3,)
    >>> geom.excluded_points = [1]
    >>> geom.pos
    array([[0., 2.],
           [0., 1.],
           [0., 0.]])
    >>> geom.size
    2
    """

    #: Array of shape ``(3, N)`` containing the ``x, y, z`` coordinates of all points, including
    #: excluded ones. Defaults to an empty array of shape ``(3, 0)``. Replace the whole array to
    #: update coordinates and invalidate dependent properties.
    pos_total = CArray(dtype=float, shape=(3, None))

    #: List of column indices in :attr:`pos_total` to exclude from :attr:`pos`. Indices always
    #: refer to :attr:`pos_total` regardless of other exclusions. Default is ``[]``.
    excluded_points = List(Int)

    #: Array of shape ``(3, size)`` containing the ``x, y, z`` coordinates of all active points
    #: (excluding :attr:`excluded_points`) in their original order. (read-only)
    pos = Property(depends_on=['pos_total', 'excluded_points[]'])

    #: Number of active points in the geometry. (read-only)
    size = Property(depends_on=['pos'])

    #: Flat shape tuple ``(size,)`` of the active points. (read-only)
    shape = Property(depends_on=['pos'])

    #: Geometric center (arithmetic mean) of the active points, or ``None`` if :attr:`size` is 0.
    #: (read-only)
    center = Property(depends_on=['pos'])

    #: Maximum Euclidean distance between any two active points, or ``None`` if :attr:`size` is 0.
    #: (read-only)
    aperture = Property(depends_on=['pos'])

    #: A unique identifier for the geometry, based on its active positions. (read-only)
    digest = Property(fget=AcoularBase._get_digest, depends_on=['pos'])

    def _pos_total_default(self):
        return np.empty((3, 0), dtype=float)

    @cached_property
    def _get_pos(self):
        n_total = self.pos_total.shape[1]
        if n_total == 0:
            result = np.empty((3, 0), dtype=float)
        elif not self.excluded_points:
            result = self.pos_total.copy()
        else:
            excluded = set(self.excluded_points)
            active = [i for i in range(n_total) if i not in excluded]
            if not active:
                result = np.empty((3, 0), dtype=float)
            else:
                result = self.pos_total[:, np.asarray(active, dtype=np.intp)]
        result.setflags(write=False)
        return result

    @cached_property
    def _get_size(self):
        return int(self.pos.shape[1])

    @cached_property
    def _get_shape(self):
        return (self.size,)

    @cached_property
    def _get_center(self):
        if self.size == 0:
            return None
        center = np.mean(self.pos, axis=1)
        center[np.abs(center) < 1e-16] = 0.0
        center.setflags(write=False)
        return center

    @cached_property
    def _get_aperture(self):
        if self.size == 0:
            return None
        return float(cdist(self.pos.T, self.pos.T).max())

    def subdomain(self, sector):
        """
        Return flat indices into :attr:`pos` for points contained in a sector.

        Parameters
        ----------
        sector : :class:`~acoular.grids.Sector`
            Sector describing the subdomain to select.

        Returns
        -------
        :class:`tuple` of :class:`numpy.ndarray`
            A 1-tuple ``(indices,)`` of integer indices into :attr:`pos`. When the geometry has no
            active points, returns ``(np.empty(0, dtype=np.intp),)``.

        Raises
        ------
        TypeError
            If ``sector`` is not an instance of :class:`~acoular.grids.Sector`.

        Examples
        --------
        >>> import acoular as ac
        >>> import numpy as np
        >>> points = np.array([[-1.0, 0.2, 1.5], [0.0, 0.1, 0.0], [0.0, 0.0, 0.0]])
        >>> geom = ac.Geometry(pos_total=points)
        >>> sector = ac.RectSector(x_min=0.0, x_max=1.0, y_min=-0.5, y_max=0.5)
        >>> geom.subdomain(sector)
        (array([1]),)
        """
        if not isinstance(sector, Sector):
            msg = f'sector must be an instance of Sector, got {type(sector).__name__}.'
            raise TypeError(msg)
        if self.size == 0:
            return (np.empty(0, dtype=np.intp),)
        mask = np.asarray(sector.contains(self.pos), dtype=bool).reshape(self.shape)
        return np.where(mask)
