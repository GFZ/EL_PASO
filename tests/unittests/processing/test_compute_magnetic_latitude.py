# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timedelta, timezone

import el_paso as ep
import numpy as np
import pytest
from astropy import units as u
from irbem import Coords

_TIMES = [datetime(2017, 9, 8, tzinfo=timezone.utc) + timedelta(hours=5 * i) for i in range(4)]


def _geo_from_sm(pos_sm: np.ndarray) -> np.ndarray:
    return Coords().transform(_TIMES, pos_sm, ep.IRBEM_SYSAXIS_SM, ep.IRBEM_SYSAXIS_GEO)


@pytest.mark.standard
def test_compute_magnetic_latitude_recovers_sm_latitude() -> None:
    mlat_expected = np.array([-40.0, 0.0, 15.0, 70.0])
    mlt_angle = np.radians([0.0, 90.0, 200.0, 300.0])
    radius = np.array([2.0, 6.6, 4.0, 1.1])
    lat = np.radians(mlat_expected)
    pos_sm = radius[:, None] * np.column_stack(
        (np.cos(lat) * np.cos(mlt_angle), np.cos(lat) * np.sin(mlt_angle), np.sin(lat))
    )

    time_var = ep.Variable(data=np.array([t.timestamp() for t in _TIMES]), original_unit=ep.units.posixtime)
    xgeo_var = ep.Variable(data=_geo_from_sm(pos_sm), original_unit=ep.units.RE)

    mlat_var = ep.processing.compute_magnetic_latitude(time_var, xgeo_var)

    np.testing.assert_allclose(mlat_var.get_data(u.deg), mlat_expected, atol=1e-6)
    assert mlat_var.metadata.unit == u.deg


@pytest.mark.standard
def test_compute_magnetic_latitude_differs_from_geographic_latitude() -> None:
    """A point on the geographic equator is off the magnetic equator by up to the dipole tilt."""
    time_var = ep.Variable(data=np.array([t.timestamp() for t in _TIMES]), original_unit=ep.units.posixtime)
    # on the geographic equator, given in km to check the unit conversion
    xgeo_var = ep.Variable(data=np.tile([6.6 * 6371.2, 0.0, 0.0], (len(_TIMES), 1)), original_unit=u.km)

    mlat = ep.processing.compute_magnetic_latitude(time_var, xgeo_var).get_data(u.deg)

    assert np.all(np.abs(mlat) > 1)
    assert np.all(np.abs(mlat) < 12)
