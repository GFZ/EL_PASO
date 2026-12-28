# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

import el_paso as ep
import numpy as np
import pytest
from astropy import units as u


@pytest.mark.standard
def test_map_to_dipole_equator_inverts_the_dipole_field_strength() -> None:
    mlat = np.array([0.0, 10.0, -30.0, 45.0, 60.0])
    b_eq = 100.0
    lat = np.radians(mlat)
    b_local = b_eq * np.sqrt(1 + 3 * np.sin(lat) ** 2) / np.cos(lat) ** 6

    b_var = ep.Variable(data=b_local, original_unit=u.nT)
    b_var.metadata.description = "Local field strength."
    mlat_var = ep.Variable(data=mlat, original_unit=u.deg)

    mapped = ep.processing.map_to_dipole_equator(b_var, mlat_var)

    np.testing.assert_allclose(mapped.get_data(u.nT), b_eq)
    assert mapped.metadata.unit == u.nT
    assert mapped.metadata.description == "Local field strength."


@pytest.mark.standard
def test_map_to_dipole_equator_keeps_the_input_unit_and_converts_the_latitude() -> None:
    """The quantity keeps its unit (here a gyrofrequency in kHz) and the latitude may be given in radians."""
    frequency = ep.Variable(data=np.array([10.0, 10.0]), original_unit=u.kHz)
    mlat_var = ep.Variable(data=np.radians([0.0, 60.0]), original_unit=u.rad)

    mapped = ep.processing.map_to_dipole_equator(frequency, mlat_var)

    expected_factor_60 = 0.5**6 / np.sqrt(1 + 3 * 0.75)
    np.testing.assert_allclose(mapped.get_data(u.kHz), [10.0, 10.0 * expected_factor_60])
    assert mapped.metadata.unit == u.kHz
