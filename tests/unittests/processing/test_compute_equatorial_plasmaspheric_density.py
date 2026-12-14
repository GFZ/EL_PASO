# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

import astropy.units as u
import el_paso as ep
import numpy as np
import pytest
from el_paso.processing import compute_equatorial_plasmaspheric_density


def _positions(radii: list[float]) -> ep.Variable:
    data = np.array([[r, 0.0, 0.0] for r in radii])
    return ep.Variable(original_unit=ep.units.RE, data=data)


@pytest.mark.minimal
@pytest.mark.standard
def test_denton_average_uses_alpha_by_plasmasphere_criterion() -> None:
    # r_local = 2, r_eq = 4: the plasmasphere threshold is 10 * (6.6 / 4)**4 ~= 74.1 cm^-3.
    density = ep.Variable(original_unit=u.cm ** (-3), data=np.array([1000.0, 10.0]))
    xgeo_local = _positions([2.0, 2.0])
    xgeo_eq = _positions([4.0, 4.0])

    result = compute_equatorial_plasmaspheric_density(density, xgeo_local, xgeo_eq)

    # n_eq = n_local / (r_eq / r_local)**alpha, with alpha = 2.5 inside and 0.5 outside the plasmasphere
    np.testing.assert_allclose(result.get_data(u.cm ** (-3)), [1000.0 / 2**2.5, 10.0 / 2**0.5])


@pytest.mark.standard
def test_density_at_threshold_counts_as_inside_plasmasphere() -> None:
    threshold = 10 * (6.6 / 4.0) ** 4
    density = ep.Variable(original_unit=u.cm ** (-3), data=np.array([threshold]))

    result = compute_equatorial_plasmaspheric_density(density, _positions([2.0]), _positions([4.0]))

    np.testing.assert_allclose(result.get_data(u.cm ** (-3)), [threshold / 2**2.5])


@pytest.mark.standard
def test_input_units_are_converted() -> None:
    # 1e9 m^-3 = 1000 cm^-3; positions in km instead of Earth radii.
    density = ep.Variable(original_unit=u.m ** (-3), data=np.array([1e9]))
    re_km = (1 * ep.units.RE).to_value(u.km)
    xgeo_local = ep.Variable(original_unit=u.km, data=np.array([[0.0, 2.0 * re_km, 0.0]]))
    xgeo_eq = ep.Variable(original_unit=u.km, data=np.array([[0.0, 0.0, 4.0 * re_km]]))

    result = compute_equatorial_plasmaspheric_density(density, xgeo_local, xgeo_eq)

    assert result.metadata.unit == u.cm ** (-3)
    np.testing.assert_allclose(result.get_data(u.cm ** (-3)), [1000.0 / 2**2.5])


@pytest.mark.standard
def test_equal_radii_leave_density_unchanged() -> None:
    density = ep.Variable(original_unit=u.cm ** (-3), data=np.array([5.0, 500.0]))

    result = compute_equatorial_plasmaspheric_density(density, _positions([3.0, 5.0]), _positions([3.0, 5.0]))

    np.testing.assert_allclose(result.get_data(u.cm ** (-3)), [5.0, 500.0])


@pytest.mark.standard
def test_source_files_and_processing_note_are_set() -> None:
    density = ep.Variable(
        original_unit=u.cm ** (-3),
        data=np.array([100.0]),
        source_files=["density_file.cdf"],
    )

    result = compute_equatorial_plasmaspheric_density(density, _positions([2.0]), _positions([4.0]))

    assert result.metadata.source_files == ["density_file.cdf"]
    assert "Denton average" in result.metadata.processing_notes
