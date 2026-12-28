# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0


from typing import TYPE_CHECKING

import el_paso as ep
import numpy as np
import pytest
from astropy import units as u

if TYPE_CHECKING:
    from el_paso.processing.interpolate_in_time import InterpolationMethod


@pytest.mark.minimal
@pytest.mark.standard
def test_interpolate_max_gap_seconds():
    orig_times = np.asarray([0.0, 2.0, 10.0, 12.0])
    orig_data = np.asarray([0.0, 2.0, 10.0, 12.0])

    time_var = ep.Variable(data=orig_times, original_unit=ep.units.posixtime)
    var_test = ep.Variable(data=orig_data, original_unit=u.km)
    variables = {"var_test": var_test}

    target_times = np.asarray([1.0, 5.0, 11.0])
    target_time_var = ep.Variable(data=target_times, original_unit=ep.units.posixtime)

    interpolation_method_dict: dict[str, InterpolationMethod] = {"var_test": "linear"}

    ep.processing.interpolate_in_time(
        time_variable=time_var,
        variables=variables,
        interpolation_method_dict=interpolation_method_dict,
        target_time_variable=target_time_var,
        max_gap_seconds=4.0,
    )

    result_data = var_test.get_data()

    # 1.0 falls into a gap of 2.0 seconds (<= 4.0) -> Should interpolate perfectly
    assert np.isclose(result_data[0], 1.0)
    # 5.0 falls into a gap of 8.0 seconds (> 4.0)  -> Should mask out to NaN
    assert np.isnan(result_data[1])
    # 11.0 falls into a gap of 2.0 seconds (<= 4.0) -> Should interpolate perfectly
    assert np.isclose(result_data[2], 11.0)


@pytest.mark.minimal
@pytest.mark.standard
def test_interpolate_nan_gaps():
    orig_times = np.asarray([0.0, 1.0, 2.0, 3.0])
    orig_data = np.asarray([10.0, np.nan, 30.0, 40.0])

    time_var = ep.Variable(data=orig_times, original_unit=ep.units.posixtime)
    var_test = ep.Variable(data=orig_data, original_unit=u.km)
    variables = {"var_test": var_test}

    target_times = np.asarray([0.5, 1.5, 2.5])
    target_time_var = ep.Variable(data=target_times, original_unit=ep.units.posixtime)

    interpolation_method_dict: dict[str, InterpolationMethod] = {"var_test": "linear"}

    ep.processing.interpolate_in_time(
        time_variable=time_var,
        variables=variables,
        interpolation_method_dict=interpolation_method_dict,
        target_time_variable=target_time_var,
    )

    result_data = var_test.get_data()

    # 0.5 borders the NaN at 1.0 -> Should resolve to NaN
    assert np.isnan(result_data[0])
    # 1.5 borders the NaN at 1.0 -> Should resolve to NaN
    assert np.isnan(result_data[1])
    # 2.5 is bounded entirely by valid data points (2.0 and 3.0) -> Should interpolate to 35.0
    assert np.isclose(result_data[2], 35.0)


@pytest.mark.minimal
@pytest.mark.standard
def test_interpolate_exact_matches_are_protected():
    orig_times = np.asarray([0.0, 10.0, 20.0])
    orig_data = np.asarray([0.0, 100.0, np.nan])

    time_var = ep.Variable(data=orig_times, original_unit=ep.units.posixtime)
    var_test = ep.Variable(data=orig_data, original_unit=u.km)
    variables = {"var_test": var_test}

    target_times = np.asarray([10.0, 15.0, 20.0])
    target_time_var = ep.Variable(data=target_times, original_unit=ep.units.posixtime)

    interpolation_method_dict: dict[str, InterpolationMethod] = {"var_test": "linear"}

    ep.processing.interpolate_in_time(
        time_variable=time_var,
        variables=variables,
        interpolation_method_dict=interpolation_method_dict,
        target_time_variable=target_time_var,
        max_gap_seconds=5.0,
    )

    result_data = var_test.get_data()

    # 10.0 matches an original exact measurement. Despite max_gap_seconds=5.0, it should be protected.
    assert np.isclose(result_data[0], 100.0)
    # 15.0 is whithin the large gap -> should be NaN
    assert np.isnan(result_data[1])
    # 20.0 matches an exact NaN measurement -> Should remain NaN
    assert np.isnan(result_data[2])


def _time_var(timestamps: list[float]) -> ep.Variable:
    return ep.Variable(data=np.asarray(timestamps, dtype=np.float64), original_unit=ep.units.posixtime)


@pytest.mark.standard
def test_interpolate_requires_a_target() -> None:
    variables = {"x": ep.Variable(data=np.arange(3.0), original_unit=u.km)}

    with pytest.raises(ValueError, match="Either target_cadence or target_time_variable"):
        ep.processing.interpolate_in_time(_time_var([0.0, 1.0, 2.0]), variables, {"x": "linear"})


@pytest.mark.standard
def test_interpolate_onto_a_cadence_grid() -> None:
    """Without a target time variable, the axis runs from the first to the last time (exclusive) at the cadence."""
    from datetime import timedelta  # noqa: PLC0415

    time_var = _time_var([0.0, 10.0, 20.0, 30.0])
    time_var.metadata.source_files = ["a.cdf"]
    x = ep.Variable(data=np.array([0.0, 10.0, 20.0, 30.0]), original_unit=u.km)
    untouched = ep.Variable(data=np.array([1.0, 2.0, 3.0, 4.0]), original_unit=u.km)
    variables = {"x": x, "untouched": untouched}

    new_time = ep.processing.interpolate_in_time(
        time_var, variables, {"x": "linear"}, target_cadence=timedelta(seconds=5)
    )

    np.testing.assert_allclose(new_time.get_data(ep.units.posixtime), [0.0, 5.0, 10.0, 15.0, 20.0, 25.0])
    np.testing.assert_allclose(x.get_data(), [0.0, 5.0, 10.0, 15.0, 20.0, 25.0])
    np.testing.assert_array_equal(untouched.get_data(), [1.0, 2.0, 3.0, 4.0])  # not in the method dict
    assert new_time.metadata.source_files == ["a.cdf"]
    assert x.metadata.original_cadence_seconds == 10.0


@pytest.mark.standard
def test_interpolate_cadence_grid_with_explicit_start_and_end() -> None:
    from datetime import datetime, timedelta, timezone  # noqa: PLC0415

    x = ep.Variable(data=np.array([0.0, 100.0]), original_unit=u.km)

    new_time = ep.processing.interpolate_in_time(
        _time_var([0.0, 100.0]),
        {"x": x},
        {"x": "linear"},
        target_cadence=timedelta(seconds=20),
        start_time=datetime.fromtimestamp(20, tz=timezone.utc),
        end_time=datetime.fromtimestamp(80, tz=timezone.utc),
    )

    np.testing.assert_allclose(new_time.get_data(ep.units.posixtime), [20.0, 40.0, 60.0])
    np.testing.assert_allclose(x.get_data(), [20.0, 40.0, 60.0])


@pytest.mark.standard
def test_interpolate_rejects_mismatched_and_non_numeric_variables() -> None:
    target = _time_var([0.5])

    with pytest.raises(ValueError, match="size of dimension 0"):
        ep.processing.interpolate_in_time(
            _time_var([0.0, 1.0]),
            {"x": ep.Variable(data=np.arange(3.0), original_unit=u.km)},
            {"x": "linear"},
            target_time_variable=target,
        )

    with pytest.raises(TypeError, match="only supported for numeric types"):
        ep.processing.interpolate_in_time(
            _time_var([0.0, 1.0]),
            {"label": ep.Variable(data=np.array(["a", "b"]), original_unit=u.dimensionless_unscaled)},
            {"label": "nearest"},
            target_time_variable=target,
        )


@pytest.mark.standard
def test_interpolate_multidimensional_data_with_nan_rows() -> None:
    """A time step with a NaN in any column is dropped, and targets next to it stay NaN."""
    x = ep.Variable(
        data=np.array([[0.0, 0.0], [1.0, np.nan], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]]), original_unit=u.km
    )

    ep.processing.interpolate_in_time(
        _time_var([0.0, 1.0, 2.0, 3.0, 4.0]), {"x": x}, {"x": "linear"}, target_time_variable=_time_var([0.5, 3.5])
    )

    result = x.get_data()
    assert np.all(np.isnan(result[0]))
    np.testing.assert_allclose(result[1], [3.5, 35.0])


@pytest.mark.standard
def test_interpolate_all_nan_variable() -> None:
    x = ep.Variable(data=np.full((3, 2), np.nan), original_unit=u.km)

    ep.processing.interpolate_in_time(
        _time_var([0.0, 1.0, 2.0]), {"x": x}, {"x": "linear"}, target_time_variable=_time_var([0.5, 1.5, 3.0, 4.0])
    )

    assert x.get_data().shape == (4, 2)
    assert np.all(np.isnan(x.get_data()))
