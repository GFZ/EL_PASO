# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timedelta, timezone

import el_paso as ep
import numpy as np
import pytest
from astropy import units as u
from el_paso import TimeBinMethod


@pytest.mark.minimal
@pytest.mark.standard
def test_mean() -> None:
    data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    result = TimeBinMethod.Mean(data)
    assert result == np.mean(data)


@pytest.mark.minimal
@pytest.mark.standard
def test_mean_drop_percent() -> None:
    data = np.array([10, 6.3, 3, 5.3, 6, 9, 7, 8, 2, 1, 5], dtype=np.float64)
    result = TimeBinMethod.Mean(data, drop_percent=10)
    assert result == np.mean(np.sort(data)[1:-1])


@pytest.mark.standard
@pytest.mark.parametrize(
    ("method", "expected"),
    [
        (TimeBinMethod.NanMean, [2.0, 20.0]),
        (TimeBinMethod.Median, [2.0, 20.0]),
        (TimeBinMethod.NanMedian, [2.0, 20.0]),
        (TimeBinMethod.NanMax, [3.0, 30.0]),
        (TimeBinMethod.NanMin, [1.0, 10.0]),
    ],
)
def test_statistics_ignore_nans_along_time_axis(method: TimeBinMethod, expected: list[float]) -> None:
    data = np.array([[1.0, 10.0], [np.nan, np.nan], [2.0, 20.0], [3.0, 30.0]])
    np.testing.assert_array_equal(method(data), expected)


@pytest.mark.standard
@pytest.mark.parametrize("method", [TimeBinMethod.NoBinning, TimeBinMethod.Repeat])
def test_methods_returning_data_unchanged(method: TimeBinMethod) -> None:
    data = np.array([3.0, 1.0, 2.0])
    np.testing.assert_array_equal(method(data), data)


@pytest.mark.standard
def test_merge_concatenates() -> None:
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(TimeBinMethod.Merge(data), [1.0, 2.0, 3.0, 4.0])


@pytest.mark.standard
def test_unique_numbers_and_strings() -> None:
    np.testing.assert_array_equal(TimeBinMethod.Unique(np.array([2, 1, 2])), [1, 2])
    np.testing.assert_array_equal(TimeBinMethod.Unique(np.array(["b", "a", "b"])), ["ab"])


@pytest.mark.standard
@pytest.mark.parametrize("method", [TimeBinMethod.Mean, TimeBinMethod.NanMedian, TimeBinMethod.NanMax])
def test_statistics_reject_non_numeric_data(method: TimeBinMethod) -> None:
    with pytest.raises(TypeError, match="only supported for numeric types"):
        method(np.array(["a", "b"]))


# ── bin_by_time ───────────────────────────────────────────────────────────────


def _time_variable(timestamps: list[float]) -> ep.Variable:
    return ep.Variable(original_unit=ep.units.posixtime, data=np.asarray(timestamps, dtype=np.float64))


_T0 = datetime(2020, 1, 1, tzinfo=timezone.utc)


@pytest.mark.minimal
@pytest.mark.standard
def test_bin_by_time_centered_bins() -> None:
    t0 = _T0.timestamp()
    # 60 s cadence, centred bins: the bin labelled t covers [t - 30 s, t + 30 s)
    time_var = _time_variable([t0 + 0, t0 + 10, t0 + 40, t0 + 70, t0 + 200])
    variables = {
        "Flux": ep.Variable(original_unit=u.dimensionless_unscaled, data=np.array([1.0, 3.0, 5.0, 7.0, 9.0])),
        "Energy": ep.Variable(original_unit=u.keV, data=np.array([100.0, 200.0])),
        "Untouched": ep.Variable(original_unit=u.dimensionless_unscaled, data=np.array([0.0])),
    }

    new_time = ep.processing.bin_by_time(
        time_var,
        variables,
        {"Flux": TimeBinMethod.Mean, "Energy": TimeBinMethod.Repeat},
        timedelta(minutes=1),
        start_time=_T0,
        end_time=_T0 + timedelta(minutes=4),
    )

    np.testing.assert_array_equal(new_time.get_data(ep.units.posixtime), t0 + np.array([0.0, 60.0, 120.0, 180.0]))
    # bins: [-30, 30) -> 1, 3; [30, 90) -> 5, 7; [90, 150) -> empty; [150, 210) -> 9
    np.testing.assert_array_equal(variables["Flux"].get_data(), [2.0, 6.0, np.nan, 9.0])
    assert variables["Flux"].metadata.original_cadence_seconds == pytest.approx(30.0)
    assert "Time binned with method Mean" in variables["Flux"].metadata.processing_notes

    np.testing.assert_array_equal(variables["Energy"].get_data(), [[100.0, 200.0]] * 4)
    assert variables["Energy"].metadata.original_cadence_seconds == 0

    np.testing.assert_array_equal(variables["Untouched"].get_data(), [0.0])


@pytest.mark.standard
def test_bin_by_time_skips_bins_without_finite_data() -> None:
    t0 = _T0.timestamp()
    time_var = _time_variable([t0, t0 + 60])
    variables = {"Flux": ep.Variable(original_unit=u.dimensionless_unscaled, data=np.array([np.nan, 4.0]))}

    ep.processing.bin_by_time(
        time_var, variables, {"Flux": TimeBinMethod.NanMax}, timedelta(minutes=1), end_time=_T0 + timedelta(minutes=2)
    )

    np.testing.assert_array_equal(variables["Flux"].get_data(), [np.nan, 4.0])


@pytest.mark.standard
def test_bin_by_time_uses_time_variable_range_by_default() -> None:
    t0 = _T0.timestamp()
    time_var = _time_variable([t0, t0 + 60, t0 + 120, t0 + 180])
    variables = {"Flux": ep.Variable(original_unit=u.dimensionless_unscaled, data=np.array([1.0, 2.0, 3.0, 4.0]))}

    new_time = ep.processing.bin_by_time(time_var, variables, {"Flux": TimeBinMethod.Mean}, timedelta(minutes=2))

    # the end time is exclusive: bins are labelled 0 and 120 s, covering [-60, 60) and [60, 180)
    np.testing.assert_allclose(new_time.get_data(ep.units.posixtime), [t0, t0 + 120])
    np.testing.assert_array_equal(variables["Flux"].get_data(), [1.0, 2.5])


@pytest.mark.standard
def test_bin_by_time_string_data() -> None:
    t0 = _T0.timestamp()
    time_var = _time_variable([t0, t0 + 60])
    variables = {"Mode": ep.Variable(original_unit=u.dimensionless_unscaled, data=np.array(["a", "c"]))}

    ep.processing.bin_by_time(
        time_var, variables, {"Mode": TimeBinMethod.Unique}, timedelta(minutes=1), end_time=_T0 + timedelta(minutes=3)
    )

    assert list(variables["Mode"].get_data()) == ["a", "c", ""]


@pytest.mark.standard
@pytest.mark.xfail(
    reason="binned strings are stored with the input's string width, so 'a' + 'b' joined by Unique is cut to 'a'",
    strict=True,
)
def test_bin_by_time_joined_strings_are_not_truncated() -> None:
    t0 = _T0.timestamp()
    time_var = _time_variable([t0, t0 + 10, t0 + 60])
    variables = {"Mode": ep.Variable(original_unit=u.dimensionless_unscaled, data=np.array(["a", "b", "c"]))}

    ep.processing.bin_by_time(
        time_var, variables, {"Mode": TimeBinMethod.Unique}, timedelta(minutes=1), end_time=_T0 + timedelta(minutes=2)
    )

    assert list(variables["Mode"].get_data()) == ["ab", "c"]


@pytest.mark.standard
def test_bin_by_time_keeps_source_files_on_new_time_variable() -> None:
    t0 = _T0.timestamp()
    time_var = _time_variable([t0, t0 + 60])
    time_var.metadata.source_files = ["a.cdf"]

    new_time = ep.processing.bin_by_time(time_var, {}, {}, timedelta(minutes=1), end_time=_T0 + timedelta(minutes=2))

    assert new_time.metadata.source_files == ["a.cdf"]
    assert "Created while time binning" in new_time.metadata.processing_notes


@pytest.mark.standard
def test_bin_by_time_rejects_size_mismatch() -> None:
    t0 = _T0.timestamp()
    time_var = _time_variable([t0, t0 + 60])
    variables = {"Flux": ep.Variable(original_unit=u.dimensionless_unscaled, data=np.array([1.0, 2.0, 3.0]))}

    with pytest.raises(ValueError, match="does not match length of time variable"):
        ep.processing.bin_by_time(time_var, variables, {"Flux": TimeBinMethod.Mean}, timedelta(minutes=1))


@pytest.mark.standard
@pytest.mark.parametrize(
    ("window_alignement", "expected"),
    [
        # 60 s bins labelled 0, 60 and 120 s; data at 10, 70 and 130 s
        ("center", [1.0, 2.0, 3.0]),  # [t - 30 s, t + 30 s)
        ("left", [1.0, 2.0, 3.0]),  # [t, t + 60 s): the label is the start of the window
        ("right", [np.nan, 1.0, 2.0]),  # [t - 60 s, t): the label is the end of the window
    ],
)
def test_bin_by_time_window_alignment(window_alignement: str, expected: list[float]) -> None:
    t0 = _T0.timestamp()
    time_var = _time_variable([t0 + 10, t0 + 70, t0 + 130])
    variables = {"Flux": ep.Variable(original_unit=u.dimensionless_unscaled, data=np.array([1.0, 2.0, 3.0]))}

    new_time = ep.processing.bin_by_time(
        time_var,
        variables,
        {"Flux": TimeBinMethod.Mean},
        timedelta(minutes=1),
        window_alignement=window_alignement,  # ty:ignore[invalid-argument-type]
        start_time=_T0,
        end_time=_T0 + timedelta(minutes=3),
    )

    np.testing.assert_array_equal(new_time.get_data(ep.units.posixtime) - t0, [0.0, 60.0, 120.0])
    np.testing.assert_array_equal(variables["Flux"].get_data(), expected)


@pytest.mark.standard
def test_bin_by_time_rejects_invalid_window_alignment() -> None:
    t0 = _T0.timestamp()
    time_var = _time_variable([t0, t0 + 60, t0 + 120])

    with pytest.raises(ValueError, match="invalid window_alignment"):
        ep.processing.bin_by_time(time_var, {}, {}, timedelta(minutes=1), window_alignement="middle")  # ty:ignore[invalid-argument-type]
