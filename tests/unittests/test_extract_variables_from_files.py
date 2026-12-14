# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

from bisect import bisect_right
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from el_paso.extract_variables_from_files import (
    ExtractionInfo,
    _construct_file_list,
    _extract_data_from_files,
    _extract_data_from_h5,
    _extract_data_from_netcdf,
    extract_variables_from_files,
)


@pytest.mark.minimal
@pytest.mark.standard
def test_construct_file_list_with_weekly_callable_cadence(tmp_path: Path) -> None:
    """A weekly callable file_cadence should walk forward via curr_time + 7 days."""
    start_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
    end_time = datetime(2023, 1, 22, tzinfo=timezone.utc)

    expected_dates = [
        datetime(2023, 1, 1, tzinfo=timezone.utc),
        datetime(2023, 1, 8, tzinfo=timezone.utc),
        datetime(2023, 1, 15, tzinfo=timezone.utc),
        datetime(2023, 1, 22, tzinfo=timezone.utc),
    ]
    for date in expected_dates:
        (tmp_path / f"ns41_{date.strftime('%Y%m%d')}_v1.10.ascii").touch()

    def weekly(time: datetime) -> datetime:
        return time + timedelta(days=7)

    file_path_template = tmp_path / r"ns41_YYYYMMDD_v1\.10\.ascii"

    file_paths, time_intervals = _construct_file_list(start_time, end_time, weekly, file_path_template)

    assert [path.name for path in file_paths] == [
        f"ns41_{date.strftime('%Y%m%d')}_v1.10.ascii" for date in expected_dates
    ]

    assert len(time_intervals) == len(expected_dates)
    for idx, date in enumerate(expected_dates):
        interval_start, interval_end = time_intervals[idx]
        assert interval_start == date
        if idx < len(expected_dates) - 1:
            assert interval_end == expected_dates[idx + 1] - timedelta(seconds=1)

    # The last chunk's next_time (2023-01-29) is beyond end_time, so it must clamp to end_time.
    last_start, last_end = time_intervals[-1]
    assert last_start == end_time
    assert last_end == end_time - timedelta(seconds=1)


@pytest.mark.minimal
@pytest.mark.standard
def test_construct_file_list_daily_includes_end_day_when_start_is_late_in_its_day(tmp_path: Path) -> None:
    """A start time later in its day than the end time must not drop the file of the end day.

    Recipes pad their time range, e.g. 2013-03-01 00:00 - 10 min to 2013-03-03 22:00 + 10 min. Stepping
    a full day from 23:50 would land on 2013-03-03 23:50, past the end time, and skip the 03-03 file.
    """
    start_time = datetime(2013, 2, 28, 23, 50, tzinfo=timezone.utc)
    end_time = datetime(2013, 3, 3, 22, 10, tzinfo=timezone.utc)

    expected_days = ["20130228", "20130301", "20130302", "20130303"]
    for day in expected_days:
        (tmp_path / f"rbspb_efw-l3_{day}_v04.cdf").touch()

    file_paths, time_intervals = _construct_file_list(
        start_time, end_time, "daily", tmp_path / "rbspb_efw-l3_YYYYMMDD_.{3}.cdf"
    )

    assert [path.name for path in file_paths] == [f"rbspb_efw-l3_{day}_v04.cdf" for day in expected_days]
    assert time_intervals[-1] == (
        datetime(2013, 3, 3, tzinfo=timezone.utc),
        datetime(2013, 3, 3, 23, 59, 59, tzinfo=timezone.utc),
    )


@pytest.mark.minimal
@pytest.mark.standard
def test_construct_file_list_with_two_digit_year_placeholder(tmp_path: Path) -> None:
    """The YY (2-digit year) placeholder should work end-to-end for the real ns41 naming convention."""
    start_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
    end_time = datetime(2023, 1, 15, tzinfo=timezone.utc)

    expected_dates = [
        datetime(2023, 1, 1, tzinfo=timezone.utc),
        datetime(2023, 1, 8, tzinfo=timezone.utc),
        datetime(2023, 1, 15, tzinfo=timezone.utc),
    ]
    for date in expected_dates:
        (tmp_path / f"ns41_{date.strftime('%y%m%d')}_v1.10.ascii").touch()

    def weekly(time: datetime) -> datetime:
        return time + timedelta(days=7)

    file_path_template = tmp_path / r"ns41_YYMMDD_v1\.10\.ascii"

    file_paths, time_intervals = _construct_file_list(start_time, end_time, weekly, file_path_template)

    assert [path.name for path in file_paths] == [
        f"ns41_{date.strftime('%y%m%d')}_v1.10.ascii" for date in expected_dates
    ]
    assert len(time_intervals) == len(expected_dates)


@pytest.mark.minimal
@pytest.mark.standard
def test_construct_file_list_with_irregular_gapped_cadence(tmp_path: Path) -> None:
    """A lookup-table-driven callable should skip over a gap and produce one spanning interval."""
    available_dates = [
        datetime(2023, 1, 1, tzinfo=timezone.utc),
        datetime(2023, 1, 8, tzinfo=timezone.utc),
        datetime(2023, 1, 15, tzinfo=timezone.utc),
        # 2023-01-22 deliberately skipped to simulate an instrument outage / gap.
        datetime(2023, 1, 29, tzinfo=timezone.utc),
        datetime(2023, 2, 5, tzinfo=timezone.utc),
    ]
    for date in available_dates:
        (tmp_path / f"ns41_{date.strftime('%Y%m%d')}_v1.10.ascii").touch()

    def irregular_cadence(curr_time: datetime) -> datetime:
        idx = bisect_right(available_dates, curr_time)
        if idx < len(available_dates):
            return available_dates[idx]
        return curr_time + timedelta(days=365)

    start_time = available_dates[0]
    end_time = available_dates[-1]

    file_path_template = tmp_path / r"ns41_YYYYMMDD_v1\.10\.ascii"

    file_paths, time_intervals = _construct_file_list(start_time, end_time, irregular_cadence, file_path_template)

    assert [path.name for path in file_paths] == [
        f"ns41_{date.strftime('%Y%m%d')}_v1.10.ascii" for date in available_dates
    ]
    assert len(time_intervals) == len(available_dates)

    # The interval starting 2023-01-15 must span across the missing 2023-01-22 date, all the
    # way to the next available file on 2023-01-29.
    gap_start, gap_end = time_intervals[2]
    assert gap_start == datetime(2023, 1, 15, tzinfo=timezone.utc)
    assert gap_end == datetime(2023, 1, 29, tzinfo=timezone.utc) - timedelta(seconds=1)


@pytest.mark.minimal
@pytest.mark.standard
def test_construct_file_list_with_callable_cadence_skips_missing_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A date with no file on disk should be skipped with a warning, not crash the loop."""
    start_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
    end_time = datetime(2023, 1, 15, tzinfo=timezone.utc)

    # Deliberately do not create a file for 2023-01-08.
    present_dates = [
        datetime(2023, 1, 1, tzinfo=timezone.utc),
        datetime(2023, 1, 15, tzinfo=timezone.utc),
    ]
    for date in present_dates:
        (tmp_path / f"ns41_{date.strftime('%Y%m%d')}_v1.10.ascii").touch()

    def weekly(time: datetime) -> datetime:
        return time + timedelta(days=7)

    file_path_template = tmp_path / r"ns41_YYYYMMDD_v1\.10\.ascii"

    with caplog.at_level("WARNING"):
        file_paths, time_intervals = _construct_file_list(start_time, end_time, weekly, file_path_template)

    assert [path.name for path in file_paths] == [
        f"ns41_{date.strftime('%Y%m%d')}_v1.10.ascii" for date in present_dates
    ]
    assert len(time_intervals) == len(present_dates)
    assert "No file found for 2023-01-08" in caplog.text


# ── extracting data from HDF5 and netCDF files ────────────────────────────────


def _write_h5(path: Path, datasets: dict[str, np.ndarray]) -> Path:
    import h5py  # noqa: PLC0415

    with h5py.File(path, "w") as file:
        for name, data in datasets.items():
            file[name] = data
    return path


_DAY_1 = datetime(2020, 1, 1, tzinfo=timezone.utc)


@pytest.mark.minimal
@pytest.mark.standard
def test_extract_variables_from_daily_h5_files(tmp_path: Path) -> None:
    _write_h5(
        tmp_path / "data_20200101.h5", {"FEDU": np.array([[1.0, 2.0], [3.0, 4.0]]), "Energy": np.array([1.0, 2.0])}
    )
    _write_h5(tmp_path / "data_20200102.h5", {"FEDU": np.array([[5.0, 6.0]]), "Energy": np.array([1.0, 2.0])})

    variables = extract_variables_from_files(
        start_time=_DAY_1,
        end_time=_DAY_1 + timedelta(days=1, hours=12),
        file_cadence="daily",
        data_path=tmp_path,
        file_name_stem="data_YYYYMMDD.h5",
        extraction_infos=[
            ExtractionInfo("FEDU", u.dimensionless_unscaled),
            ExtractionInfo("Energy", u.MeV, is_time_dependent=False, result_key="Energy_FEDU"),
        ],
    )

    np.testing.assert_array_equal(variables["FEDU"].get_data(), [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    np.testing.assert_array_equal(variables["Energy_FEDU"].get_data(u.MeV), [1.0, 2.0])
    assert variables["FEDU"].metadata.source_files == ["data_20200101.h5", "data_20200102.h5"]


@pytest.mark.standard
def test_non_time_dependent_nans_are_filled_from_next_file(tmp_path: Path) -> None:
    files = [
        _write_h5(tmp_path / "a.h5", {"Energy": np.array([1.0, np.nan, np.nan])}),
        _write_h5(tmp_path / "b.h5", {"Energy": np.array([9.0, 2.0, np.nan])}),
        _write_h5(tmp_path / "c.h5", {"Energy": np.array([9.0, 9.0, 3.0])}),
    ]
    infos = [ExtractionInfo("Energy", u.MeV, is_time_dependent=False)]

    data = _extract_data_from_files(files, infos, None, None, None)

    np.testing.assert_array_equal(data["Energy"], [1.0, 2.0, 3.0])


@pytest.mark.standard
def test_non_time_dependent_shape_mismatch_keeps_first_file(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    files = [
        _write_h5(tmp_path / "a.h5", {"Energy": np.array([1.0, np.nan])}),
        _write_h5(tmp_path / "b.h5", {"Energy": np.array([1.0, 2.0, 3.0])}),
    ]
    infos = [ExtractionInfo("Energy", u.MeV, is_time_dependent=False)]

    data = _extract_data_from_files(files, infos, None, None, None)

    np.testing.assert_array_equal(data["Energy"], [1.0, np.nan])
    assert "size missmatch" in caplog.text


@pytest.mark.standard
def test_np_dtype_is_applied(tmp_path: Path) -> None:
    files = [
        _write_h5(tmp_path / "a.h5", {"Counts": np.array([1.5, 2.5])}),
        _write_h5(tmp_path / "b.h5", {"Counts": np.array([3.5])}),
    ]
    infos = [ExtractionInfo("Counts", u.dimensionless_unscaled, np_dtype=np.int64)]

    data = _extract_data_from_files(files, infos, None, None, None)

    assert data["Counts"].dtype == np.int64
    np.testing.assert_array_equal(data["Counts"], [1, 2, 3])


@pytest.mark.standard
def test_np_dtype_is_applied_to_a_single_file(tmp_path: Path) -> None:
    files = [_write_h5(tmp_path / "a.h5", {"Counts": np.array([1.5, 2.5])})]
    infos = [ExtractionInfo("Counts", u.dimensionless_unscaled, np_dtype=np.int32)]

    data = _extract_data_from_files(files, infos, None, None, None)

    assert data["Counts"].dtype == np.int32
    np.testing.assert_array_equal(data["Counts"], [1, 2])


@pytest.mark.standard
def test_h5_missing_entry_is_skipped_with_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = _write_h5(tmp_path / "a.h5", {"FEDU": np.array([1.0])})
    infos = (ExtractionInfo("FEDU", u.dimensionless_unscaled), ExtractionInfo("Missing", u.dimensionless_unscaled))

    data = _extract_data_from_h5(str(path), infos)

    assert list(data) == ["FEDU"]
    assert "Missing was not found" in caplog.text


@pytest.mark.standard
def test_h5_groups_are_not_supported(tmp_path: Path) -> None:
    import h5py  # noqa: PLC0415

    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as file:
        file.create_group("FEDU")

    with pytest.raises(NotImplementedError, match="Groups"):
        _extract_data_from_h5(str(path), (ExtractionInfo("FEDU", u.dimensionless_unscaled),))


@pytest.mark.standard
def test_h5_named_datatype_is_rejected(tmp_path: Path) -> None:
    import h5py  # noqa: PLC0415

    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as file:
        file["FEDU"] = np.dtype("f8")  # stores a named datatype, not a dataset

    with pytest.raises(TypeError, match="invalid DataType"):
        _extract_data_from_h5(str(path), (ExtractionInfo("FEDU", u.dimensionless_unscaled),))


@pytest.mark.standard
def test_netcdf_masked_values(tmp_path: Path) -> None:
    import netCDF4  # noqa: PLC0415

    path = tmp_path / "a.nc"
    with netCDF4.Dataset(path, "w") as file:
        file.createDimension("time", 3)
        flux = file.createVariable("FEDU", "f8", ("time",), fill_value=-1.0)
        flux[:] = [1.0, -1.0, 3.0]
        counts = file.createVariable("Counts", "i4", ("time",), fill_value=-9)
        counts[:] = [1, -9, 3]

    infos = (ExtractionInfo("FEDU", u.dimensionless_unscaled), ExtractionInfo("Counts", u.dimensionless_unscaled))
    data = _extract_data_from_netcdf(str(path), infos)

    # masked floats become NaN, masked integers keep their stored value
    np.testing.assert_array_equal(data["FEDU"], [1.0, np.nan, 3.0])
    np.testing.assert_array_equal(data["Counts"], [1, -9, 3])


@pytest.mark.standard
def test_netcdf_missing_entry_is_skipped_with_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    import netCDF4  # noqa: PLC0415

    path = tmp_path / "a.nc"
    with netCDF4.Dataset(path, "w") as file:
        file.createDimension("time", 1)
        file.createVariable("FEDU", "f8", ("time",))[:] = [1.0]

    infos = (ExtractionInfo("FEDU", u.dimensionless_unscaled), ExtractionInfo("Missing", u.dimensionless_unscaled))
    data = _extract_data_from_netcdf(str(path), infos)

    assert list(data) == ["FEDU"]
    assert "Missing was not found" in caplog.text


@pytest.mark.standard
def test_netcdf_groups_are_not_supported(tmp_path: Path) -> None:
    import netCDF4  # noqa: PLC0415

    path = tmp_path / "a.nc"
    with netCDF4.Dataset(path, "w") as file:
        file.createGroup("sub")

    with pytest.raises(NotImplementedError, match="Groups"):
        _extract_data_from_netcdf(str(path), (ExtractionInfo("FEDU", u.dimensionless_unscaled),))


# ── dispatch by file suffix and argument checks ───────────────────────────────


@pytest.mark.standard
def test_custom_extractor_and_data_modifier_are_used(tmp_path: Path) -> None:
    path = tmp_path / "a.xyz"
    path.touch()
    calls: list[str] = []

    def extractor(file_path: str, infos: tuple[ExtractionInfo, ...]) -> dict:
        calls.append(file_path)
        return {info.name_or_column: np.array([1.0, 2.0]) for info in infos}

    def double(data: dict, _infos: tuple[ExtractionInfo, ...]) -> dict:
        return {key: value * 2 for key, value in data.items()}

    data = _extract_data_from_files(
        [path], [ExtractionInfo("FEDU", u.dimensionless_unscaled)], None, {".xyz": extractor}, double
    )

    assert calls == [str(path)]
    np.testing.assert_array_equal(data["FEDU"], [2.0, 4.0])


@pytest.mark.standard
@pytest.mark.parametrize(
    ("suffix", "error", "match"),
    [(".mat", NotImplementedError, "MATLAB"), (".xyz", ValueError, "Unsupported file extension")],
)
def test_unsupported_file_suffix(tmp_path: Path, suffix: str, error: type[Exception], match: str) -> None:
    path = tmp_path / f"a{suffix}"
    path.touch()
    with pytest.raises(error, match=match):
        _extract_data_from_files([path], [ExtractionInfo("FEDU", u.dimensionless_unscaled)], None, None, None)


@pytest.mark.standard
def test_extract_variables_rejects_start_after_end(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="start_time must be before end_time"):
        extract_variables_from_files(_DAY_1 + timedelta(days=1), _DAY_1, "daily", tmp_path, "data_YYYYMMDD.h5", [])


@pytest.mark.standard
def test_extract_variables_without_files_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No file found"):
        extract_variables_from_files(_DAY_1, _DAY_1, "daily", tmp_path, "data_YYYYMMDD.h5", [])


@pytest.mark.standard
def test_integer_column_needs_result_key(tmp_path: Path) -> None:
    (tmp_path / "data_20200101.csv").write_text("1.0,2.0\n3.0,4.0\n")

    with pytest.raises(ValueError, match="result_key"):
        extract_variables_from_files(
            _DAY_1,
            _DAY_1,
            "daily",
            tmp_path,
            "data_YYYYMMDD.csv",
            [ExtractionInfo(1, u.dimensionless_unscaled)],
            pd_read_csv_kwargs={"header": None},
        )
