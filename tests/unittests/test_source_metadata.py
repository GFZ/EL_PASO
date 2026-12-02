# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import el_paso as ep
import numpy as np
import pytest
from astropy import units as u
from el_paso.dataset.utils import python2matlab
from el_paso.extract_variables_from_files import ExtractionInfo, GlobalAttributeInfo, extract_variables_from_files
from el_paso.source_metadata import (
    Header,
    as_str_list,
    collapse_attributes,
    flatten_global_metadata,
    merge_global_metadata,
    read_global_attributes,
)
from el_paso.variable import SourceFileInfo

if TYPE_CHECKING:
    from collections.abc import Callable

    from el_paso.typing import InternalName

_ATTRS = {"PI_name": "H. Spence", "Rules_of_use": "Open data.", "Data_version": "v7"}


def _write_cdf(path: Path, attrs: dict[str, str], n_times: int = 3) -> Path:
    import cdflib  # noqa: PLC0415
    from cdflib.cdfwrite import CDF  # noqa: PLC0415

    cdf = CDF(str(path), delete=True)
    cdf.write_globalattrs({key: {0: value} for key, value in attrs.items()} | {"TEXT": {0: "line 1", 1: "line 2"}})
    epoch = cdflib.cdfepoch.compute_tt2000([[2017, 1, 1, 0, minute, 0, 0, 0, 0] for minute in range(n_times)])
    cdf.write_var(
        {"Variable": "Epoch", "Data_Type": 33, "Num_Elements": 1, "Rec_Vary": True, "Dim_Sizes": []},
        var_attrs={},
        var_data=np.asarray(epoch),
    )
    cdf.write_var(
        {"Variable": "FEDU", "Data_Type": 45, "Num_Elements": 1, "Rec_Vary": True, "Dim_Sizes": []},
        var_attrs={},
        var_data=np.arange(n_times, dtype=np.float64),
    )
    cdf.close()
    return path


def _write_netcdf(path: Path) -> Path:
    import netCDF4  # noqa: PLC0415

    with netCDF4.Dataset(path, "w") as file:
        file.setncatts(_ATTRS)
    return path


def _write_h5(path: Path) -> Path:
    import h5py  # noqa: PLC0415

    with h5py.File(path, "w") as file:
        file.attrs.update(_ATTRS)
        file.attrs["Numbers"] = np.array([1, 2])
    return path


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize(
    ("suffix", "writer"),
    [(".nc", _write_netcdf), (".h5", _write_h5), (".cdf", lambda path: _write_cdf(path, _ATTRS))],
)
def test_read_global_attributes_reads_only_requested(
    tmp_path: Path, suffix: str, writer: Callable[[Path], Path]
) -> None:
    path = writer(tmp_path / f"source{suffix}")

    attributes = read_global_attributes(path, ["PI_name", "Data_version"])

    assert attributes == {"PI_name": "H. Spence", "Data_version": "v7"}


@pytest.mark.minimal
@pytest.mark.standard
def test_read_global_attributes_normalizes_values(tmp_path: Path) -> None:
    cdf_path = _write_cdf(tmp_path / "source.cdf", _ATTRS)
    h5_path = _write_h5(tmp_path / "source.h5")

    assert read_global_attributes(cdf_path, ["TEXT"]) == {"TEXT": ["line 1", "line 2"]}
    assert read_global_attributes(h5_path, ["Numbers"]) == {"Numbers": [1, 2]}


@pytest.mark.minimal
@pytest.mark.standard
def test_read_global_attributes_warns_for_missing_and_unsupported(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cdf_path = _write_cdf(tmp_path / "source.cdf", _ATTRS)
    txt_path = tmp_path / "source.txt"
    txt_path.write_text("a,b\n1,2\n")

    with caplog.at_level(logging.WARNING):
        assert read_global_attributes(cdf_path, ["PI_name", "Not_there"]) == {"PI_name": "H. Spence"}
        assert read_global_attributes(txt_path, ["PI_name"]) == {}
        assert read_global_attributes(txt_path, []) == {}

    assert "Not_there not found in source.cdf" in caplog.text
    assert "not supported for .txt files" in caplog.text


@pytest.mark.minimal
@pytest.mark.standard
def test_collapse_attributes_stores_equal_values_once() -> None:
    collapsed = collapse_attributes(
        {
            "a.cdf": {"PI_name": "X", "Data_version": "v1", "Only_a": 1},
            "b.cdf": {"PI_name": "X", "Data_version": "v2"},
        }
    )

    assert collapsed == {
        "PI_name": "X",
        "Data_version": {"a.cdf": "v1", "b.cdf": "v2"},
        "Only_a": {"a.cdf": 1},
    }


@pytest.mark.minimal
@pytest.mark.standard
def test_flatten_global_metadata() -> None:
    flat = flatten_global_metadata(
        {
            "source_file_names": ["a.cdf", "b.cdf"],
            "source_attributes": {
                "Data_version": {"a.cdf": "v1", "b.cdf": "v2"},
                "PI name": "X",
                "Rules_of_use": "Open.",
            },
            "el_paso": {"version": "2.3.0"},
        }
    )

    assert flat == {
        "source_file_names": ["a.cdf", "b.cdf"],
        "source_attributes__Data_version": json.dumps({"a.cdf": "v1", "b.cdf": "v2"}),
        "source_attributes__PI_name": "X",
        "source_attributes__Rules_of_use": "Open.",
        "el_paso__version": "2.3.0",
    }


@pytest.mark.minimal
@pytest.mark.standard
def test_merge_global_metadata_unions_source_files() -> None:
    merged = merge_global_metadata(
        {"source_file_names": "a.cdf, b.cdf", "el_paso__version": "1"},
        {"source_file_names": ["b.cdf", "c.cdf"], "el_paso__version": "2"},
    )

    assert merged == {"source_file_names": ["a.cdf", "b.cdf", "c.cdf"], "el_paso__version": "2"}
    assert as_str_list(np.array(["a.cdf", "b.cdf"])) == ["a.cdf", "b.cdf"]
    assert as_str_list('["a.cdf"]') == ["a.cdf"]
    assert as_str_list(None) == []
    assert as_str_list("a.cdf\\N b.cdf") == ["a.cdf", "b.cdf"]


@pytest.mark.minimal
@pytest.mark.standard
def test_extract_variables_reads_requested_global_attributes(tmp_path: Path) -> None:
    _write_cdf(tmp_path / "test_20170101.cdf", {**_ATTRS, "Data_version": "v1"})
    _write_cdf(tmp_path / "test_20170102.cdf", {**_ATTRS, "Data_version": "v2"})

    kwargs = {
        "start_time": datetime(2017, 1, 1, tzinfo=timezone.utc),
        "end_time": datetime(2017, 1, 2, 12, tzinfo=timezone.utc),
        "file_cadence": "daily",
        "data_path": tmp_path,
        "file_name_stem": "test_YYYYMMDD.cdf",
        "extraction_infos": [ExtractionInfo("FEDU", u.dimensionless_unscaled)],
    }

    variables = extract_variables_from_files(
        **kwargs,
        global_attribute_infos=[
            GlobalAttributeInfo("Rules_of_use"),
            GlobalAttributeInfo("Data_version", result_key="source_data_version"),
        ],
    )
    info = variables["FEDU"].metadata.source_file_info

    assert variables["FEDU"].metadata.source_files == ["test_20170101.cdf", "test_20170102.cdf"]
    assert info["test_20170101.cdf"] == SourceFileInfo(
        start=datetime(2017, 1, 1, tzinfo=timezone.utc).timestamp(),
        end=datetime(2017, 1, 1, 23, 59, 59, tzinfo=timezone.utc).timestamp(),
        attributes={"source_data_version": "v1", "Rules_of_use": "Open data."},
    )
    assert info["test_20170102.cdf"].attributes == {"source_data_version": "v2", "Rules_of_use": "Open data."}

    # without global_attribute_infos, only the file intervals are recorded
    plain = extract_variables_from_files(**kwargs).pop("FEDU").metadata.source_file_info
    assert all(not i.attributes for i in plain.values())
    assert plain["test_20170102.cdf"].start == datetime(2017, 1, 2, tzinfo=timezone.utc).timestamp()


def _two_month_variables() -> dict[InternalName, ep.Variable]:
    """Hourly data from 2013-01-31 00:00 to 2013-02-01 23:00, read from one daily file per day."""
    datetimes = [datetime(2013, 1, 31, tzinfo=timezone.utc) + i * np.timedelta64(3600, "s") for i in range(48)]
    epoch = np.array([python2matlab(t) for t in datetimes])

    source_files = ["src_20130131.cdf", "src_20130201.cdf"]
    source_file_info = {
        "src_20130131.cdf": SourceFileInfo(
            start=datetime(2013, 1, 31, tzinfo=timezone.utc).timestamp(),
            end=datetime(2013, 1, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp(),
            attributes={"Data_version": "v1", "PI_name": "X", "Rules_of_use": "Open."},
        ),
        "src_20130201.cdf": SourceFileInfo(
            start=datetime(2013, 2, 1, tzinfo=timezone.utc).timestamp(),
            end=datetime(2013, 2, 1, 23, 59, 59, tzinfo=timezone.utc).timestamp(),
            attributes={"Data_version": "v2", "PI_name": "X", "Rules_of_use": "Open."},
        ),
    }

    def _var(unit: u.UnitBase, data: np.ndarray) -> ep.Variable:
        return ep.Variable(unit, data, source_files=list(source_files), source_file_info=source_file_info)

    return {
        "Epoch": _var(ep.units.datenum, epoch),
        "FEDU": _var((u.cm**2 * u.s * u.sr * u.keV) ** (-1), np.ones((48, 3, 4))),
        "Energy_FEDU": _var(u.MeV, np.tile([0.5, 1.0, 2.0], (48, 1))),
        "Alpha": _var(u.deg, np.full((48, 4), 45.0)),
        "Alpha_Eq": _var(u.deg, np.full((48, 4), 45.0)),
    }


_LOADERS = {
    "nc": ep.utils.load_netcdf_data,
    "h5": ep.utils.load_h5_data,
    "cdf": ep.utils.load_cdf_data,
    "mat": ep.utils.load_mat_data,
}


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("output_format", ["nc", "h5", "cdf", "mat"])
def test_monthly_outputs_hold_only_their_own_source_files(
    tmp_path: Path, output_format: Literal["nc", "h5", "cdf", "mat"]
) -> None:
    strategy = ep.saving_strategies.MonthlyRBStrategy(
        base_data_path=tmp_path,
        mission="M",
        satellite="s",
        instrument="I",
        mag_field="T89",
        file_format=output_format,
        data_standard=ep.data_standards.PRBEMStandard(),
    )
    strategy.output_files[0].names_to_save = ["Epoch", "FEDU", "Energy_FEDU", "Alpha", "Alpha_Eq"]
    variables = _two_month_variables()

    ep.save(
        variables,
        strategy,
        start_time=datetime(2013, 1, 31, tzinfo=timezone.utc),
        end_time=datetime(2013, 2, 1, 23, tzinfo=timezone.utc),
        time_var=variables["Epoch"],
        ignore_validation=True,
    )

    folder = tmp_path / "M" / "s" / "i"
    for file_name, source_file, version in [
        (f"s_i_20130101to20130131_T89.{output_format}", "src_20130131.cdf", "v1"),
        (f"s_i_20130201to20130228_T89.{output_format}", "src_20130201.cdf", "v2"),
    ]:
        loaded = _LOADERS[output_format](folder / file_name)
        global_metadata = loaded["global_metadata"]

        assert as_str_list(global_metadata["source_file_names"]) == [source_file]
        assert global_metadata["source_attributes__Data_version"] == version
        assert global_metadata["source_attributes__PI_name"] == "X"
        assert global_metadata["source_attributes__Rules_of_use"] == "Open."
        assert global_metadata["el_paso__version"] == ep.__version__
        assert global_metadata["el_paso__software_license"] == "Apache-2.0"

        energy_key = ep.data_standards.PRBEMStandard().get_standard_name("Energy_FEDU")
        assert as_str_list(loaded["metadata"][energy_key]["source_files"]) == [source_file]


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("output_format", ["nc", "h5", "cdf", "mat"])
def test_append_unions_source_files(tmp_path: Path, output_format: Literal["nc", "h5", "cdf", "mat"]) -> None:
    strategy = ep.saving_strategies.MonthlyRBStrategy(
        base_data_path=tmp_path,
        mission="M",
        satellite="s",
        instrument="I",
        mag_field="T89",
        file_format=output_format,
        data_standard=ep.data_standards.PRBEMStandard(),
    )
    strategy.output_files[0].names_to_save = ["Epoch", "FEDU", "Energy_FEDU", "Alpha", "Alpha_Eq"]

    for day, append in [(1, False), (2, True)]:
        datetimes = [datetime(2013, 1, day, tzinfo=timezone.utc) + i * np.timedelta64(3600, "s") for i in range(24)]
        name = f"src_201301{day:02d}.cdf"
        info = {name: SourceFileInfo(attributes={"Data_version": f"v{day}"})}
        variables: dict[InternalName, ep.Variable] = {
            "Epoch": ep.Variable(
                ep.units.datenum, np.array([python2matlab(t) for t in datetimes]), source_files=[name]
            ),
            "FEDU": ep.Variable(
                (u.cm**2 * u.s * u.sr * u.keV) ** (-1),
                np.ones((24, 3, 4)),
                source_files=[name],
                source_file_info=info,
            ),
            "Energy_FEDU": ep.Variable(u.MeV, np.tile([0.5, 1.0, 2.0], (24, 1)), source_files=[name]),
            "Alpha": ep.Variable(u.deg, np.full((24, 4), 45.0), source_files=[name]),
            "Alpha_Eq": ep.Variable(u.deg, np.full((24, 4), 45.0), source_files=[name]),
        }
        ep.save(
            variables,
            strategy,
            start_time=datetimes[0],
            end_time=datetimes[-1],
            time_var=variables["Epoch"],
            append=append,
            ignore_validation=True,
        )

    loaded = _LOADERS[output_format](tmp_path / "M" / "s" / "i" / f"s_i_20130101to20130131_T89.{output_format}")

    assert as_str_list(loaded["global_metadata"]["source_file_names"]) == ["src_20130101.cdf", "src_20130102.cdf"]
    assert loaded["global_metadata"]["source_attributes__Data_version"] == "v2"
    fedu_key = ep.data_standards.PRBEMStandard().get_standard_name("FEDU")
    assert as_str_list(loaded["metadata"][fedu_key]["source_files"]) == ["src_20130101.cdf", "src_20130102.cdf"]


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("output_format", ["nc", "h5", "cdf", "mat"])
def test_single_file_strategy_writes_global_metadata(tmp_path: Path, output_format: str) -> None:
    strategy = ep.saving_strategies.SingleFileStrategy(tmp_path / f"out.{output_format}")
    variables = _two_month_variables()

    ep.save(
        variables,
        strategy,
        start_time=datetime(2013, 1, 31, tzinfo=timezone.utc),
        end_time=datetime(2013, 2, 1, 23, tzinfo=timezone.utc),
        ignore_validation=True,
    )

    path = tmp_path / f"out.{output_format}"
    if output_format == "mat":
        global_metadata = ep.utils.load_mat_data(path)["global_metadata"]
    else:
        from el_paso.source_metadata import _read_all_global_attributes  # noqa: PLC0415

        global_metadata = ep.utils._read_flat_global_metadata(_read_all_global_attributes(path) or {})  # noqa: SLF001

    assert as_str_list(global_metadata["source_file_names"]) == ["src_20130131.cdf", "src_20130201.cdf"]
    assert json.loads(global_metadata["source_attributes__Data_version"]) == {
        "src_20130131.cdf": "v1",
        "src_20130201.cdf": "v2",
    }
    assert global_metadata["el_paso__version"] == ep.__version__


@pytest.mark.minimal
@pytest.mark.standard
def test_time_independent_variable_keeps_only_overlapping_source_files(tmp_path: Path) -> None:
    """A time-independent variable is not truncated per daily file, but its source files are restricted."""
    import netCDF4 as nC  # noqa: PLC0415

    day_one = datetime(2024, 5, 10, tzinfo=timezone.utc)
    times = np.array([day_one.timestamp() + 3600 * i for i in (0, 1, 24, 25)])
    source_file_info = {
        f"src_{day}.cdf": SourceFileInfo(
            start=day_one.timestamp() + (day - 10) * 86400,
            end=day_one.timestamp() + (day - 9) * 86400 - 1,
            attributes={"Rules_of_use": "Open."},
        )
        for day in (10, 11)
    }
    source_files = list(source_file_info)

    variables: dict[InternalName, ep.Variable] = {
        "Epoch": ep.Variable(ep.units.posixtime, times, source_files=source_files, source_file_info=source_file_info),
        "Wave_frequency": ep.Variable(
            u.Hz, np.logspace(1, 3, 4), source_files=source_files, source_file_info=source_file_info
        ),
        "Magnetic_Power_Spectral_Density": ep.Variable(
            u.nT**2 / u.Hz, np.ones((4, 4)), source_files=source_files, source_file_info=source_file_info
        ),
    }
    strategy = ep.saving_strategies.DailyWaveStrategy(tmp_path, "THEMIS", "tha", "FFT", ep.data_standards.GFZStandard())

    ep.save(variables, strategy, day_one, datetime(2024, 5, 11, 23, tzinfo=timezone.utc), time_var=variables["Epoch"])

    out_dir = tmp_path / "THEMIS" / "tha" / "fft" / "2024" / "05"
    for day in (10, 11):
        with nC.Dataset(out_dir / f"tha_fft_202405{day}.nc") as dataset:
            assert dataset.variables["freq"].source == f"src_{day}.cdf"
            assert dataset.getncattr("source_file_names") == f"src_{day}.cdf"
            assert dataset.getncattr("source_attributes__Rules_of_use") == "Open."


@pytest.mark.minimal
@pytest.mark.standard
def test_mat_global_metadata_handles_long_attribute_names(tmp_path: Path) -> None:
    """MATLAB v5 struct field names are limited to 31 characters, so sections are sub-structs."""
    from el_paso.source_metadata import global_metadata_to_mat_struct  # noqa: PLC0415

    global_metadata = {
        "source_file_names": ["a.cdf"],
        "source_attributes": {"source_data_version": "v1", "x" * 40: "long"},
        "el_paso": {"software_license": "Apache-2.0"},
    }
    path = tmp_path / "out.mat"
    ep.utils.write_mat_file(
        path,
        {"Epoch": np.arange(3.0), "global_metadata": global_metadata},
        ep.data_standards.PRBEMStandard(),
    )

    loaded = ep.utils.load_mat_data(path)["global_metadata"]

    assert global_metadata_to_mat_struct(global_metadata)["source_attributes"]["x" * 31] == "long"
    assert loaded["source_attributes__source_data_version"] == "v1"
    assert loaded["source_attributes__" + "x" * 31] == "long"
    assert loaded["el_paso__software_license"] == "Apache-2.0"
    assert as_str_list(loaded["source_file_names"]) == ["a.cdf"]


@pytest.mark.minimal
@pytest.mark.standard
def test_extract_variables_uses_manual_attribute_values_for_ascii(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    for day in (1, 2):
        (tmp_path / f"test_2017010{day}.csv").write_text("flux\n1.0\n2.0\n")

    with caplog.at_level(logging.WARNING):
        variables = extract_variables_from_files(
            datetime(2017, 1, 1, tzinfo=timezone.utc),
            datetime(2017, 1, 2, 12, tzinfo=timezone.utc),
            "daily",
            tmp_path,
            "test_YYYYMMDD.csv",
            [ExtractionInfo("flux", u.dimensionless_unscaled)],
            global_attribute_infos=[
                GlobalAttributeInfo("Rules_of_use", value="Cite Doe et al. (2020)."),
                GlobalAttributeInfo("Data_version", value="v3"),
            ],
        )

    info = variables["flux"].metadata.source_file_info
    assert set(info) == {"test_20170101.csv", "test_20170102.csv"}
    for file_info in info.values():
        assert file_info.attributes == {"Rules_of_use": "Cite Doe et al. (2020).", "Data_version": "v3"}
    # all attributes were given by hand, so the unsupported format is not warned about
    assert "not supported" not in caplog.text


@pytest.mark.minimal
@pytest.mark.standard
def test_manual_attribute_value_overrides_file(tmp_path: Path) -> None:
    _write_cdf(tmp_path / "test_20170101.cdf", _ATTRS)

    variables = extract_variables_from_files(
        datetime(2017, 1, 1, tzinfo=timezone.utc),
        datetime(2017, 1, 1, 12, tzinfo=timezone.utc),
        "daily",
        tmp_path,
        "test_YYYYMMDD.cdf",
        [ExtractionInfo("FEDU", u.dimensionless_unscaled)],
        global_attribute_infos=[
            GlobalAttributeInfo("PI_name"),
            GlobalAttributeInfo("Data_version", value="v9-reprocessed"),
        ],
    )

    file_info = variables["FEDU"].metadata.source_file_info["test_20170101.cdf"]
    assert file_info.attributes == {"PI_name": "H. Spence", "Data_version": "v9-reprocessed"}


@pytest.mark.minimal
@pytest.mark.standard
def test_el_paso_provenance_records_git_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    from el_paso import release_mode  # noqa: PLC0415
    from el_paso.source_metadata import el_paso_provenance  # noqa: PLC0415

    monkeypatch.setattr(release_mode, "_get_installed_git_commit", lambda: "installed123")

    # outside release mode, the commit of the checkout EL-PASO runs from is used
    monkeypatch.setattr(ep, "_release_mode", False)
    provenance = el_paso_provenance()
    assert provenance["git_commit"] == "installed123"
    assert "release_note" not in provenance

    # in release mode, the commit of the repository given to release mode is used
    monkeypatch.setattr(ep, "_release_mode", True)
    monkeypatch.setattr(ep, "_release_commit", "release456")
    monkeypatch.setattr(ep, "_release_msg", "release note")
    provenance = el_paso_provenance()
    assert provenance["git_commit"] == "release456"
    assert provenance["release_note"] == "release note"
    assert flatten_global_metadata({"el_paso": provenance})["el_paso__git_commit"] == "release456"

    # without a git checkout, the field is left out
    monkeypatch.setattr(ep, "_release_mode", False)
    monkeypatch.setattr(release_mode, "_get_installed_git_commit", lambda: None)
    assert "git_commit" not in el_paso_provenance()


def test_processed_data_is_optional_and_written_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    from el_paso.save import _get_global_metadata  # noqa: PLC0415

    monkeypatch.setattr(ep, "_processed_data", {})
    variable = ep.Variable(data=np.arange(3.0), original_unit=u.dimensionless_unscaled)
    variables = {"flux": variable}

    assert "processed_data" not in _get_global_metadata(variables, {"flux": variable})  # type: ignore[arg-type]

    ep.set_processed_data(author="Jane Doe", license="CC-BY-4.0")
    assert ep.get_processed_data() == {"author": ["Jane Doe"], "license": "CC-BY-4.0"}
    global_metadata = _get_global_metadata(variables, {"flux": variable})  # type: ignore[arg-type]
    assert global_metadata["processed_data"] == {"author": ["Jane Doe"], "license": "CC-BY-4.0"}
    assert flatten_global_metadata(global_metadata)["processed_data__license"] == "CC-BY-4.0"

    ep.set_processed_data()  # clears
    assert ep.get_processed_data() == {}


def test_header_from_flat_round_trips_sections() -> None:
    nested = {
        "source_file_names": ["a.cdf", "b.cdf"],
        "source_attributes": {"Data_version": {"a.cdf": "v1", "b.cdf": "v2"}, "PI_name": "X"},
        "processed_data": {"license": "CC-BY-4.0"},
        "el_paso": {"version": "2.3.0"},
    }

    header = Header.from_flat(flatten_global_metadata(nested))

    assert header.source_file_names == ["a.cdf", "b.cdf"]
    assert header.source_attributes == nested["source_attributes"]
    assert header.processed_data == {"license": "CC-BY-4.0"}
    assert header.el_paso == {"version": "2.3.0"}
    assert header.other == {}
    assert header.as_dict() == nested
    assert Header.from_flat({}).as_dict() == {}
