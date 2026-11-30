# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``el-paso inspect`` (:mod:`el_paso.cli.inspect_cli`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
import pytest
import typer.testing
from el_paso.cli.app import app
from el_paso.cli.inspect_cli import FileVariable, default_download_dir, inspect_file
from typer.testing import CliRunner, Result

if TYPE_CHECKING:
    from collections.abc import Sequence

_N_TIMES = 4
_N_ENERGIES = 3


def _invoke(args: Sequence[str], **kwargs: Any) -> Result:  # noqa: ANN401
    """Invoke the real ``app``, which is a click group rather than a ``typer.Typer``."""
    with patch.object(typer.testing, "_get_command", side_effect=lambda instance: instance):
        return CliRunner().invoke(app, args, **kwargs)


def _write_cdf(path: Path) -> Path:
    import cdflib  # noqa: PLC0415
    from cdflib.cdfwrite import CDF  # noqa: PLC0415

    cdf = CDF(str(path), delete=True)
    cdf.write_globalattrs(
        {
            "TITLE": {0: "Energetic Particle Detector"},
            "TEXT": {0: "Level 2 electron fluxes,", 1: "pitch angle resolved."},
            "Data_version": {0: "02"},
            "Mission_group": {0: "ELFIN"},
        }
    )
    epoch = cdflib.cdfepoch.compute_tt2000([[2017, 1, 1, 0, minute, 0, 0, 0, 0] for minute in range(_N_TIMES)])
    variables = [
        ("ela_Epoch", 33, True, [], {"VAR_TYPE": "support_data", "CATDESC": "Time", "UNITS": "ns"}, np.asarray(epoch)),
        (
            "ela_FEDU",
            21,
            True,
            [_N_ENERGIES],
            {
                "VAR_TYPE": "data",
                "CATDESC": "Electron flux",
                "UNITS": "cm!E-2!N s!E-1!N sr!E-1!N keV!E-1!N",
                "FILLVAL": np.float32(-1e31),
                "DEPEND_0": "ela_Epoch",
                "DEPEND_1": "ela_Energy",
            },
            np.arange(_N_TIMES * _N_ENERGIES, dtype=np.float32).reshape(_N_TIMES, _N_ENERGIES),
        ),
        (
            "ela_Energy",
            21,
            False,
            [_N_ENERGIES],
            {"VAR_TYPE": "support_data", "CATDESC": "Energy", "UNITS": "keV"},
            np.array([50.0, 100.0, 200.0], dtype=np.float32),
        ),
        ("ela_Quality", 21, True, [], {"VAR_TYPE": "data", "UNITS": "#/cm2-s"}, np.zeros(_N_TIMES, dtype=np.float32)),
        ("ela_Label", 21, False, [], {"VAR_TYPE": "metadata"}, np.array([1.0], dtype=np.float32)),
    ]
    for name, data_type, rec_vary, dims, attrs, data in variables:
        spec = {
            "Variable": name,
            "Data_Type": data_type,
            "Num_Elements": 1,
            "Rec_Vary": rec_vary,
            "Dim_Sizes": dims,
        }
        cdf.write_var(spec, var_attrs=attrs, var_data=data)
    cdf.close()
    return path


def _write_netcdf(path: Path) -> Path:
    import netCDF4  # noqa: PLC0415

    with netCDF4.Dataset(path, "w") as file:
        file.title = "Synthetic flux product"
        file.summary = "Electron fluxes for testing."
        file.createDimension("time", None)
        file.createDimension("energy", _N_ENERGIES)
        time = file.createVariable("time", "f8", ("time",))
        time.units = "seconds since 1970-01-01 00:00:00 UTC"
        time[:] = np.arange(_N_TIMES) * 60.0 + 1.5e9
        flux = file.createVariable("flux", "f4", ("time", "energy"), fill_value=-1.0)
        flux.units = "1/cm2/s/sr/keV"
        flux.long_name = "Electron flux"
        flux[:] = np.ones((_N_TIMES, _N_ENERGIES))
        energy = file.createVariable("energy", "f4", ("energy",))
        energy.units = "keV"
        energy[:] = [50.0, 100.0, 200.0]
    return path


def _write_h5(path: Path) -> Path:
    import h5py  # noqa: PLC0415

    with h5py.File(path, "w") as file:
        file["time"] = np.arange(_N_TIMES, dtype=float) + 1.5e9
        file["time"].attrs["units"] = "seconds since 1970-01-01"
        file["L"] = np.ones(_N_TIMES)
        file["L"].attrs["units"] = "Re"
        file["energy"] = np.ones(_N_ENERGIES)
        file["energy"].attrs["units"] = "MeV"
        file.create_group("extra")
    return path


def _variables(path: Path, *args: Any, **kwargs: Any) -> dict[str | int, FileVariable]:  # noqa: ANN401
    return {variable.name: variable for variable in inspect_file(path, *args, **kwargs)[1]}


@pytest.mark.minimal
def test_inspect_reads_metadata_without_data(tmp_path: Path) -> None:
    path = _write_cdf(tmp_path / "test.cdf")
    attributes, found = inspect_file(path)
    variables = {variable.name: variable for variable in found}

    # Mission_group follows no particular convention, and is listed like the ISTP attributes
    assert attributes == {
        "TITLE": "Energetic Particle Detector",
        "TEXT": "Level 2 electron fluxes, pitch angle resolved.",
        "Data_version": "02",
        "Mission_group": "ELFIN",
    }
    assert inspect_file(_write_netcdf(tmp_path / "test.nc"))[0] == {
        "title": "Synthetic flux product",
        "summary": "Electron fluxes for testing.",
    }
    assert inspect_file(_write_h5(tmp_path / "test.h5"))[0] == {}

    flux = variables["ela_FEDU"]
    assert flux.shape == (_N_TIMES, _N_ENERGIES)
    assert flux.units == "cm!E-2!N s!E-1!N sr!E-1!N keV!E-1!N"
    assert flux.depends == "ela_Epoch, ela_Energy"
    assert flux.fill == "-1e+31"
    assert flux.time_dep == "yes"
    assert variables["ela_Energy"].time_dep == "no"


@pytest.mark.minimal
def test_inspect_netcdf_uses_record_dimension(tmp_path: Path) -> None:
    variables = _variables(_write_netcdf(tmp_path / "test.nc"))

    assert variables["flux"].time_dep == "yes"
    assert variables["flux"].fill == "-1"
    assert variables["flux"].depends == "time, energy"
    assert variables["energy"].time_dep == "no"


@pytest.mark.minimal
def test_inspect_h5_guesses_time_dependence_and_flags_groups(tmp_path: Path) -> None:
    variables = _variables(_write_h5(tmp_path / "test.h5"))

    assert variables["L"].time_dep == "yes (guess)"
    assert variables["energy"].time_dep == "no (guess)"
    assert "custom extractor" in variables["extra"].description


@pytest.mark.minimal
def test_inspect_ascii_without_header_uses_column_indices(tmp_path: Path) -> None:
    path = tmp_path / "test.txt"
    path.write_text("# comment\n1.0 2.0\n3.0 4.0\n")

    assert list(_variables(path, r"\s+", 1, header=False)) == [0, 1]


@pytest.mark.minimal
def test_cli_prints_metadata_panel_above_the_table(tmp_path: Path) -> None:
    cdf = _write_cdf(tmp_path / "test.cdf")
    result = _invoke(["inspect", str(cdf)], env={"COLUMNS": "250"})
    assert result.exit_code == 0, result.output
    for name in ("ela_Epoch", "ela_FEDU", "ela_Energy", "ela_Label"):
        assert name in result.output
    assert "cm!E-2!N s!E-1!N sr!E-1!N keV!E-1!N" in result.output
    assert "File metadata" not in result.output, "the panel is opt-in"

    result = _invoke(["inspect", str(cdf), "--metadata"], env={"COLUMNS": "250"})
    assert result.exit_code == 0, result.output
    assert result.output.index("File metadata") < result.output.index("ela_FEDU")
    assert "Energetic Particle Detector" in result.output

    result = _invoke(["inspect", str(_write_h5(tmp_path / "test.h5")), "--metadata"], env={"COLUMNS": "250"})
    assert result.exit_code == 0, result.output
    assert "File metadata" not in result.output


@pytest.mark.minimal
@pytest.mark.parametrize(
    ("file_name", "message"),
    [("test.mat", "Cannot inspect '.mat' files"), ("missing.cdf", "does not exist")],
)
def test_cli_rejects_unreadable_files(tmp_path: Path, file_name: str, message: str) -> None:
    if file_name.endswith(".mat"):
        (tmp_path / file_name).write_bytes(b"")

    result = _invoke(["inspect", str(tmp_path / file_name)], env={"COLUMNS": "250"})
    assert result.exit_code != 0
    assert message in result.output


@pytest.mark.minimal
def test_cli_downloads_a_url_into_elpaso_or_the_given_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import el_paso.cli.inspect_cli as inspect_cli  # noqa: PLC0415

    source = _write_cdf(tmp_path / "source.cdf")
    calls: list[tuple[str, Path, tuple[str, str]]] = []

    def fake_download_file(url: str, target_dir: str | Path, *, authentication_info: tuple[str, str]) -> Path:
        target = Path(target_dir) / "remote.cdf"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        calls.append((url, target, authentication_info))
        return target

    monkeypatch.setattr(inspect_cli, "download_file", fake_download_file)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    root = tmp_path / "home" / ".elpaso" / "inspect"
    assert default_download_dir("ftp://ftp.example.org/f.txt") == root / "ftp.example.org"
    assert default_download_dir("https://h.org/a/../../../etc/f.cdf") == root / "h.org/a/etc"

    monkeypatch.setenv("TEST_USER", "alice")
    monkeypatch.setenv("TEST_PASS", "secret")
    url = "https://example.org/data/remote.cdf"

    result = _invoke(["inspect", url, "--auth-env", "TEST_USER:TEST_PASS"], env={"COLUMNS": "250"})
    assert result.exit_code == 0, result.output
    assert "ela_FEDU" in result.output
    assert calls[-1][0] == url
    assert calls[-1][2] == ("alice", "secret")
    assert calls[-1][1] == root / "example.org" / "data" / "remote.cdf"
    assert calls[-1][1].is_file(), "the download is kept for next time"

    keep_dir = tmp_path / "keep"
    result = _invoke(["inspect", url, "--download-dir", str(keep_dir)])
    assert result.exit_code == 0, result.output
    assert (keep_dir / "remote.cdf").is_file()

    result = _invoke(["inspect", url, "--auth-env", "TEST_USER:TEST_NOT_SET"], env={"COLUMNS": "250"})
    assert result.exit_code != 0
    assert "not set: TEST_NOT_SET" in result.output


@pytest.mark.minimal
@pytest.mark.parametrize(
    ("separator", "expected_hint"),
    [(" ", r"try --sep '\s+' --skiprows 4."), (",", "try --skiprows 4.")],
)
def test_ascii_parse_error_suggests_skiprows_and_sep(tmp_path: Path, separator: str, expected_hint: str) -> None:
    """A free-text preamble breaks pandas; the error names the flags that would read the table."""
    preamble = "DAILY FLUX TIME SERIES\nCREATED 2023/05/26\nCHANNEL LIMITS: 0.5, 0.6, 0.7\n\n"
    rows = [separator.join(["Y", "M", "D", "FLUX"])] + [separator.join(["2017", "9", str(d), "1.5"]) for d in range(12)]
    path = tmp_path / "preamble.txt"
    path.write_text(preamble + "\n".join(rows) + "\n")

    with pytest.raises(ValueError, match="Could not read 'preamble.txt' as a table") as exc_info:
        inspect_file(path)
    assert expected_hint in str(exc_info.value)

    sep = r"\s+" if separator == " " else None
    assert list(_variables(path, sep, 4)) == ["Y", "M", "D", "FLUX"]


@pytest.mark.minimal
def test_ascii_headers_become_attributes(tmp_path: Path) -> None:
    comments = tmp_path / "comments.txt"
    comments.write_text("# Kp index\n#\n# provisional values\na,b\n1,2\n")
    assert inspect_file(comments)[0] == {None: "Kp index\nprovisional values"}

    preamble = tmp_path / "preamble.csv"
    preamble.write_text("".join(f"line {i}\n" for i in range(20)) + "Y M\n2017 9\n")
    header = inspect_file(preamble, r"\s+", 20)[0][None].splitlines()
    assert header[0] == "line 0"
    assert header[-1] == "... (8 more lines)"

    plain = tmp_path / "plain.csv"
    plain.write_text("a,b\n1,2\n")
    assert inspect_file(plain)[0] == {}


@pytest.mark.minimal
def test_inspect_ascii_with_json_header_uses_the_header_columns(tmp_path: Path) -> None:
    """LANL-style files: a ``#`` JSON header documents whitespace columns that pandas cannot parse."""
    header = {
        "Description": "MPA fluxes.",
        "DateTime": {"DESCRIPTION": "ISO time.", "UNITS": "UTC", "START_COLUMN": 0},
        "UTC": {"DESCRIPTION": "Hours.", "UNITS": "Hours", "START_COLUMN": 1},
        "FLUX": {"UNITS": "cm!e-2!n", "DIMENSION": [3], "START_COLUMN": 2, "DEPEND_1": "ENERGY", "FILL_VALUE": -1e31},
        "ENERGY": {"DESCRIPTION": "Energy grid.", "UNITS": "eV", "VALUES": [1.0, 2.0, 3.0]},
    }
    rows = [f"2017-09-08T00:0{i}:00Z {i / 60:.4f} 1.0 2.0 3.0" for i in range(4)]
    path = tmp_path / "lanl.txt"
    header_lines = json.dumps(header, indent=1).splitlines()
    header_lines[-1] = "} end JSON"
    path.write_text("".join(f"#{line}\n" for line in header_lines) + "\n" + "\n".join(rows) + "\n")

    attributes, variables = inspect_file(path)
    assert attributes == {"Description": "MPA fluxes."}
    by_name = {variable.name: variable for variable in variables}
    assert list(by_name) == ["DateTime", "UTC", "FLUX", "ENERGY"]
    assert by_name["DateTime"].dtype == "str"
    assert by_name["FLUX"].shape == (4, 3)
    assert by_name["FLUX"].depends == "ENERGY"
    assert by_name["FLUX"].fill == "-1e+31"
    assert by_name["ENERGY"].shape == (3,)
    assert by_name["ENERGY"].time_dep == "no"
