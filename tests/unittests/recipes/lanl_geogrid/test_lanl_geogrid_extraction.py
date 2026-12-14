# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import el_paso as ep
import numpy as np
import pytest
from astropy import units as u
from el_paso.recipes.lanl_geogrid._lanl_geogrid_extraction import extract_lanl_geogrid_ascii

_HEADER = {
    "DateTime": {"NAME": "IsoDateTime", "START_COLUMN": 0},
    "UTC": {"NAME": "UTC", "START_COLUMN": 1, "DIMENSION": [1]},
    "Flux": {"NAME": "Flux", "START_COLUMN": 2, "DIMENSION": [2]},
    "Energy": {"NAME": "Energy", "DIMENSION": [2], "VALUES": [50.0, -1e31]},
}
_ROWS = ["2017-09-08T00:00:00Z 0.0 1.5 -1e31", "2017-09-08T00:01:00Z 0.016667 2.5 nan"]


def _write(tmp_path: Path, header: dict | str, rows: list[str] = _ROWS) -> Path:
    header_text = header if isinstance(header, str) else json.dumps(header, indent=1) + " end JSON"
    path = tmp_path / "20170908_LANL_GeoGrid_010_LowRes_SOPA_ESP_v1.0.0.txt"
    path.write_text("\n".join(["# " + line for line in header_text.splitlines()] + rows) + "\n")
    return path


def _info(name: str, *, is_time_dependent: bool = True) -> ep.ExtractionInfo:
    return ep.ExtractionInfo(
        result_key=name, name_or_column=name, unit=u.dimensionless_unscaled, is_time_dependent=is_time_dependent
    )


@pytest.mark.standard
def test_extract_reads_columns_and_header_values_with_fill_values_as_nan(tmp_path: Path) -> None:
    path = _write(tmp_path, _HEADER)

    data = extract_lanl_geogrid_ascii(path, [_info("UTC"), _info("Flux"), _info("Energy", is_time_dependent=False)])

    np.testing.assert_allclose(data["UTC"], [0.0, 0.016667])
    np.testing.assert_array_equal(data["Flux"], [[1.5, np.nan], [2.5, np.nan]])
    np.testing.assert_array_equal(data["Energy"], [50.0, np.nan])


@pytest.mark.standard
def test_extract_file_without_data_rows(tmp_path: Path) -> None:
    data = extract_lanl_geogrid_ascii(_write(tmp_path, _HEADER, rows=[]), [_info("Flux")])

    assert data["Flux"].shape == (0, 2)


@pytest.mark.standard
@pytest.mark.parametrize(
    ("header", "rows", "info", "message"),
    [
        pytest.param("no JSON here", _ROWS, _info("Flux"), "No JSON header found", id="no_header"),
        pytest.param('{"Flux": {"START_COLUMN": 2,}} end JSON', _ROWS, _info("Flux"), "Could not parse", id="bad_json"),
        pytest.param(
            _HEADER, ["2017-09-08T00:00:00Z 0.0 1.5"], _info("Flux"), "has 3 fields, but the header", id="short_row"
        ),
        pytest.param(_HEADER, _ROWS, _info("Missing"), "not found in header", id="missing_variable"),
        pytest.param(
            {**_HEADER, "NoColumn": {"NAME": "NoColumn", "DIMENSION": [1]}},
            _ROWS,
            _info("NoColumn"),
            "has no START_COLUMN",
            id="no_start_column",
        ),
        pytest.param(_HEADER, _ROWS, _info("DateTime"), "ISO time string column", id="iso_time_column"),
        pytest.param(
            _HEADER, _ROWS, _info("UTC", is_time_dependent=False), "has no VALUES", id="time_independent_without_values"
        ),
    ],
)
def test_extract_rejects_invalid_files_and_requests(
    tmp_path: Path, header: dict | str, rows: list[str], info: ep.ExtractionInfo, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        extract_lanl_geogrid_ascii(_write(tmp_path, header, rows), [info])
