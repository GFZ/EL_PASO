# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""Round trips through the two CDF writers: `SingleFileStrategy._write_cdf_file` and `el_paso.utils.write_cdf_file`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cdflib
import el_paso as ep
import numpy as np
import pytest

if TYPE_CHECKING:
    from pathlib import Path

_DTYPES_TO_CDF_TYPES = [
    (np.int8, "CDF_INT1"),
    (np.int16, "CDF_INT2"),
    (np.int32, "CDF_INT4"),
    (np.int64, "CDF_INT8"),
    (np.float32, "CDF_FLOAT"),
    (np.float64, "CDF_DOUBLE"),
]


def _typed_data() -> dict[str, np.ndarray]:
    return {f"var_{np.dtype(dtype).name}": np.arange(6, dtype=dtype).reshape(3, 2) for dtype, _ in _DTYPES_TO_CDF_TYPES}


def _assert_types_and_values(path: Path, data: dict[str, np.ndarray]) -> None:
    cdf = cdflib.CDF(str(path))
    for dtype, cdf_type in _DTYPES_TO_CDF_TYPES:
        name = f"var_{np.dtype(dtype).name}"
        assert cdf.varinq(name).Data_Type_Description == cdf_type
        np.testing.assert_array_equal(cdf.varget(name), data[name])


class _IdentityStandard:
    """Data standard whose standard names are the internal names; all `write_cdf_file` needs."""

    def get_standard_name(self, internal_name: str) -> str:
        return internal_name


# ── SingleFileStrategy._write_cdf_file ────────────────────────────────────────


@pytest.mark.minimal
@pytest.mark.standard
def test_single_file_cdf_keeps_data_types(tmp_path: Path) -> None:
    data = _typed_data()
    path = tmp_path / "out.cdf"

    ep.saving_strategies.SingleFileStrategy(path).save_single_file(path, {**data, "metadata": {}})

    _assert_types_and_values(path, data)


@pytest.mark.standard
def test_single_file_cdf_writes_global_attributes_and_skips_empty_variables(tmp_path: Path) -> None:
    path = tmp_path / "out.cdf"
    data_dict: dict[str, Any] = {
        "FEDU": np.array([1.0, 2.0]),
        "Flags": np.array([True, False]),  # neither integer nor float: stored as double
        "Empty": np.array([]),
        "metadata": {
            "PI_name": "someone",
            "Instruments": ["MagEIS", "REPT"],
            "Empty_list": [],
            "Numbered": {0: "first", "1": "second"},
            "Mission": {"name": "RBSP", "probes": ["a", "b"], "nothing": []},
        },
        "global_metadata": {"Data_version": "v1"},
    }

    ep.saving_strategies.SingleFileStrategy(path).save_single_file(path, data_dict)

    cdf = cdflib.CDF(str(path))
    assert cdf.cdf_info().zVariables == ["FEDU", "Flags"]
    assert cdf.varinq("Flags").Data_Type_Description == "CDF_DOUBLE"
    np.testing.assert_array_equal(cdf.varget("Flags"), [1.0, 0.0])

    attrs = cdf.globalattsget()
    assert attrs["PI_name"] == ["someone"]
    assert attrs["Instruments"] == ["MagEIS", "REPT"]
    assert attrs["Numbered"] == ["first", "second"]
    assert attrs["Mission_name"] == ["RBSP"]
    assert "Empty_list" not in attrs
    assert "Mission_nothing" not in attrs
    assert attrs["Data_version"] == ["v1"]


@pytest.mark.standard
def test_single_file_cdf_wraps_write_errors(tmp_path: Path) -> None:
    path = tmp_path / "out.cdf"
    data_dict = {"Bad": np.array([{"not": "numeric"}], dtype=object), "metadata": {}}

    with pytest.raises(RuntimeError, match="Failed to write CDF file"):
        ep.saving_strategies.SingleFileStrategy(path).save_single_file(path, data_dict)


@pytest.mark.standard
def test_single_file_strategy_rejects_unknown_format_and_append(tmp_path: Path) -> None:
    strategy = ep.saving_strategies.SingleFileStrategy(tmp_path / "out.cdf")

    with pytest.raises(NotImplementedError, match="'.xyz' format is not implemented"):
        strategy.save_single_file(tmp_path / "out.xyz", {"metadata": {}})
    with pytest.raises(NotImplementedError, match="Appending"):
        strategy.save_single_file(tmp_path / "out.cdf", {"metadata": {}}, append=True)


@pytest.mark.standard
def test_single_file_strategy_register_writer_normalizes_extension(tmp_path: Path) -> None:
    written: list[Path] = []
    strategy = ep.saving_strategies.SingleFileStrategy(tmp_path / "out.bin")
    strategy.register_writer("BIN", lambda path, _data: written.append(path))

    strategy.save_single_file(tmp_path / "out.bin", {"metadata": {}})

    assert written == [tmp_path / "out.bin"]


# ── el_paso.utils.write_cdf_file / load_cdf_data ──────────────────────────────


@pytest.mark.minimal
@pytest.mark.standard
def test_write_cdf_file_round_trip(tmp_path: Path) -> None:
    data = _typed_data()
    path = tmp_path / "out.cdf"
    data_dict: dict[str, Any] = {
        **data,
        "Column": np.array([[1.0], [2.0], [3.0]]),  # (n, 1) is stored as (n,)
        "Flags": np.array([True, False]),
        "Empty": np.array([]),
        "metadata": {
            "FEDU": {
                "unit": "cm^-2 s^-1 sr^-1 keV^-1",
                "description": "Electron flux",
                "source_files": ["a.cdf", "b.cdf"],
                "processing_notes": "",
                "custom": "value",
                "empty_attr": [],
            },
        },
        "global_metadata": {"Data_version": "v1"},
    }
    data_dict["FEDU"] = np.array([1.0, 2.0])

    ep.utils.write_cdf_file(path, data_dict, _IdentityStandard())  # ty:ignore[invalid-argument-type]

    _assert_types_and_values(path, data)

    loaded = ep.utils.load_cdf_data(path)
    assert "Empty" not in loaded
    np.testing.assert_array_equal(loaded["Column"], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(loaded["Flags"], [1.0, 0.0])

    fedu_attrs = loaded["metadata"]["FEDU"]
    assert fedu_attrs["unit"] == "cm^-2 s^-1 sr^-1 keV^-1"
    assert fedu_attrs["description"] == "Electron flux"
    assert fedu_attrs["custom"] == "value"
    assert fedu_attrs["processing_notes"] == "empty"  # empty standard attributes are written as "empty"
    assert fedu_attrs["standard_name"] == "empty"
    assert "empty_attr" not in fedu_attrs

    assert loaded["global_metadata"]["Data_version"] == "v1"


@pytest.mark.standard
def test_write_cdf_file_wraps_write_errors(tmp_path: Path) -> None:
    data_dict = {"Bad": np.array([{"not": "numeric"}], dtype=object), "metadata": {}}

    with pytest.raises(RuntimeError, match="Failed to write CDF file"):
        ep.utils.write_cdf_file(tmp_path / "out.cdf", data_dict, _IdentityStandard())  # ty:ignore[invalid-argument-type]
