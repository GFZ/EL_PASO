# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import el_paso as ep
import numpy as np
import pytest
from astropy import units as u
from el_paso.saving_strategy import OutputFile, SavingStrategy

if TYPE_CHECKING:
    from datetime import datetime

    from el_paso.data_standard import DataStandard
    from el_paso.typing import InternalName

# Concrete stub so the ABC can be instantiated in tests.
_GFZ = ep.data_standards.GFZStandard()


class _StubStrategy(SavingStrategy):
    """Minimal concrete subclass that satisfies all abstract methods."""

    def __init__(self, data_standard: DataStandard = _GFZ, output_files: list[OutputFile] | None = None) -> None:
        self.data_standard = data_standard
        self.output_files = output_files or []
        self.satellite = "TEST"
        self.mission = "TEST"
        self.instrument = "TEST"
        self.mag_field = "T89"
        self.base_data_path = Path("/tmp")  # noqa: S108

    def get_time_intervals_to_save(self, start_time: datetime, end_time: datetime) -> list:
        return [(start_time, end_time)]

    def get_file_path(self, interval_start: datetime, interval_end: datetime, output_file: OutputFile) -> Path:  # noqa: ARG002
        return Path("/tmp/test.nc")  # noqa: S108

    def get_file_path_stem(self) -> Path:
        return Path("/tmp/test")  # noqa: S108

    def get_file_name_stem(self) -> str:
        return "test"


@pytest.mark.minimal
@pytest.mark.standard
def test_output_file_defaults() -> None:
    of = OutputFile(name="flux", names_to_save=["FEDU", "Epoch"])
    assert of.name == "flux"
    assert of.names_to_save == ["FEDU", "Epoch"]
    assert of.save_incomplete is False


@pytest.mark.minimal
@pytest.mark.standard
def test_output_file_save_incomplete_true() -> None:
    of = OutputFile(name="wave", names_to_save=["FEDU"], save_incomplete=True)
    assert of.save_incomplete is True


@pytest.mark.minimal
@pytest.mark.standard
def test_get_target_variables_skips_optional_output_with_no_content() -> None:
    """An optional output file whose only resolved name is the shared time axis must be skipped.

    This is what lets a saving strategy always register an optional output file without every
    caller having to opt in/out depending on whether it actually saved that group's variables
    alongside the rest of its data.
    """
    strategy = _StubStrategy()
    output_file = OutputFile(name="solar_wind_indices", names_to_save=["Epoch", "Kp", "Dst"], save_incomplete=True)
    variables_dict: dict[InternalName, ep.Variable] = {
        "Epoch": ep.Variable(original_unit=ep.units.posixtime, data=np.array([1.0, 2.0]))
    }

    result = strategy.get_target_variables(output_file, variables_dict, None, None, None)

    assert result is None


@pytest.mark.standard
def test_get_target_variables_keeps_optional_output_with_partial_content() -> None:
    strategy = _StubStrategy()
    output_file = OutputFile(name="solar_wind_indices", names_to_save=["Epoch", "Kp", "Dst"], save_incomplete=True)
    variables_dict: dict[InternalName, ep.Variable] = {
        "Epoch": ep.Variable(original_unit=ep.units.posixtime, data=np.array([1.0, 2.0])),
        "Kp": ep.Variable(original_unit=u.dimensionless_unscaled, data=np.array([2.0, 3.0])),
    }

    result = strategy.get_target_variables(output_file, variables_dict, None, None, None)

    assert result is not None
    assert set(result.keys()) == {"Epoch", "Kp", "Dst"}
    assert result["Dst"].get_data().size == 0


@pytest.mark.standard
def test_get_all_standard_names() -> None:
    strategy = _StubStrategy(
        output_files=[
            OutputFile(name="rb", names_to_save=["Epoch", "FEDU"]),
            OutputFile(name="pos", names_to_save=["Position"]),
        ]
    )
    names = strategy.get_all_standard_names()
    # GFZStandard standard names for those internal names
    assert "time" in names
    assert "xGEO" in names


@pytest.mark.minimal
@pytest.mark.standard
def test_merge_non_overlapping_appends() -> None:
    strategy = _StubStrategy()
    merged = strategy._merge_and_sort_data(
        {"time": np.array([1.0, 2.0, 3.0])},
        {"Epoch": np.array([4.0, 5.0])},
    )
    np.testing.assert_array_equal(merged["Epoch"], [1.0, 2.0, 3.0, 4.0, 5.0])


@pytest.mark.minimal
@pytest.mark.standard
def test_merge_duplicate_epoch_replaced_by_new() -> None:
    strategy = _StubStrategy()
    # 2.0 and 3.0 overlap → new values replace old ones
    merged = strategy._merge_and_sort_data(
        {"time": np.array([1.0, 2.0, 3.0])},
        {"Epoch": np.array([2.0, 3.0, 4.0])},
    )
    np.testing.assert_array_equal(merged["Epoch"], [1.0, 2.0, 3.0, 4.0])


@pytest.mark.minimal
@pytest.mark.standard
def test_merge_result_sorted_ascending() -> None:
    strategy = _StubStrategy()
    # New data lies before existing → result must be sorted
    merged = strategy._merge_and_sort_data(
        {"time": np.array([3.0, 4.0, 5.0])},
        {"Epoch": np.array([1.0, 2.0])},
    )
    np.testing.assert_array_equal(merged["Epoch"], [1.0, 2.0, 3.0, 4.0, 5.0])


@pytest.mark.minimal
@pytest.mark.standard
def test_merge_key_only_in_existing() -> None:
    strategy = _StubStrategy()
    merged = strategy._merge_and_sort_data(
        {"time": np.array([1.0, 2.0]), "geo_alt": np.array([100.0, 200.0])},
        {"Epoch": np.array([3.0])},
    )
    assert "Position_geo_alt" in merged


@pytest.mark.minimal
@pytest.mark.standard
def test_merge_key_only_in_new() -> None:
    strategy = _StubStrategy()
    merged = strategy._merge_and_sort_data(
        {"time": np.array([1.0, 2.0])},
        {"Epoch": np.array([3.0]), "Position_geo_alt": np.array([300.0])},
    )
    assert "Position_geo_alt" in merged
    np.testing.assert_array_equal(merged["Position_geo_alt"], [300.0])


@pytest.mark.minimal
@pytest.mark.standard
def test_merge_metadata_combined() -> None:
    strategy = _StubStrategy()
    merged = strategy._merge_and_sort_data(
        {"metadata": {"source": "old"}, "time": np.array([1.0])},
        {"metadata": {"instrument": "EPT"}, "Epoch": np.array([2.0])},
    )
    assert merged["metadata"]["source"] == "old"
    assert merged["metadata"]["instrument"] == "EPT"


@pytest.mark.minimal
@pytest.mark.standard
def test_merge_column_vector_normalized() -> None:
    """A (N, 1) Epoch column vector is treated as 1-D after normalization."""
    strategy = _StubStrategy()
    merged = strategy._merge_and_sort_data(
        {"time": np.array([[1.0], [2.0]])},  # shape (2, 1)
        {"Epoch": np.array([3.0])},
    )
    assert merged["Epoch"].ndim == 1
    np.testing.assert_array_equal(merged["Epoch"], [1.0, 2.0, 3.0])


@pytest.mark.minimal
@pytest.mark.standard
def test_repr_returns_string() -> None:
    strategy = _StubStrategy()
    result = repr(strategy)
    assert isinstance(result, str)
    assert "_StubStrategy" in result


# ── _merge_and_sort_data: data alignment and errors ───────────────────────────


@pytest.mark.standard
def test_merge_replaces_overlapping_values_of_time_dependent_variables() -> None:
    strategy = _StubStrategy()
    merged = strategy._merge_and_sort_data(
        {"time": np.array([1.0, 2.0, 3.0]), "Flux": np.array([[10.0], [20.0], [30.0]])},
        {"Epoch": np.array([3.0, 4.0]), "FEDU": np.array([[33.0], [40.0]])},
    )
    np.testing.assert_array_equal(merged["Epoch"], [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(merged["FEDU"], [10.0, 20.0, 33.0, 40.0])


@pytest.mark.standard
@pytest.mark.xfail(
    reason="new data is inserted as one block at the position of its first time, so interleaved times end up unsorted",
    strict=True,
)
def test_merge_interleaved_times_are_sorted() -> None:
    strategy = _StubStrategy()
    merged = strategy._merge_and_sort_data(
        {"time": np.array([1.0, 3.0, 5.0])},
        {"Epoch": np.array([2.0, 4.0])},
    )
    np.testing.assert_array_equal(merged["Epoch"], [1.0, 2.0, 3.0, 4.0, 5.0])


@pytest.mark.standard
def test_merge_rejects_unknown_existing_variable() -> None:
    strategy = _StubStrategy()
    with pytest.raises(ValueError, match="internal name for variable: not_a_standard_name"):
        strategy._merge_and_sort_data(
            {"time": np.array([1.0]), "not_a_standard_name": np.array([1.0])},
            {"Epoch": np.array([2.0])},
        )


@pytest.mark.standard
@pytest.mark.parametrize(
    ("existing_flux", "new_flux", "match"),
    [
        (np.ones((2, 3, 4)), np.ones((1, 3)), "ndim mismatch"),
        (np.ones((2, 3)), np.ones((1, 4)), "shape mismatch"),
    ],
)
def test_merge_rejects_incompatible_shapes(existing_flux: np.ndarray, new_flux: np.ndarray, match: str) -> None:
    strategy = _StubStrategy()
    with pytest.raises(ValueError, match=match):
        strategy._merge_and_sort_data(
            {"time": np.array([1.0, 2.0]), "Flux": existing_flux},
            {"Epoch": np.array([3.0]), "FEDU": new_flux},
        )


@pytest.mark.standard
def test_merge_rejects_duplicate_times_in_new_data() -> None:
    strategy = _StubStrategy()
    with pytest.raises(ValueError, match="not unique"):
        strategy._merge_and_sort_data(
            {"time": np.array([1.0])},
            {"Epoch": np.array([2.0, 2.0])},
        )


@pytest.mark.standard
@pytest.mark.parametrize("existing_key", ["FEDU", "Flux"])  # metadata loaded from a file uses standard names
def test_merge_unions_source_files_of_appended_variables(existing_key: str) -> None:
    strategy = _StubStrategy()
    merged = strategy._merge_and_sort_data(
        {"time": np.array([1.0]), "metadata": {existing_key: {"source_files": ["a.cdf", "b.cdf"]}}},
        {"Epoch": np.array([2.0]), "metadata": {"FEDU": {"source_files": ["b.cdf", "c.cdf"], "unit": "x"}}},
    )
    assert merged["metadata"]["FEDU"] == {"source_files": ["a.cdf", "b.cdf", "c.cdf"], "unit": "x"}


@pytest.mark.standard
def test_merge_keeps_metadata_when_only_one_side_has_it() -> None:
    strategy = _StubStrategy()
    merged = strategy._merge_and_sort_data(
        {"time": np.array([1.0]), "metadata": {"source": "old"}},
        {"Epoch": np.array([2.0])},
    )
    assert merged["metadata"] == {"source": "old"}


@pytest.mark.standard
def test_merge_combines_global_metadata() -> None:
    strategy = _StubStrategy()
    merged = strategy._merge_and_sort_data(
        {"time": np.array([1.0]), "global_metadata": {"source_files": ["a.cdf"]}},
        {"Epoch": np.array([2.0]), "global_metadata": {"source_files": ["b.cdf"]}},
    )
    assert "global_metadata" in merged


# ── append_data ───────────────────────────────────────────────────────────────


def _save_h5(strategy: _StubStrategy, path: Path, epoch: list[float], flux: list[float]) -> None:
    ep.utils.write_h5_file(
        path,
        {"Epoch": np.array(epoch), "FEDU": np.array(flux)[:, np.newaxis], "metadata": {}},
        strategy.data_standard,
    )


@pytest.mark.minimal
@pytest.mark.standard
def test_append_data_merges_into_existing_file(tmp_path: Path) -> None:
    strategy = _StubStrategy()
    path = tmp_path / "out.h5"
    _save_h5(strategy, path, [1.0, 2.0], [10.0, 20.0])

    strategy.append_data(path, {"Epoch": np.array([2.0, 3.0]), "FEDU": np.array([[22.0], [30.0]]), "metadata": {}})

    loaded = ep.utils.load_h5_data(path)
    np.testing.assert_array_equal(np.ravel(loaded["time"]), [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(np.ravel(loaded["Flux"]), [10.0, 22.0, 30.0])
    assert [p.name for p in tmp_path.iterdir()] == ["out.h5"]  # no temporary file left behind


@pytest.mark.standard
def test_append_data_requires_existing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        _StubStrategy().append_data(tmp_path / "missing.h5", {"Epoch": np.array([1.0])})


@pytest.mark.standard
def test_append_data_without_new_times_leaves_file_untouched(tmp_path: Path) -> None:
    path = tmp_path / "out.h5"
    path.write_bytes(b"not read")
    new_data = {"Epoch": np.array([])}

    assert _StubStrategy().append_data(path, new_data) is new_data
    assert path.read_bytes() == b"not read"


@pytest.mark.standard
def test_append_data_rejects_netcdf_without_unlimited_time(tmp_path: Path) -> None:
    import netCDF4  # noqa: PLC0415

    path = tmp_path / "out.nc"
    with netCDF4.Dataset(path, "w") as file:
        file.createDimension("Epoch", 2)

    with pytest.raises(ValueError, match="unlimited 'Epoch' dimension"):
        _StubStrategy().append_data(path, {"Epoch": np.array([3.0])})


@pytest.mark.standard
def test_append_data_removes_temporary_file_when_writing_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import el_paso.saving_strategy as saving_strategy_module  # noqa: PLC0415

    strategy = _StubStrategy()
    path = tmp_path / "out.h5"
    _save_h5(strategy, path, [1.0], [10.0])
    original = path.read_bytes()

    def failing_writer(file_path: Path, *_args: object) -> None:
        file_path.write_bytes(b"partial")
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setitem(saving_strategy_module._writers, ".h5", failing_writer)

    with pytest.raises(OSError, match="disk full"):
        strategy.append_data(path, {"Epoch": np.array([2.0]), "FEDU": np.array([[20.0]]), "metadata": {}})

    assert [p.name for p in tmp_path.iterdir()] == ["out.h5"]
    assert path.read_bytes() == original


# ── get_target_variables ──────────────────────────────────────────────────────


def _epoch_and_kp() -> dict[InternalName, ep.Variable]:
    return {
        "Epoch": ep.Variable(original_unit=ep.units.posixtime, data=np.array([0.0, 100.0, 200.0])),
        "Kp": ep.Variable(original_unit=u.dimensionless_unscaled, data=np.array([1.0, 2.0, 3.0])),
    }


@pytest.mark.standard
def test_get_target_variables_without_names_saves_everything_truncated() -> None:
    from datetime import datetime, timezone  # noqa: PLC0415

    strategy = _StubStrategy()
    variables = _epoch_and_kp()
    start = datetime.fromtimestamp(50.0, tz=timezone.utc)
    end = datetime.fromtimestamp(250.0, tz=timezone.utc)

    result = strategy.get_target_variables(OutputFile("all", []), variables, variables["Epoch"], start, end)

    assert result is not None
    assert set(result) == {"Epoch", "Kp"}
    np.testing.assert_allclose(result["Epoch"].get_data(ep.units.posixtime), [100.0, 200.0])
    np.testing.assert_array_equal(result["Kp"].get_data(), [2.0, 3.0])
    # the input is deep-copied, not truncated in place
    assert variables["Epoch"].get_data().size == 3


@pytest.mark.standard
def test_get_target_variables_returns_none_for_missing_required_variable() -> None:
    strategy = _StubStrategy()
    output_file = OutputFile("indices", ["Epoch", "Kp", "Dst"])

    assert strategy.get_target_variables(output_file, _epoch_and_kp(), None, None, None) is None


@pytest.mark.standard
def test_get_target_variables_fills_missing_optional_variable_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    strategy = _StubStrategy()
    output_file = OutputFile("indices", ["Epoch", "Kp", "Dst"], save_incomplete=True)

    result = strategy.get_target_variables(output_file, _epoch_and_kp(), None, None, None)

    assert result is not None
    assert result["Dst"].get_data().size == 0
    assert "Could not find target variable(s) Dst" in caplog.text
