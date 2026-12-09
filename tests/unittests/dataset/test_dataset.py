# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import pathlib
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING
from unittest import mock

import el_paso as ep
import numpy as np
import pytest
from astropy import units as u
from el_paso.dataset import DataSet, GFZDataSet
from el_paso.dataset.dataset import _describe_difference
from el_paso.dataset.utils import is_xr_variable, python2matlab
from el_paso.one_of import alternatives_of

if TYPE_CHECKING:
    from pathlib import Path

    from el_paso.typing import DataStandard, InternalName, MFSFormats


def _mock_monthly_variables() -> dict[InternalName, ep.Variable]:
    """Create mocked monthly product variables without running processing code."""
    time_size = 144
    energy_size = 3
    alpha_size = 4

    start_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
    datetimes = [start_time + i * np.timedelta64(6000, "s") for i in range(time_size)]
    epoch = np.array([python2matlab(i) for i in datetimes])

    variables: dict[InternalName, ep.Variable] = {
        "Epoch": ep.Variable(original_unit=ep.units.datenum, data=epoch),
        "FEDU": ep.Variable(
            original_unit=(u.cm**2 * u.s * u.sr * u.keV) ** (-1),
            data=np.arange(time_size * energy_size * alpha_size, dtype=float).reshape(
                time_size,
                energy_size,
                alpha_size,
            ),
        ),
        "Alpha_Eq": ep.Variable(original_unit=u.deg, data=np.full((time_size, alpha_size), 45.0)),
        "Energy_FEDU": ep.Variable(
            original_unit=u.MeV,
            data=np.tile(np.asarray([0.5, 1.0, 2.0]), (time_size, 1)),
        ),
        "Alpha": ep.Variable(
            original_unit=u.deg,
            data=np.tile(np.asarray([10.0, 30.0, 60.0, 90.0]), (time_size, 1)),
        ),
        "B_Calc": ep.Variable(original_unit=u.nT, data=np.full(time_size, 75.0)),
        "B_Eq": ep.Variable(original_unit=u.nT, data=np.full(time_size, 50.0)),
        "InvK": ep.Variable(
            original_unit=ep.units.RE * u.G**0.5,
            data=np.full((time_size, alpha_size), 1.5),
        ),
        "InvMu": ep.Variable(
            original_unit=u.MeV / u.G,
            data=np.full((time_size, energy_size, alpha_size), 2.5),
        ),
        "Position": ep.Variable(
            original_unit=ep.units.RE,
            data=np.arange(time_size * 3, dtype=float).reshape(time_size, 3),
        ),
        "PSD": ep.Variable(
            original_unit=(u.m * u.kg * u.m / u.s) ** (-3),
            data=np.full((time_size, energy_size, alpha_size), 3.5),
        ),
        "R_Eq": ep.Variable(original_unit=ep.units.RE, data=np.full(time_size, 6.0)),
        "MLT": ep.Variable(original_unit=u.hour, data=np.full(time_size, 12.0)),
        "L_m": ep.Variable(
            original_unit=u.dimensionless_unscaled,
            data=np.full((time_size, alpha_size), 4.5),
        ),
        "L_star": ep.Variable(
            original_unit=u.dimensionless_unscaled,
            data=np.full((time_size, alpha_size), 5.5),
        ),
    }

    for variable in variables.values():
        variable.metadata.source_files = ["mocked_input.cdf"]

    return variables


@pytest.fixture(params=["nc", "h5", "mat", "cdf"])
def mock_dataset(request, tmp_path: Path) -> DataSet:  # noqa: ANN001
    formats: MFSFormats = request.param

    variables = _mock_monthly_variables()
    start_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
    end_time = datetime(2013, 1, 2, tzinfo=timezone.utc)

    strategy = ep.saving_strategies.MonthlyRBStrategy(
        base_data_path=tmp_path,
        mission="GOES",
        satellite="primary",
        instrument="MAGED",
        mag_field="T89",
        file_format=formats,
        data_standard=ep.data_standards.GFZStandard(),
    )

    ep.save(
        variables,
        strategy,
        start_time=start_time,
        end_time=end_time,
        time_var=variables["Epoch"],
    )

    return DataSet(
        saving_strategy=strategy,
        start_time=start_time,
        end_time=end_time,
        preferred_extension=formats,
        verbose=True,
    )


@pytest.fixture
def gfz_dataset(tmp_path: Path) -> DataSet:
    variables = _mock_monthly_variables()
    start_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
    end_time = datetime(2013, 1, 2, tzinfo=timezone.utc)
    strategy = ep.saving_strategies.MonthlyRBStrategy(
        tmp_path,
        "TEST",
        "sat",
        "inst",
        "T89",
        data_standard=ep.data_standards.GFZStandard(),
        file_format="nc",
    )
    ep.save(variables, strategy, start_time=start_time, end_time=end_time, time_var=variables["Epoch"])
    return DataSet(saving_strategy=strategy, start_time=start_time, end_time=end_time, preferred_extension="nc")


@pytest.fixture
def prbem_dataset(tmp_path: Path) -> DataSet:
    variables = _mock_monthly_variables()
    start_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
    end_time = datetime(2013, 1, 2, tzinfo=timezone.utc)
    strategy = ep.saving_strategies.MonthlyRBStrategy(
        tmp_path,
        "TEST",
        "sat",
        "inst",
        "T89",
        data_standard=ep.data_standards.PRBEMStandard(),
        file_format="nc",
    )
    ep.save(variables, strategy, start_time=start_time, end_time=end_time, time_var=variables["Epoch"])
    return DataSet(saving_strategy=strategy, start_time=start_time, end_time=end_time, preferred_extension="nc")


@pytest.mark.minimal
@pytest.mark.standard
class TestDataSet:  # noqa: D101
    def test_init_datetime_timezone(self, mock_dataset: DataSet):
        """Test timezone handling for input datetimes."""
        assert mock_dataset._start_time.tzinfo == timezone.utc
        assert mock_dataset._end_time.tzinfo == timezone.utc

    def test_get_satellite_name(self, mock_dataset: DataSet):
        """Test get_satellite_name method."""
        assert mock_dataset.get_satellite_name() == "primary"

    def test_get_satellite_and_instrument_name(self, mock_dataset: DataSet):
        """Test get_satellite_and_instrument_name method."""
        assert mock_dataset.get_satellite_and_instrument_name() == "primary_MAGED"

    def test_get_print_name(self, mock_dataset: DataSet):
        """Test get_print_name method."""
        assert mock_dataset.get_print_name() == "primary MAGED"

    def test_getattr_with_valid_variable(self, mock_dataset: DataSet):
        """Test __getattr__ with a valid variable."""
        with mock.patch.object(mock_dataset, "_load_variable") as _:
            mock_dataset.Flux = np.array([1.0, 2.0, 3.0])
            result = mock_dataset.Flux
            assert isinstance(result, np.ndarray)
            assert (result == np.array([1.0, 2.0, 3.0])).all()

    def test_getattr_with_invalid_variable(self, mock_dataset: DataSet):
        """Test __getattr__ with an invalid variable."""
        with pytest.raises(AttributeError):
            _ = mock_dataset.NonExistentAttribute

    def test_getattr_with_similar_variable(self, mock_dataset: DataSet):
        """Test __getattr__ suggests similar variable name."""
        with pytest.raises(AttributeError) as e:
            _ = mock_dataset.Flx

        assert "Maybe you meant Flux?" in str(e.value)

    def test_computed_invv_variable(self, mock_dataset: DataSet):
        """Test computed InvV variable."""
        mock_dataset.InvK = np.array([[1.0, 2.0]])
        mock_dataset.InvMu = np.array([[0.1, 0.2], [0.3, 0.4]])

        mock_dataset._load_variable("InvV")

        expected = (
            mock_dataset.InvMu
            * (
                np.repeat(
                    mock_dataset.InvK[:, np.newaxis, :],
                    mock_dataset.InvMu.shape[1],
                    axis=1,
                )
                + 0.5
            )
            ** 2
        )
        np.testing.assert_array_equal(mock_dataset.InvV, expected)

    def test_computed_invv_variable_with_missing_invariants(self, mock_dataset: DataSet):
        """InvV should be empty, not raise, when InvK/InvMu are not available."""
        mock_dataset.InvK = np.asarray([])
        mock_dataset.InvMu = np.asarray([])

        mock_dataset._load_variable("InvV")

        assert len(mock_dataset.InvV) == 0

    def test_computed_p_variable(self, mock_dataset: DataSet):
        """Test computed P variable."""
        mock_dataset.MLT = np.array([0.0, 6.0, 12.0, 18.0])

        mock_dataset._load_variable("P")

        expected = ((mock_dataset.MLT + 12) / 12 * np.pi) % (2 * np.pi)
        np.testing.assert_array_equal(mock_dataset.P, expected)

    def test_loading_variable_from_skipped_output_file_does_not_clobber_shared_time(self, tmp_path: Path) -> None:
        """A variable from a skipped output file must not clobber "time"."""
        variables = _mock_monthly_variables()
        del variables["MLT"]  # "MLT" is the only variable GFZStrategy's "mlt" output file needs.

        start_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
        end_time = datetime(2013, 1, 2, tzinfo=timezone.utc)

        strategy = ep.saving_strategies.GFZStrategy(
            base_data_path=tmp_path,
            mission="GOES",
            satellite="primary",
            instrument="MAGED",
            mag_field="T89",
            data_standard=ep.data_standards.GFZStandard(),
        )
        ep.save(variables, strategy, start_time=start_time, end_time=end_time, time_var=variables["Epoch"])

        dataset = DataSet(saving_strategy=strategy, start_time=start_time, end_time=end_time, preferred_extension="mat")

        dataset._load_variable("time")
        loaded_time = np.array(dataset.time, copy=True)
        assert loaded_time.size > 0

        # "MLT" belongs to the "mlt" output file, which was never written because "MLT" is
        # missing from `variables`.
        dataset._load_variable("MLT")

        np.testing.assert_array_equal(dataset.time, loaded_time)

    def test_load_variable_real_file(self, mock_dataset: DataSet):
        mock_dataset._load_variable("alpha_local")

        assert hasattr(
            mock_dataset,
            "alpha_local",
        ), "Dataset should have 'alpha_local' attribute after loading."
        assert isinstance(
            mock_dataset.alpha_local,
            np.ndarray,
        ), "'alpha_local' should be a NumPy array."

    def test_datetime_access_with_missing_files_returns_empty_value(self, tmp_path: Path) -> None:
        strategy = ep.saving_strategies.MonthlyRBStrategy(
            base_data_path=tmp_path,
            mission="GOES",
            satellite="primary",
            instrument="MAGED",
            mag_field="T89",
            file_format="nc",
            data_standard=ep.data_standards.GFZStandard(),
        )
        start_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
        end_time = datetime(2013, 1, 2, tzinfo=timezone.utc)

        dataset = DataSet(strategy, start_time, end_time, verbose=False)

        assert dataset.datetime == []
        assert "datetime" in dataset.get_loaded_variables()

    def test_setattr_sets_standard_variable_without_file_loading(
        self,
        tmp_path: Path,
    ) -> None:
        strategy = ep.saving_strategies.MonthlyRBStrategy(
            base_data_path=tmp_path,
            mission="GOES",
            satellite="primary",
            instrument="MAGED",
            mag_field="T89",
            file_format="nc",
            data_standard=ep.data_standards.GFZStandard(),
        )
        start = datetime(2013, 1, 1, tzinfo=timezone.utc)
        end = datetime(2013, 1, 2, tzinfo=timezone.utc)

        dataset = DataSet(strategy, start, end, verbose=False)

        flux = np.array([[1.0, 2.0, 3.0]])
        dataset.Flux = flux

        np.testing.assert_array_equal(dataset.Flux, flux)

        with pytest.raises(
            AttributeError,
            match="Cannot set attribute 'NonExistentVariable'. It is not part of .",  # noqa: RUF043
        ):
            dataset.NonExistentVariable = 1

        with pytest.raises(
            AttributeError,
            match="Cannot set attribute 'flux'. Maybe you meant 'Flux'?",  # noqa: RUF043
        ):
            dataset.flux = 1

    def test_setattr_overrides_file_loaded_standard_variable(
        self,
        mock_dataset: DataSet,
    ) -> None:
        mock_dataset.load("Flux")

        loaded_flux = mock_dataset.Flux.copy()
        replacement_flux = np.full_like(loaded_flux, 42.0)

        mock_dataset.Flux = replacement_flux

        np.testing.assert_array_equal(mock_dataset.Flux, replacement_flux)

    def test_all_variables_in_dir(self, mock_dataset: DataSet):
        # Loading one variable eagerly loads every variable that shares its output file, but a
        # strategy may split its variables across multiple output files, so load one
        # representative variable per output file.
        strategy = mock_dataset.saving_strategy
        for output_file in strategy.output_files:
            # Pick a name unique to this output file: shared names (e.g. "Epoch") resolve back
            # to whichever output file lists them first, not necessarily this one.
            for name in output_file.names_to_save:
                internal_name = alternatives_of(name)[0]
                standard_name = strategy.data_standard.get_standard_name(internal_name)
                if strategy.get_output_file(standard_name=standard_name) is output_file:
                    mock_dataset._load_variable(standard_name)
                    break

        for standard_name in strategy.get_all_standard_names():
            assert standard_name in mock_dataset.__dir__()

    def test_accessing_second_variable_does_not_reload_file(
        self,
        mock_dataset: DataSet,
        caplog: pytest.LogCaptureFixture,
    ):
        with caplog.at_level(logging.INFO):
            _ = mock_dataset.energy_channels

        assert "/GOES/primary/maged/primary_maged_20130101to20130131_T89" in caplog.text

        log_count_after_first_load = caplog.text.count("/GOES/primary/maged/primary_maged_20130101to20130131_T89")

        with (
            caplog.at_level(logging.INFO),
            mock.patch.object(
                mock_dataset,
                "_load_variable",
                wraps=mock_dataset._load_variable,
            ) as mock_load,
        ):
            _ = [getattr(mock_dataset, var) for var in mock_dataset.get_loaded_variables()]

            assert mock_load.call_count == 0, (
                "_load_variable should not be called again, variables was already loaded on first access"
            )

            assert (
                caplog.text.count("/GOES/primary/maged/primary_maged_20130101to20130131_T89")
                == log_count_after_first_load
            ), "File should not have been loaded again"

    def test_usable_without_context_manager(self, mock_dataset: DataSet):
        """Direct usage (no `with`, no explicit close()) keeps working unchanged."""
        mock_dataset.load("Flux")

        assert isinstance(mock_dataset.Flux, np.ndarray)
        assert mock_dataset.get_satellite_name() == "primary"
        mock_dataset.close()

    def test_context_manager_closes_open_resources(self, mock_dataset: DataSet):
        """Exiting a `with` block closes every open lazy file handle."""
        with mock_dataset as ds:
            assert ds is mock_dataset
            ds.load("Flux")
            if mock_dataset._preferred_ext == "nc":
                assert ds._open_resources, "Lazy .nc loading should track its open file handles"

        assert mock_dataset._open_resources == []

    def test_context_manager_keeps_loaded_data_accessible_after_exit(self, mock_dataset: DataSet):
        """Already-loaded variables stay readable after the `with` block exits."""
        with mock_dataset as ds:
            ds.load("Flux")
            loaded_flux = ds.Flux.copy()

        np.testing.assert_array_equal(mock_dataset.Flux, loaded_flux)

    def test_close_is_idempotent(self, mock_dataset: DataSet):
        """Calling close() multiple times does not raise."""
        mock_dataset.load("Flux")
        mock_dataset.close()
        mock_dataset.close()

        assert mock_dataset._open_resources == []

    def test_close_materializes_still_lazy_variables(self, mock_dataset: DataSet):
        """After close(), no loaded variable is still backed lazily by the file.

        Loading "Flux" also caches every other variable found in the same file (e.g.
        "alpha_local") as a lazy `xr.Variable`. Accessing such a variable for the first
        time after close() would otherwise silently reopen the file through xarray's
        caching file manager, bypassing `_open_resources` entirely.
        """
        mock_dataset.load("Flux")
        mock_dataset.close()

        raw_dict = object.__getattribute__(mock_dataset, "__dict__")
        for var_name in mock_dataset.get_loaded_variables():
            raw_value = raw_dict[var_name]
            assert not is_xr_variable(raw_value), f"'{var_name}' is still a lazy xr.Variable after close()"
            assert not (isinstance(raw_value, list) and raw_value and is_xr_variable(raw_value[0])), (
                f"'{var_name}' is still a list of lazy xr.Variable chunks after close()"
            )

    def test_overwrite_raises_permission_error_while_dataset_still_open(self, mock_dataset: DataSet):
        """Rewriting the backing `.nc` file while a dataset still holds it open fails.

        This documents the failure mode `close()` addresses: closing the dataset first
        releases the file so the write succeeds.
        """
        if mock_dataset._preferred_ext != "nc":
            pytest.skip("File-locking behavior is specific to the .nc backend.")

        mock_dataset.load("Flux")

        overwrite_variables = _mock_monthly_variables()
        save_kwargs = {
            "start_time": mock_dataset._start_time,
            "end_time": mock_dataset._end_time,
            "time_var": overwrite_variables["Epoch"],
        }

        with pytest.raises(PermissionError):
            ep.save(overwrite_variables, mock_dataset.saving_strategy, **save_kwargs)

        mock_dataset.close()

        ep.save(overwrite_variables, mock_dataset.saving_strategy, **save_kwargs)

    def test_overwrite_succeeds_after_close_even_after_accessing_new_variable(self, mock_dataset: DataSet):
        """Closing, then accessing a cached-but-unread variable, must not reopen the file.

        Before the fix, the first access to "alpha_local" after close() reopened the
        file outside of close()'s tracking, so overwriting it afterwards failed.
        """
        if mock_dataset._preferred_ext != "nc":
            pytest.skip("Lazy-loading reopen behavior is specific to the .nc backend.")

        mock_dataset.load("Flux")
        mock_dataset.close()

        _ = mock_dataset.alpha_local  # first-ever access, after close()

        mock_dataset.close()

        overwrite_variables = _mock_monthly_variables()
        ep.save(
            overwrite_variables,
            mock_dataset.saving_strategy,
            start_time=mock_dataset._start_time,
            end_time=mock_dataset._end_time,
            time_var=overwrite_variables["Epoch"],
        )

    def test_context_manager_propagates_exceptions(self, mock_dataset: DataSet):
        """Exceptions raised inside a `with` block propagate, after closing."""

        def _load_then_raise() -> None:
            with mock_dataset as ds:
                ds.load("Flux")
                raise ValueError("boom")  # noqa: EM101

        with pytest.raises(ValueError, match="boom"):
            _load_then_raise()

        assert mock_dataset._open_resources == []


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("file_format", ["nc", "h5", "cdf", "mat"])
def test_dataset_equality_rejects_data_saved_with_different_standards(tmp_path: Path, file_format: MFSFormats) -> None:
    variables = _mock_monthly_variables()
    start_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
    end_time = datetime(2013, 1, 2, tzinfo=timezone.utc)

    gfz_strategy = ep.saving_strategies.MonthlyRBStrategy(
        base_data_path=tmp_path / "gfz",
        mission="GOES",
        satellite="primary",
        instrument="MAGED",
        mag_field="T89",
        file_format=file_format,
        data_standard=ep.data_standards.GFZStandard(),
    )
    prbem_strategy = ep.saving_strategies.MonthlyRBStrategy(
        base_data_path=tmp_path / "prbem",
        mission="GOES",
        satellite="primary",
        instrument="MAGED",
        mag_field="T89",
        file_format=file_format,
        data_standard=ep.data_standards.PRBEMStandard(),
    )

    for strategy in (gfz_strategy, prbem_strategy):
        ep.save(variables, strategy, start_time=start_time, end_time=end_time, time_var=variables["Epoch"])

    gfz_dataset = DataSet(
        saving_strategy=gfz_strategy,
        start_time=start_time,
        end_time=end_time,
        preferred_extension=file_format,
        verbose=False,
    )
    prbem_dataset = DataSet(
        saving_strategy=prbem_strategy,
        start_time=start_time,
        end_time=end_time,
        preferred_extension=file_format,
        verbose=False,
    )

    gfz_dataset.load(gfz_strategy.data_standard.get_standard_name("FEDU"))
    prbem_dataset.load(prbem_strategy.data_standard.get_standard_name("FEDU"))

    assert "Flux" in gfz_dataset.get_loaded_variables()
    assert "FEDU" in prbem_dataset.get_loaded_variables()
    assert gfz_dataset != prbem_dataset
    with pytest.raises(AssertionError, match="Data standards are different"):
        gfz_dataset.assert_equal(prbem_dataset)


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("file_format", ["nc", "h5", "cdf", "mat"])
def test_comparison_loads_all_strategy_variables(tmp_path: Path, file_format: MFSFormats) -> None:
    """After == comparison every standard-name variable must be in get_loaded_variables()."""
    variables = _mock_monthly_variables()
    start_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
    end_time = datetime(2013, 1, 2, tzinfo=timezone.utc)

    strategy = ep.saving_strategies.MonthlyRBStrategy(
        base_data_path=tmp_path,
        mission="GOES",
        satellite="primary",
        instrument="MAGED",
        mag_field="T89",
        file_format=file_format,
        data_standard=ep.data_standards.GFZStandard(),
    )
    ep.save(variables, strategy, start_time=start_time, end_time=end_time, time_var=variables["Epoch"])

    ds1 = DataSet(
        saving_strategy=strategy,
        start_time=start_time,
        end_time=end_time,
        preferred_extension=file_format,
        verbose=False,
    )
    ds2 = DataSet(
        saving_strategy=strategy,
        start_time=start_time,
        end_time=end_time,
        preferred_extension=file_format,
        verbose=False,
    )

    assert [v for v in ds1.get_loaded_variables() if v != "metadata"] == [], (
        "No data variables should be loaded before comparison"
    )

    _ = ds1 == ds2

    loaded = set(ds1.get_loaded_variables())
    expected = set(strategy.get_all_standard_names())
    assert expected.issubset(loaded), f"Variables not loaded after comparison: {expected - loaded}"


@pytest.mark.minimal
@pytest.mark.standard
def test_comparison_without_computed_property_inputs(tmp_path: Path) -> None:
    """Comparison must not fail for strategies lacking MLT/InvMu, the inputs of P and InvV."""
    start_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
    end_time = datetime(2013, 1, 2, tzinfo=timezone.utc)

    time_var = ep.Variable(
        data=np.asarray([start_time.timestamp(), start_time.timestamp() + 3600]), original_unit=ep.units.posixtime
    )
    variables: dict[InternalName, ep.Variable] = {
        "Epoch": time_var,
        "Alpha": ep.Variable(data=np.tile([30.0, 60.0], (2, 1)), original_unit=u.deg),
        "LCDS": ep.Variable(data=np.asarray([[6.0, 6.5], [6.2, np.inf]]), original_unit=u.dimensionless_unscaled),
        "InvK": ep.Variable(data=np.asarray([[0.1, 0.02], [0.1, np.nan]]), original_unit=u.R_earth * u.nT**0.5),
    }

    strategy = ep.saving_strategies.LCDSStrategy(tmp_path, "T89", ep.data_standards.GFZStandard(), "nc")
    ep.save(variables, strategy, start_time=start_time, end_time=end_time, time_var=time_var)

    ds1 = DataSet(saving_strategy=strategy, start_time=start_time, end_time=end_time, verbose=False)
    ds2 = DataSet(saving_strategy=strategy, start_time=start_time, end_time=end_time, verbose=False)

    ds1.assert_equal(ds2)
    assert len(ds1.P) == 0
    assert len(ds1.InvV) == 0


@pytest.mark.minimal
@pytest.mark.standard
def test_get_print_name_of_strategy_without_satellite(tmp_path: Path) -> None:
    """The LCDS strategy has no satellite or instrument; its datasets are named "LCDS"."""
    strategy = ep.saving_strategies.LCDSStrategy(tmp_path, "T89", ep.data_standards.GFZStandard(), "nc")
    start_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
    end_time = datetime(2013, 1, 2, tzinfo=timezone.utc)

    dataset = DataSet(saving_strategy=strategy, start_time=start_time, end_time=end_time, verbose=False)

    assert dataset.get_print_name() == "LCDS"


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("file_format", ["nc", "h5", "cdf", "mat"])
@pytest.mark.parametrize("data_standard", [ep.data_standards.PRBEMStandard, ep.data_standards.GFZStandard])
def test_dataset_equality_accepts_data_saved_with_different_strategies_but_same_standards(
    tmp_path: Path, file_format: MFSFormats, data_standard: type[DataStandard]
) -> None:
    variables = _mock_monthly_variables()
    start_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
    end_time = datetime(2013, 1, 2, tzinfo=timezone.utc)

    gfz_strategy = ep.saving_strategies.GFZStrategy(
        base_data_path=tmp_path / "gfz",
        mission="GOES",
        satellite="primary",
        instrument="MAGED",
        mag_field="T89",
        data_standard=data_standard(),
    )
    mfs_strategy = ep.saving_strategies.MonthlyRBStrategy(
        base_data_path=tmp_path / "prbem",
        mission="GOES",
        satellite="primary",
        instrument="MAGED",
        mag_field="T89",
        file_format=file_format,
        data_standard=data_standard(),
    )

    for strategy in (gfz_strategy, mfs_strategy):
        ep.save(variables, strategy, start_time=start_time, end_time=end_time, time_var=variables["Epoch"])

    gfz_strategy_dataset = DataSet(
        saving_strategy=gfz_strategy,
        start_time=start_time,
        end_time=end_time,
        preferred_extension=file_format,
        verbose=False,
    )
    mfs_strategy_dataset = DataSet(
        saving_strategy=mfs_strategy,
        start_time=start_time,
        end_time=end_time,
        preferred_extension=file_format,
        verbose=False,
    )

    assert gfz_strategy_dataset.datetime == mfs_strategy_dataset.datetime

    gfz_strategy_dataset.load(gfz_strategy.data_standard.get_standard_name("FEDU"))
    mfs_strategy_dataset.load(mfs_strategy.data_standard.get_standard_name("FEDU"))

    assert gfz_strategy.data_standard.get_standard_name("FEDU") in gfz_strategy_dataset.get_loaded_variables()
    assert mfs_strategy.data_standard.get_standard_name("FEDU") in mfs_strategy_dataset.get_loaded_variables()
    gfz_strategy_dataset.assert_equal(mfs_strategy_dataset)
    assert gfz_strategy_dataset == mfs_strategy_dataset


@pytest.mark.minimal
@pytest.mark.standard
def test_loading_variable_from_missing_file_keeps_loaded_epoch(tmp_path: Path) -> None:
    """A variable whose output file was not written must not blank variables loaded from other files."""
    variables = _mock_monthly_variables()  # no InvMu_obs, so the GFZ real_invmu_and_alpha file is not written
    start_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
    end_time = datetime(2013, 1, 2, tzinfo=timezone.utc)
    strategy = ep.saving_strategies.GFZStrategy(
        base_data_path=tmp_path, mission="GOES", satellite="primary", instrument="MAGED", mag_field="T89"
    )
    ep.save(variables, strategy, start_time=start_time, end_time=end_time, time_var=variables["Epoch"])

    dataset = DataSet(saving_strategy=strategy, start_time=start_time, end_time=end_time, verbose=False)
    epoch_name = strategy.data_standard.get_standard_name("Epoch")
    epoch = getattr(dataset, epoch_name).copy()
    assert epoch.size > 0

    assert getattr(dataset, strategy.data_standard.get_standard_name("InvMu_obs")).size == 0
    np.testing.assert_array_equal(getattr(dataset, epoch_name), epoch)


@pytest.mark.minimal
@pytest.mark.standard
def test_variable_missing_from_standard_is_loaded_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A variable in the saved file which is not part of the data standard is loaded and logged, not rejected."""
    import netCDF4 as nC  # noqa: PLC0415

    variables = _mock_monthly_variables()
    start_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
    end_time = datetime(2013, 1, 2, tzinfo=timezone.utc)
    strategy = ep.saving_strategies.MonthlyRBStrategy(
        tmp_path, "GOES", "primary", "MAGED", "T89", data_standard=ep.data_standards.GFZStandard(), file_format="nc"
    )
    ep.save(variables, strategy, start_time=start_time, end_time=end_time, time_var=variables["Epoch"])

    # emulate a file written with a newer data standard by appending a variable unknown to this one
    nc_file = next(tmp_path.rglob("*.nc"))
    with nC.Dataset(nc_file, "a") as file:
        time_name = next(iter(file.variables))
        extra = file.createVariable("NEW_UNKNOWN_VAR", "f8", file.variables[time_name].dimensions)
        extra[:] = 42.0

    dataset = DataSet(saving_strategy=strategy, start_time=start_time, end_time=end_time, verbose=False)

    with caplog.at_level(logging.WARNING):
        assert dataset.datetime
        loaded = dataset.NEW_UNKNOWN_VAR

    assert "NEW_UNKNOWN_VAR" in caplog.text
    assert np.all(loaded == 42.0)
    assert "NEW_UNKNOWN_VAR" not in dataset.get_loaded_variables()

    with pytest.raises(AttributeError, match="Cannot set attribute"):
        dataset.NEW_UNKNOWN_VAR_2 = 1


@pytest.mark.minimal
@pytest.mark.standard
def test_close_materializes_variables_missing_from_standard(tmp_path: Path) -> None:
    """close() also releases lazy variables that are not part of the data standard.

    Such variables are stored on the dataset without being listed in
    `possible_variables`, so close() must not rely on that list alone. Otherwise the
    first access after close() reopens the file and blocks overwriting it.
    """
    import netCDF4 as nC  # noqa: PLC0415

    variables = _mock_monthly_variables()
    start_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
    end_time = datetime(2013, 1, 2, tzinfo=timezone.utc)
    strategy = ep.saving_strategies.MonthlyRBStrategy(
        tmp_path, "GOES", "primary", "MAGED", "T89", data_standard=ep.data_standards.GFZStandard(), file_format="nc"
    )
    ep.save(variables, strategy, start_time=start_time, end_time=end_time, time_var=variables["Epoch"])

    nc_file = next(tmp_path.rglob("*.nc"))
    with nC.Dataset(nc_file, "a") as file:
        time_name = next(iter(file.variables))
        extra = file.createVariable("NEW_UNKNOWN_VAR", "f8", file.variables[time_name].dimensions)
        extra[:] = 42.0

    dataset = DataSet(saving_strategy=strategy, start_time=start_time, end_time=end_time, verbose=False)
    dataset.load("Flux")  # also caches NEW_UNKNOWN_VAR lazily, without reading it
    dataset.close()

    assert not is_xr_variable(object.__getattribute__(dataset, "__dict__")["NEW_UNKNOWN_VAR"])
    assert np.all(dataset.NEW_UNKNOWN_VAR == 42.0)

    ep.save(variables, strategy, start_time=start_time, end_time=end_time, time_var=variables["Epoch"])


_PROCESSED = pathlib.Path(__file__).parent.parent.parent / "system" / "data" / "processed"
_ECT_START = datetime(2017, 9, 8, tzinfo=timezone.utc)
_ECT_END = _ECT_START + timedelta(days=0.4, seconds=-1)


@pytest.mark.minimal
@pytest.mark.standard
def test_dataset_equals_gfz_dataset_on_ect_combined() -> None:
    """DataSet and GFZDataSet loaded from the same file must compare equal."""
    strategy = ep.saving_strategies.MonthlyRBStrategy(
        _PROCESSED,
        "RBSP",
        "rbspa",
        "ect_combined",
        "T89",
        data_standard=ep.data_standards.GFZStandard(),
        file_format="nc",
    )
    base_ds = DataSet(saving_strategy=strategy, start_time=_ECT_START, end_time=_ECT_END, verbose=False)
    gfz_ds = GFZDataSet(saving_strategy=strategy, start_time=_ECT_START, end_time=_ECT_END, verbose=False)

    assert base_ds == gfz_ds


@pytest.mark.minimal
@pytest.mark.standard
def test_gfz_epoch_resolves_to_time(gfz_dataset: DataSet) -> None:
    result = gfz_dataset.get_by_internal_name("Epoch")
    np.testing.assert_array_equal(result, gfz_dataset.time)


@pytest.mark.minimal
@pytest.mark.standard
def test_gfz_fedu_resolves_to_flux(gfz_dataset: DataSet) -> None:
    result = gfz_dataset.get_by_internal_name("FEDU")
    np.testing.assert_array_equal(result, gfz_dataset.Flux)


@pytest.mark.minimal
@pytest.mark.standard
def test_gfz_r_eq_resolves_to_r0(gfz_dataset: DataSet) -> None:
    result = gfz_dataset.get_by_internal_name("R_Eq")
    np.testing.assert_array_equal(result, gfz_dataset.R0)


@pytest.mark.minimal
@pytest.mark.standard
def test_gfz_l_star_resolves_to_lstar(gfz_dataset: DataSet) -> None:
    result = gfz_dataset.get_by_internal_name("L_star")
    np.testing.assert_array_equal(result, gfz_dataset.Lstar)


@pytest.mark.minimal
@pytest.mark.standard
def test_gfz_energy_fedu_resolves_to_energy_channels(gfz_dataset: DataSet) -> None:
    result = gfz_dataset.get_by_internal_name("Energy_FEDU")
    np.testing.assert_array_equal(result, gfz_dataset.energy_channels)


@pytest.mark.minimal
@pytest.mark.standard
def test_gfz_alpha_eq_resolves_to_alpha_eq_model(gfz_dataset: DataSet) -> None:
    result = gfz_dataset.get_by_internal_name("Alpha_Eq")
    np.testing.assert_array_equal(result, gfz_dataset.alpha_eq_model)


@pytest.mark.minimal
@pytest.mark.standard
def test_prbem_epoch_resolves_to_epoch(prbem_dataset: DataSet) -> None:
    result = prbem_dataset.get_by_internal_name("Epoch")
    np.testing.assert_array_equal(result, prbem_dataset.Epoch)


@pytest.mark.minimal
@pytest.mark.standard
def test_prbem_r_eq_resolves_to_r_eq(prbem_dataset: DataSet) -> None:
    result = prbem_dataset.get_by_internal_name("R_Eq")
    np.testing.assert_array_equal(result, prbem_dataset.R_Eq)


@pytest.mark.minimal
@pytest.mark.standard
def test_prbem_l_star_resolves_to_l_star(prbem_dataset: DataSet) -> None:
    result = prbem_dataset.get_by_internal_name("L_star")
    np.testing.assert_array_equal(result, prbem_dataset.L_star)


@pytest.mark.minimal
@pytest.mark.standard
def test_unknown_internal_name_raises(gfz_dataset: DataSet) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        gfz_dataset.get_by_internal_name("NotAnInternalName")  # ty:ignore[invalid-argument-type]


@pytest.mark.minimal
@pytest.mark.standard
def test_describe_difference_reports_max_absolute_and_relative_difference() -> None:
    reference = np.array([[1.0, 2.0], [1e-4, np.nan]])
    other = np.array([[1.0, 2.5], [2e-4, np.nan]])

    message = _describe_difference("InvK", reference, other)

    assert message.splitlines() == [
        "InvK: 2 of 4 elements differ",
        "  max absolute difference: 0.5 at index (0, 1) (2 vs. 2.5)",
        "  max relative difference: 0.5 at index (1, 0) (0.0001 vs. 0.0002)",
    ]


@pytest.mark.minimal
@pytest.mark.standard
def test_describe_difference_reports_nan_mismatches_and_shapes() -> None:
    nan_message = _describe_difference("Lstar", np.array([1.0, np.nan, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert "NaN in only one dataset: 1 elements (first at index (1,): nan vs. 2)" in nan_message

    assert _describe_difference("Flux", np.zeros((2, 3)), np.zeros((3, 2))) == (
        "Flux: different shapes ((2, 3) vs. (3, 2))"
    )
    assert _describe_difference("MLT", np.zeros(2), [0.0, 0.0]) == "MLT: different types (ndarray vs. list)"


@pytest.mark.standard
def test_describe_difference_respects_tolerance() -> None:
    reference = np.array([1.0, 0.04012066392])
    other = np.array([1.0, 0.04011394512])  # relative difference of ~1.7e-4

    assert _describe_difference("InvK", reference, other).startswith("InvK: 1 of 2 elements differ")
    assert _describe_difference("InvK", reference, other, rtol=1e-3).startswith("InvK: 0 of 2 elements differ")


def _two_month_variables() -> dict[InternalName, ep.Variable]:
    """Mocked variables spanning 2013-01-31 12:00 to 2013-02-01 12:00 with time-dependent energy channels."""
    time_size = 48
    start = datetime(2013, 1, 31, 12, tzinfo=timezone.utc)
    datetimes = [start + timedelta(minutes=30 * i) for i in range(time_size)]
    energy = np.tile(np.asarray([0.5, 1.0, 2.0]), (time_size, 1)) * (1 + np.arange(time_size)[:, None] / 100)
    return {
        "Epoch": ep.Variable(original_unit=ep.units.datenum, data=np.array([python2matlab(d) for d in datetimes])),
        "Energy_FEDU": ep.Variable(original_unit=u.MeV, data=energy),
        "MLT": ep.Variable(original_unit=u.hour, data=np.arange(time_size, dtype=float)),
    }


def _two_month_strategy(tmp_path: Path) -> ep.saving_strategies.MonthlyRBStrategy:
    return ep.saving_strategies.MonthlyRBStrategy(
        tmp_path, "TEST", "sat", "inst", "T89", data_standard=ep.data_standards.GFZStandard(), file_format="nc"
    )


@pytest.mark.minimal
@pytest.mark.standard
def test_round_trip_across_month_boundary_keeps_time_dependent_energy(tmp_path: Path) -> None:
    """Saving data over two months and loading it back reproduces the time-dependent energy channels."""
    variables = _two_month_variables()
    expected_energy = variables["Energy_FEDU"].get_data(u.MeV).copy()
    strategy = _two_month_strategy(tmp_path)
    start_time = datetime(2013, 1, 31, tzinfo=timezone.utc)
    end_time = datetime(2013, 2, 2, tzinfo=timezone.utc)
    ep.save(variables, strategy, start_time=start_time, end_time=end_time, time_var=variables["Epoch"])

    dataset = DataSet(strategy, start_time, end_time, verbose=False)
    energy = dataset.get_by_internal_name("Energy_FEDU")

    assert len(dataset.datetime) == expected_energy.shape[0]
    assert energy.shape == expected_energy.shape
    np.testing.assert_allclose(energy, expected_energy)


@pytest.mark.minimal
@pytest.mark.standard
def test_file_coverage_reports_missing_month(tmp_path: Path) -> None:
    variables = _two_month_variables()
    strategy = _two_month_strategy(tmp_path)
    ep.save(
        variables,
        strategy,
        start_time=datetime(2013, 1, 31, tzinfo=timezone.utc),
        end_time=datetime(2013, 2, 2, tzinfo=timezone.utc),
        time_var=variables["Epoch"],
    )

    # March was never processed
    dataset = DataSet(
        strategy, datetime(2013, 2, 1, tzinfo=timezone.utc), datetime(2013, 3, 2, tzinfo=timezone.utc), verbose=False
    )
    coverage = dataset.get_file_coverage(["MLT"])

    assert [c.interval_start.month for c in coverage] == [2, 3]
    assert [c.exists for c in coverage] == [True, False]
    assert all(c.output_file_name == coverage[0].output_file_name for c in coverage)
    assert coverage[0].path.exists()


@pytest.mark.minimal
@pytest.mark.standard
def test_file_coverage_without_any_files(tmp_path: Path) -> None:
    strategy = _two_month_strategy(tmp_path)
    dataset = DataSet(
        strategy, datetime(2013, 1, 1, tzinfo=timezone.utc), datetime(2013, 1, 2, tzinfo=timezone.utc), verbose=False
    )

    coverage = dataset.get_file_coverage()

    assert len(coverage) == len(strategy.output_files)
    assert not any(c.exists for c in coverage)


@pytest.mark.minimal
@pytest.mark.standard
def test_file_coverage_range_inside_one_file(tmp_path: Path) -> None:
    variables = _two_month_variables()
    strategy = _two_month_strategy(tmp_path)
    ep.save(
        variables,
        strategy,
        start_time=datetime(2013, 1, 31, tzinfo=timezone.utc),
        end_time=datetime(2013, 2, 2, tzinfo=timezone.utc),
        time_var=variables["Epoch"],
    )

    dataset = DataSet(
        strategy, datetime(2013, 1, 31, 13, tzinfo=timezone.utc), datetime(2013, 1, 31, 15, tzinfo=timezone.utc)
    )
    coverage = dataset.get_file_coverage(["MLT"])

    assert len(coverage) == 1
    assert coverage[0].exists


@pytest.mark.minimal
@pytest.mark.standard
def test_file_coverage_unknown_name_raises(gfz_dataset: DataSet) -> None:
    with pytest.raises(ValueError, match="not part of the chosen saving strategy"):
        gfz_dataset.get_file_coverage(["NotAVariable"])  # ty:ignore[invalid-argument-type]


@pytest.mark.minimal
@pytest.mark.standard
def test_dataset_loads_header(mock_dataset: DataSet) -> None:
    _ = mock_dataset.Flux

    header = mock_dataset.metadata.header
    assert header.source_file_names == ["mocked_input.cdf"]
    assert header.el_paso["version"] == ep.__version__
