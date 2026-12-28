# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import el_paso as ep
import netCDF4 as nC
import numpy as np
import pytest
from astropy import units as u

rng = np.random.default_rng(1337)


@pytest.mark.minimal
@pytest.mark.standard
def test_save_raises_warning_when_var_is_empty(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:

    variables_to_save: dict[ep.typing.InternalName, Any] = {
        "FEDU": ep.Variable(original_unit=u.dimensionless_unscaled, data=rng.normal((20, 21))),
        "Alpha": ep.Variable(original_unit=u.dimensionless_unscaled, data=rng.normal((10, 11))),
        "B_Calc": ep.Variable(original_unit=u.dimensionless_unscaled, data=np.full((51,), np.nan)),
    }

    save_path = tmp_path / ("test.nc")
    strategy = ep.saving_strategies.SingleFileStrategy(file_path=save_path)

    with caplog.at_level(logging.WARNING, logger="ep"):
        ep.save(
            variables_to_save,
            strategy,
            start_time=datetime(2013, 1, 1, tzinfo=timezone.utc),
            end_time=datetime(2013, 1, 2, tzinfo=timezone.utc),
        )

    assert any(
        r.levelno == logging.WARNING and "Variable B_Calc only holds NaN values!" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.minimal
@pytest.mark.standard
def test_time_independent_variable_is_written_to_every_daily_file(tmp_path: Path) -> None:
    """A variable that is not time dependent belongs in full in each interval's file.

    `DailyWaveStrategy` splits the range into days and `save` truncates each time dependent
    variable to the day being written. The frequency axis carries no time dimension, so it
    must survive truncation intact and be repeated in every file, rather than being cut down
    or dropped.
    """
    n_freq = 4
    samples_per_day = 6

    start_time = datetime(2024, 5, 10, tzinfo=timezone.utc)
    end_time = datetime(2024, 5, 11, 23, 59, tzinfo=timezone.utc)

    # Six samples on each of the two days.
    day_one = np.array([start_time.timestamp() + 3600 * i for i in range(samples_per_day)])
    day_two = day_one + 24 * 3600
    times = np.concatenate([day_one, day_two])

    frequencies = np.logspace(1, 3, n_freq)
    psd = np.arange(times.size * n_freq, dtype=np.float64).reshape(times.size, n_freq)

    variables_to_save: dict[ep.typing.InternalName, ep.Variable] = {
        "Epoch": ep.Variable(ep.units.posixtime, data=times),
        "Wave_frequency": ep.Variable(u.Hz, data=frequencies),
        "Magnetic_Power_Spectral_Density": ep.Variable((u.nT) ** 2 / u.Hz, data=psd),
    }

    saving_strategy = ep.saving_strategies.DailyWaveStrategy(
        tmp_path, "THEMIS", "tha", "FFT", ep.data_standards.GFZStandard()
    )

    ep.save(
        variables_to_save,
        saving_strategy,
        start_time,
        end_time,
        time_var=variables_to_save["Epoch"],
    )

    out_dir = tmp_path / "THEMIS" / "tha" / "fft" / "2024" / "05"
    expected_files = [out_dir / "tha_fft_20240510.nc", out_dir / "tha_fft_20240511.nc"]

    for file_path in expected_files:
        assert file_path.exists(), f"{file_path.name} was not written"

        with nC.Dataset(file_path) as dataset:
            # The frequency axis is repeated in full, not split across the two files.
            np.testing.assert_allclose(dataset.variables["freq"][:], frequencies)
            assert dataset.dimensions["Wave_frequency"].size == n_freq

            # The time dependent variables carry only this day's samples.
            assert dataset.dimensions["Epoch"].size == samples_per_day
            assert dataset.variables["BB"].shape == (samples_per_day, n_freq)

    # Each file holds its own half of the power spectral density.
    with nC.Dataset(expected_files[0]) as first, nC.Dataset(expected_files[1]) as second:
        np.testing.assert_allclose(first.variables["BB"][:], psd[:samples_per_day])
        np.testing.assert_allclose(second.variables["BB"][:], psd[samples_per_day:])


@pytest.mark.minimal
@pytest.mark.standard
def test_interval_without_records_is_skipped(tmp_path: Path) -> None:
    """An interval containing no samples is skipped, leaving no file behind.

    A variable that is not time dependent survives truncation, so the data dictionary stays
    non-empty even when the interval holds no records. `save` therefore checks the time
    variable itself before writing; otherwise the writer would create the file and only then
    fail on the missing time axis, leaving an empty file on disk.
    """
    n_freq = 4
    n_time = 6

    # Two days requested, every sample inside the first.
    start_time = datetime(2024, 5, 10, tzinfo=timezone.utc)
    end_time = datetime(2024, 5, 11, 23, 59, tzinfo=timezone.utc)
    times = np.array([start_time.timestamp() + 3600 * i for i in range(n_time)])

    variables_to_save: dict[ep.typing.InternalName, ep.Variable] = {
        "Epoch": ep.Variable(ep.units.posixtime, data=times),
        "Wave_frequency": ep.Variable(u.Hz, data=np.logspace(1, 3, n_freq)),
        "Magnetic_Power_Spectral_Density": ep.Variable((u.nT) ** 2 / u.Hz, data=np.full((n_time, n_freq), 1e-5)),
    }

    saving_strategy = ep.saving_strategies.DailyWaveStrategy(
        tmp_path, "THEMIS", "tha", "FFT", ep.data_standards.GFZStandard()
    )

    ep.save(
        variables_to_save,
        saving_strategy,
        start_time,
        end_time,
        time_var=variables_to_save["Epoch"],
    )

    out_dir = tmp_path / "THEMIS" / "tha" / "fft" / "2024" / "05"
    assert (out_dir / "tha_fft_20240510.nc").exists()
    assert not (out_dir / "tha_fft_20240511.nc").exists()


@pytest.mark.minimal
@pytest.mark.standard
def test_variable_not_saved_by_strategy_is_warned_about(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A variable missing from every output file of the strategy is dropped, so `save` warns about it."""
    start_time = datetime(2024, 5, 10, tzinfo=timezone.utc)
    end_time = datetime(2024, 5, 10, 23, 59, tzinfo=timezone.utc)
    times = np.array([start_time.timestamp() + 3600 * i for i in range(6)])

    variables_to_save: dict[ep.typing.InternalName, ep.Variable] = {
        "Epoch": ep.Variable(ep.units.posixtime, data=times),
        "MLT": ep.Variable(u.hour, data=np.linspace(0, 5, times.size)),
        "Energy_FEDO": ep.Variable(u.keV, data=np.tile(np.array([100.0, 200.0]), (times.size, 1))),
    }

    saving_strategy = ep.saving_strategies.MonthlyRBStrategy(
        tmp_path, "Arase", "arase", "xep", "T89", data_standard=ep.data_standards.GFZStandard()
    )

    with caplog.at_level(logging.WARNING, logger="ep"):
        ep.save(variables_to_save, saving_strategy, start_time, end_time, time_var=variables_to_save["Epoch"])

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "Variable(s) Energy_FEDO will be dropped!" in warnings
    assert not any("MLT" in message and "will be dropped" in message for message in warnings)


@pytest.mark.minimal
@pytest.mark.standard
def test_alternative_losing_one_of_is_warned_about(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Of `OneOf("FEDU", "FPDU")` only FEDU is written, so passing FPDU too drops it, and `save` says why."""
    start_time = datetime(2024, 5, 10, tzinfo=timezone.utc)
    end_time = datetime(2024, 5, 10, 23, 59, tzinfo=timezone.utc)
    times = np.array([start_time.timestamp() + 3600 * i for i in range(6)])
    flux_unit = (u.cm**2 * u.s * u.sr * u.keV) ** (-1)

    variables_to_save: dict[ep.typing.InternalName, ep.Variable] = {
        "Epoch": ep.Variable(ep.units.posixtime, data=times),
        "Alpha": ep.Variable(u.deg, data=np.tile([10.0, 20.0], (times.size, 1))),
        "Energy_FEDU": ep.Variable(u.MeV, data=np.tile([1.0, 2.0, 3.0], (times.size, 1))),
        "Energy_FPDU": ep.Variable(u.MeV, data=np.tile([1.0, 2.0, 3.0], (times.size, 1))),
        "FEDU": ep.Variable(flux_unit, data=np.ones((times.size, 3, 2))),
        "FPDU": ep.Variable(flux_unit, data=np.ones((times.size, 3, 2))),
    }

    saving_strategy = ep.saving_strategies.GFZStrategy(tmp_path, "TEST", "sat", "inst", "T89")

    with caplog.at_level(logging.WARNING, logger="ep"):
        ep.save(variables_to_save, saving_strategy, start_time, end_time, time_var=variables_to_save["Epoch"])

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    unsaved_warnings = [message for message in warnings if "will be dropped" in message]
    assert unsaved_warnings == [
        "Variable(s) Energy_FPDU, FPDU will be dropped! "
        "(Energy_FEDU or Energy_FPDU resolved to Energy_FEDU; FEDU or FPDU resolved to FEDU)"
    ]


@pytest.mark.minimal
@pytest.mark.standard
def test_variable_not_in_data_standard_raises_descriptive_error(tmp_path: Path) -> None:
    """A valid internal name that the strategy's data standard does not define is named in the error."""
    start_time = datetime(2024, 5, 10, tzinfo=timezone.utc)
    end_time = datetime(2024, 5, 10, 23, 59, tzinfo=timezone.utc)
    times = np.array([start_time.timestamp() + 3600 * i for i in range(6)])

    variables_to_save: dict[ep.typing.InternalName, ep.Variable] = {
        "Epoch": ep.Variable(ep.units.posixtime, data=times),
        "Wave_frequency": ep.Variable(u.Hz, data=np.array([100.0, 200.0])),
    }

    saving_strategy = ep.saving_strategies.MonthlyRBStrategy(
        tmp_path, "RBSP", "rbspa", "emfisis", "T89", data_standard=ep.data_standards.PRBEMStandard()
    )

    with pytest.raises(ValueError, match=r"not part of PRBEMStandard: \['Wave_frequency'\]"):
        ep.save(variables_to_save, saving_strategy, start_time, end_time, time_var=variables_to_save["Epoch"])


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("file_format", ["mat", "nc"])
def test_unresolvable_one_of_dimension_raises_even_without_validation(tmp_path: Path, file_format: str) -> None:
    """PSD needs Energy_FEDU or Energy_FPDU; skipping validation must not let it be saved without either."""
    start_time = datetime(2024, 5, 1, tzinfo=timezone.utc)
    end_time = datetime(2024, 5, 2, tzinfo=timezone.utc)
    times = np.array([start_time.timestamp() + 3600 * i for i in range(4)])

    variables_to_save: dict[ep.typing.InternalName, ep.Variable] = {
        "Epoch": ep.Variable(ep.units.posixtime, data=times),
        "Alpha": ep.Variable(u.deg, data=np.tile([10.0, 20.0], (4, 1))),
        "PSD": ep.Variable(ep.units.psd_natural_unit, data=np.ones((4, 3, 2))),
    }

    saving_strategy = ep.saving_strategies.MonthlyRBStrategy(
        tmp_path, "TEST", "sat", "inst", "T89", data_standard=ep.data_standards.GFZStandard(), file_format=file_format
    )

    with pytest.raises(ValueError, match=r"dimensions of PSD: none of Energy_FEDU or Energy_FPDU is present"):
        ep.save(
            variables_to_save,
            saving_strategy,
            start_time,
            end_time,
            time_var=variables_to_save["Epoch"],
            ignore_validation=True,
        )


@pytest.mark.standard
def test_loss_cones_are_saved_along_north_south_dimension(tmp_path: Path) -> None:
    """Alpha_LC(_Eq) hold one value per hemisphere, written along a fixed 'north_south' dimension of size 2."""
    start_time = datetime(2024, 5, 10, tzinfo=timezone.utc)
    end_time = datetime(2024, 5, 10, 23, 59, tzinfo=timezone.utc)
    times = np.array([start_time.timestamp() + 3600 * i for i in range(6)])
    loss_cone = np.column_stack([np.linspace(0.5, 1.0, times.size), np.linspace(0.6, 1.1, times.size)])

    variables_to_save: dict[ep.typing.InternalName, ep.Variable] = {
        "Epoch": ep.Variable(ep.units.posixtime, data=times),
        "Alpha_LC": ep.Variable(u.rad, data=loss_cone),
        "Alpha_LC_Eq": ep.Variable(u.rad, data=loss_cone / 10),
    }

    saving_strategy = ep.saving_strategies.DailyLEORBStrategy(
        tmp_path, "POES", "noaa15", "MEPED", "T89", data_standard=ep.data_standards.GFZStandard()
    )
    ep.save(variables_to_save, saving_strategy, start_time, end_time, time_var=variables_to_save["Epoch"])

    (file_path,) = tmp_path.rglob("*.nc")
    with nC.Dataset(file_path) as file:
        assert file.dimensions["north_south"].size == 2
        for name, expected in (("alpha_lc", loss_cone), ("alpha_lc_eq", loss_cone / 10)):
            assert file.variables[name].dimensions == ("Epoch", "north_south")
            np.testing.assert_allclose(file.variables[name][:], expected)
