# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""System tests for the THEMIS recipes on real THEMIS-A data.

The raw input files are in ``tests/system/data/raw/themis``.
"""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import el_paso as ep
import pytest
from el_paso.dataset import DataSet
from el_paso.recipes.themis import (
    process_themis_fft_waves,
    process_themis_scpot_density,
    themis_fft_waves_strategy,
    themis_scpot_density_strategy,
)

from tests.system.helpers import RAW_DATA, assert_matches_reference, assert_outputs_written

_START_TIME = datetime(2024, 5, 10, 20, 0, tzinfo=timezone.utc)
_END_TIME = _START_TIME + timedelta(hours=3)
_SATELLITE = "a"
_MAG_FIELD = "T89"


@pytest.mark.standard
def test_themis_fft_waves_snapshot(tmp_path: Path, *, renew_solution: bool) -> None:
    process_themis_fft_waves(
        start_time=_START_TIME,
        end_time=_END_TIME,
        satellite=_SATELLITE,
        mag_field=_MAG_FIELD,
        raw_data_path=RAW_DATA / "themis",
        processed_data_path=tmp_path,
        num_cores=4,
    )

    def strategy(path: Path) -> ep.SavingStrategy:
        return themis_fft_waves_strategy(path, _SATELLITE)

    assert_outputs_written(strategy(tmp_path), _START_TIME, _END_TIME)
    assert_matches_reference(
        DataSet, strategy, tmp_path, _START_TIME, _END_TIME, renew_solution=renew_solution, rtol=1e-3
    )


@pytest.mark.standard
def test_themis_scpot_density_snapshot(tmp_path: Path, *, renew_solution: bool) -> None:
    # The output file name contains the field model, so T96 does not collide with the T89 of the fft test.
    mag_field = "T96"

    process_themis_scpot_density(
        start_time=_START_TIME,
        end_time=_END_TIME,
        satellite=_SATELLITE,
        mag_field=mag_field,
        raw_data_path=RAW_DATA / "themis",
        processed_data_path=tmp_path,
        num_cores=4,
    )

    def strategy(path: Path) -> ep.SavingStrategy:
        return themis_scpot_density_strategy(path, _SATELLITE, mag_field)

    assert_outputs_written(strategy(tmp_path), _START_TIME, _END_TIME)
    assert_matches_reference(
        DataSet, strategy, tmp_path, _START_TIME, _END_TIME, renew_solution=renew_solution, rtol=1e-3
    )


@pytest.mark.visual
@pytest.mark.network
def test_themis_fft_waves_plot_default(
    tmp_path: Path, skip_if_unreachable: Callable[..., None], plot_default: Callable[..., None]
) -> None:
    """Process THEMIS fft_waves and show the default figure of `el-paso plot themis fft-waves`."""
    process_themis_fft_waves(
        start_time=_START_TIME,
        end_time=_END_TIME,
        satellite=_SATELLITE,
        mag_field=_MAG_FIELD,
        raw_data_path=RAW_DATA / "themis",
        processed_data_path=tmp_path,
        num_cores=4,
    )

    plot_default("themis", "fft-waves", tmp_path, _START_TIME, _END_TIME, "--satellite", _SATELLITE)


@pytest.mark.visual
@pytest.mark.network
def test_themis_scpot_density_plot_default(
    tmp_path: Path, skip_if_unreachable: Callable[..., None], plot_default: Callable[..., None]
) -> None:
    """Process THEMIS scpot_density and show the default figure of `el-paso plot themis scpot-density`."""
    process_themis_scpot_density(
        start_time=_START_TIME,
        end_time=_END_TIME,
        satellite=_SATELLITE,
        mag_field=_MAG_FIELD,
        raw_data_path=RAW_DATA / "themis",
        processed_data_path=tmp_path,
        num_cores=4,
    )

    plot_default(
        "themis",
        "scpot-density",
        tmp_path,
        _START_TIME,
        _END_TIME,
        "--satellite",
        _SATELLITE,
        "--mag-field",
        _MAG_FIELD,
    )
