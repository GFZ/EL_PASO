# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""System tests for the combined RBSP EFW/EMFISIS density recipe on real RBSP-A data."""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import el_paso as ep
import pytest
from el_paso.dataset import DataSet
from el_paso.recipes.rbsp import (
    process_rbsp_efw_emfisis_density_combined,
    rbsp_efw_emfisis_density_combined_strategy,
)

from tests.system.helpers import RAW_DATA, assert_matches_reference, assert_outputs_written

# Crosses midnight, so both daily EFW and EMFISIS files have to be read.
_START_TIME = datetime(2017, 9, 8, 22, 0, tzinfo=timezone.utc)
_END_TIME = _START_TIME + timedelta(hours=3)
_SATELLITE = "a"
_MAG_FIELD = "OP77"


@pytest.mark.standard
@pytest.mark.parametrize("save_strategy", ["netcdf", "mat"])
def test_rbsp_density_without_hiss_snapshot(
    save_strategy: Literal["netcdf", "mat"], tmp_path: Path, *, renew_solution: bool
) -> None:
    process_rbsp_efw_emfisis_density_combined(
        start_time=_START_TIME,
        end_time=_END_TIME,
        satellite=_SATELLITE,
        mag_field=_MAG_FIELD,
        raw_data_path=RAW_DATA / "rbsp",
        processed_data_path=tmp_path,
        num_cores=4,
        save_strategy=save_strategy,
        add_hiss_derived_densitites=False,
    )

    def strategy(path: Path) -> ep.SavingStrategy:
        return rbsp_efw_emfisis_density_combined_strategy(path, _SATELLITE, _MAG_FIELD, save_strategy)

    assert_outputs_written(strategy(tmp_path), _START_TIME, _END_TIME)
    assert_matches_reference(
        DataSet, strategy, tmp_path, _START_TIME, _END_TIME, renew_solution=renew_solution, rtol=1e-3
    )


@pytest.mark.visual
@pytest.mark.network
def test_rbsp_density_plot_default(
    tmp_path: Path, skip_if_unreachable: Callable[..., None], plot_default: Callable[..., None]
) -> None:
    """Process the combined RBSP density and show the default figure of `el-paso plot rbsp density-combined`."""
    skip_if_unreachable("https://spdf.gsfc.nasa.gov")

    process_rbsp_efw_emfisis_density_combined(
        start_time=_START_TIME,
        end_time=_END_TIME,
        satellite=_SATELLITE,
        mag_field="T89",
        raw_data_path=RAW_DATA / "rbsp",
        processed_data_path=tmp_path,
        num_cores=4,
        save_strategy="mat",
        add_hiss_derived_densitites=False,
    )

    plot_default(
        "rbsp",
        "density-combined",
        tmp_path,
        _START_TIME,
        _END_TIME,
        "--satellite",
        _SATELLITE,
        "--mag-field",
        "T89",
        "--save-strategy",
        "mat",
    )
