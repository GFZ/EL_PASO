# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from el_paso.data_standards import GFZStandard
from el_paso.dataset import GFZDataSet
from el_paso.recipes.goes import process_goes_real_time
from el_paso.saving_strategies import MonthlyRBStrategy

from tests.system.helpers import RAW_DATA, REFERENCE_DATA, assert_matches_reference


@pytest.mark.standard
def test_goes_realtime_snapshot(
    tmpdir: Path,
    *,
    renew_solution: bool,
) -> None:

    start_time = datetime(2025, 12, 17, tzinfo=timezone.utc)
    end_time = start_time + timedelta(days=0.1)

    processed_data_path = Path(tmpdir)

    process_goes_real_time(
        start_time=start_time,
        end_time=end_time,
        satellite="primary",
        raw_data_path=RAW_DATA,
        processed_data_path=processed_data_path,
        num_cores=32,
        save_strategy="netcdf",
        skip_existing=True,
    )

    out_path = (
        processed_data_path / "GOES" / "goes_primary" / "mps-high" / "goes_primary_mps-high_20251201to20251231_T89.nc"
    )
    assert out_path.exists(), "Output path does not exist!"

    assert_matches_reference(
        GFZDataSet,
        lambda path: MonthlyRBStrategy(path, "GOES", "goes_primary", "mps-high", "T89", GFZStandard(), "nc"),
        processed_data_path,
        start_time,
        end_time,
        renew_solution=renew_solution,
    )


@pytest.mark.visual
def test_goes_realtime_plot_default(plot_default: Callable[..., None]) -> None:
    """Save the default figure of `el-paso plot goes realtime` for the reference data. Check it by eye."""
    start_time = datetime(2025, 12, 17, tzinfo=timezone.utc)
    end_time = start_time + timedelta(days=0.1)

    plot_default(
        "goes",
        "realtime",
        REFERENCE_DATA,
        start_time,
        end_time,
        "--satellite",
        "primary",
        "--save-strategy",
        "netcdf",
    )
