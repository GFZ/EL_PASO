# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from el_paso.dataset import GFZDataSet
from el_paso.recipes.goes import goes_r_mps_high_netcdf_strategy, process_goes_r_mps_high

from tests.system.helpers import RAW_DATA, REFERENCE_DATA, assert_matches_reference


@pytest.mark.standard
@pytest.mark.minimal
def test_goes_r_mps_high_snapshot(
    tmpdir: Path,
    *,
    renew_solution: bool,
) -> None:
    start_time = datetime(2024, 5, 27, tzinfo=timezone.utc)
    end_time = start_time + timedelta(hours=2, seconds=-1)

    processed_data_path = Path(tmpdir)

    process_goes_r_mps_high(
        start_time=start_time,
        end_time=end_time,
        satellite="goes18",
        mag_field="T96",
        raw_data_path=RAW_DATA / "GOES",
        processed_data_path=processed_data_path,
        num_cores=32,
        save_strategy="netcdf",
    )

    out_path = processed_data_path / "GOES" / "goes18" / "mps_high" / "goes18_mps_high_20240501to20240531_T96.nc"
    assert out_path.exists(), "File did not get written!"

    assert_matches_reference(
        GFZDataSet,
        lambda path: goes_r_mps_high_netcdf_strategy(path, "T96", "goes18"),
        processed_data_path,
        start_time,
        end_time,
        renew_solution=renew_solution,
        # the invariant K (and V) is sensitive to floating-point differences of IRBEM on different hardware
        rtol=1e-3,
    )


@pytest.mark.visual
def test_goes_r_mps_high_plot_default(plot_default: Callable[..., None]) -> None:
    """Save the default figure of `el-paso plot goes mps-high` for the reference data. Check it by eye."""
    start_time = datetime(2024, 5, 27, tzinfo=timezone.utc)
    end_time = start_time + timedelta(hours=2, seconds=-1)

    plot_default(
        "goes",
        "mps-high",
        REFERENCE_DATA,
        start_time,
        end_time,
        "--satellite",
        "goes18",
        "--mag-field",
        "T96",
        "--save-strategy",
        "netcdf",
    )
