# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import pytest
from el_paso.dataset import GFZDataSet
from el_paso.recipes.rbsp import process_rbsp_rept_electrons, rbsp_rept_electron_netcdf_strategy

from tests.system.helpers import RAW_DATA, assert_matches_reference


@pytest.mark.standard
@pytest.mark.parametrize("mag_field", ["T89"])
def test_rbsp_rept_electrons_snapshot(
    mag_field: Literal["T89", "TS04", "OP77", "T96"],
    tmpdir: Path,
    *,
    renew_solution: bool,
) -> None:
    start_time = datetime(2017, 9, 8, tzinfo=timezone.utc)
    end_time = start_time + timedelta(days=0.4, seconds=-1)

    processed_data_path = tmpdir

    process_rbsp_rept_electrons(
        start_time=start_time,
        end_time=end_time,
        satellite="a",
        mag_field=mag_field,
        raw_data_path=RAW_DATA,
        processed_data_path=processed_data_path,
        num_cores=32,
        bin_cadence=timedelta(hours=1),
        save_strategy="netcdf",
    )

    start_date = start_time.replace(day=1)
    end_date = end_time.replace(day=30)

    out_path = (
        processed_data_path
        / "RBSP"
        / "rbspa"
        / "rept"
        / f"rbspa_rept_{start_date:%Y%m%d}to{end_date:%Y%m%d}_{mag_field}.nc"
    )
    assert out_path.exists()

    assert_matches_reference(
        GFZDataSet,
        lambda path: rbsp_rept_electron_netcdf_strategy(path, mag_field, "a"),
        processed_data_path,
        start_time,
        end_time,
        renew_solution=renew_solution,
    )
