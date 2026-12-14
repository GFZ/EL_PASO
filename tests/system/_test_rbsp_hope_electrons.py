# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timedelta, timezone
from pathlib import Path

import el_paso as ep
import pytest
from el_paso.dataset import GFZDataSet
from el_paso.recipes.rbsp import process_rbsp_hope_electrons

from tests.system.helpers import RAW_DATA, assert_matches_reference


@pytest.mark.standard
def test_rbsp_hope_electrons(
    tmpdir: Path,
    *,
    renew_solution: bool,
) -> None:

    start_time = datetime(2017, 9, 8, tzinfo=timezone.utc)
    end_time = start_time + timedelta(days=0.4, seconds=-1)

    processed_data_path = tmpdir

    process_rbsp_hope_electrons(
        start_time=start_time,
        end_time=end_time,
        satellite="a",
        mag_field="T89",
        raw_data_path=RAW_DATA,
        processed_data_path=processed_data_path,
        num_cores=32,
        save_strategy="netcdf",
    )

    start_date = start_time.replace(day=1)
    end_date = end_time.replace(day=30)

    out_path = (
        processed_data_path / "RBSP" / "rbspa" / "hope" / f"rbspa_hope_{start_date:%Y%m%d}to{end_date:%Y%m%d}_T89.nc"
    )
    assert out_path.exists()

    assert_matches_reference(
        GFZDataSet,
        lambda path: ep.saving_strategies.MonthlyRBStrategy(
            path, "RBSP", "rbspa", "hope", "T89", data_standard=ep.data_standards.GFZStandard(), file_format="nc"
        ),
        processed_data_path,
        start_time,
        end_time,
        renew_solution=renew_solution,
    )
