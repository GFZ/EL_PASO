# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timedelta, timezone
from pathlib import Path

import el_paso as ep
import pytest
from el_paso.dataset import DataSet
from el_paso.recipes.rbsp import process_rbsp_emfisis_waves, rbsp_emfisis_waves_strategy

from tests.system.helpers import RAW_DATA, assert_matches_reference, assert_outputs_written


@pytest.mark.standard
def test_rbsp_emfisis_waves_snapshot(tmp_path: Path, *, renew_solution: bool) -> None:
    start_time = datetime(2017, 9, 8, tzinfo=timezone.utc)
    end_time = start_time + timedelta(hours=4)

    process_rbsp_emfisis_waves(
        start_time=start_time,
        end_time=end_time,
        satellite="a",
        mag_field="T89",
        raw_data_path=RAW_DATA / "rbsp",
        processed_data_path=tmp_path,
        num_cores=32,
    )

    def strategy(path: Path) -> ep.SavingStrategy:
        return rbsp_emfisis_waves_strategy(path, "a")

    assert_outputs_written(strategy(tmp_path), start_time, end_time)
    assert_matches_reference(
        DataSet, strategy, tmp_path, start_time, end_time, renew_solution=renew_solution, rtol=1e-3
    )
