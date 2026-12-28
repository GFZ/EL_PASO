# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import el_paso as ep
import pytest
from el_paso.dataset import DataSet
from el_paso.recipes.dmsp import process_dmsp_ssj_electrons

from tests.system.helpers import RAW_DATA, REFERENCE_DATA, assert_matches_reference


@pytest.mark.standard
def test_dmsp_ssj(
    tmpdir: Path,
    *,
    renew_solution: bool,
) -> None:

    start_time = datetime(2013, 9, 8, tzinfo=timezone.utc)
    end_time = start_time + timedelta(hours=4)

    processed_data_path = tmpdir

    process_dmsp_ssj_electrons(
        start_time=start_time,
        end_time=end_time,
        satellite="f17",
        raw_data_path=RAW_DATA,
        processed_data_path=processed_data_path,
        num_cores=32,
    )

    out_path = (
        processed_data_path
        / "DMSP"
        / "f17"
        / "ssj"
        / f"{start_time:%Y}"
        / f"{start_time:%m}"
        / f"f17_ssj_{start_time:%Y%m%d}_T89.nc"
    )
    assert out_path.exists()

    assert_matches_reference(
        DataSet,
        lambda path: ep.saving_strategies.DailyLEORBStrategy(
            path, "DMSP", "f17", "ssj", "T89", data_standard=ep.data_standards.GFZStandard(), file_format="nc"
        ),
        processed_data_path,
        start_time,
        end_time,
        renew_solution=renew_solution,
    )


@pytest.mark.visual
def test_dmsp_ssj_plot_default(plot_default: Callable[..., None]) -> None:
    """Save the default figure of `el-paso plot dmsp ssj` for the reference data. Check it by eye."""
    start_time = datetime(2013, 9, 8, tzinfo=timezone.utc)
    end_time = start_time + timedelta(hours=4)

    plot_default("dmsp", "ssj", REFERENCE_DATA, start_time, end_time, "--satellite", "f17")
