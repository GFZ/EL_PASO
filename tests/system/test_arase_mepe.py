# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import el_paso as ep
import pytest
from el_paso.dataset import GFZDataSet
from el_paso.recipes.arase import process_arase_mepe

from tests.system.helpers import RAW_DATA, REFERENCE_DATA, assert_matches_reference


@pytest.mark.parametrize("mag_field", ["T89", "TS04"])
@pytest.mark.standard
def test_arase_mepe_snapshot(
    mag_field: Literal["T89", "TS04"],
    tmpdir: Path,
    *,
    renew_solution: bool,
) -> None:
    start_time = datetime(2017, 9, 8, tzinfo=timezone.utc)
    end_time = start_time + timedelta(hours=4, seconds=-1)

    processed_data_path = tmpdir

    process_arase_mepe(
        start_time,
        end_time,
        mag_field=mag_field,
        raw_data_path=RAW_DATA,
        processed_data_path=processed_data_path,
        num_cores=32,
        bin_cadence=timedelta(hours=1),
        save_strategy="netcdf",
        use_level_3_orbit_data=False,
    )

    start_date = start_time.replace(day=1)
    end_date = end_time.replace(day=30)

    out_path = (
        processed_data_path
        / "ARASE"
        / "arase"
        / "mepe"
        / f"arase_mepe_{start_date:%Y%m%d}to{end_date:%Y%m%d}_{mag_field}.nc"
    )
    assert out_path.exists(), "File did not get written!"

    assert_matches_reference(
        GFZDataSet,
        lambda path: ep.saving_strategies.MonthlyRBStrategy(
            path, "ARASE", "arase", "mepe", mag_field, data_standard=ep.data_standards.GFZStandard(), file_format="nc"
        ),
        processed_data_path,
        start_time,
        end_time,
        renew_solution=renew_solution,
    )


@pytest.mark.visual
@pytest.mark.parametrize("mag_field", ["T89", "TS04"])
def test_arase_mepe_plot_default(mag_field: str, plot_default: Callable[..., None]) -> None:
    """Save the default figure of `el-paso plot arase mepe` for the reference data. Check it by eye."""
    start_time = datetime(2017, 9, 8, tzinfo=timezone.utc)
    end_time = start_time + timedelta(hours=4, seconds=-1)

    plot_default(
        "arase",
        "mepe",
        REFERENCE_DATA,
        start_time,
        end_time,
        "--mag-field",
        mag_field,
        "--save-strategy",
        "netcdf",
    )
