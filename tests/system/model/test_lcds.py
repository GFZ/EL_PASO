# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

import typing
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from el_paso.dataset import DataSet
from el_paso.recipes.model import lcds_strategy, process_lcds
from el_paso.typing import MagneticFieldLiteral

from tests.system.helpers import REFERENCE_DATA, assert_matches_reference

# Aliases share an IRBEM kext with a tested model: TS05 and T04s with TS04, OP77Q with OP77
MAG_FIELDS = [
    mag_field for mag_field in typing.get_args(MagneticFieldLiteral) if mag_field not in ("TS05", "T04s", "OP77Q")
]


@pytest.mark.standard
@pytest.mark.parametrize("mag_field", MAG_FIELDS)
def test_lcds(
    tmpdir: Path,
    mag_field: MagneticFieldLiteral,
    *,
    renew_solution: bool,
) -> None:

    # 12-hour cadence over [May 10 00:00, May 12 12:00) gives 5 time steps
    start_time = datetime(2024, 5, 10, tzinfo=timezone.utc)
    end_time = datetime(2024, 5, 12, 12, tzinfo=timezone.utc)

    processed_data_path = Path(tmpdir)

    process_lcds(
        start_time=start_time,
        end_time=end_time,
        mag_field=mag_field,
        raw_data_path=processed_data_path,
        processed_data_path=processed_data_path,
        bin_cadence=timedelta(hours=12),
        num_cores=5,
    )

    proc_strategy = lcds_strategy(processed_data_path, mag_field)
    interval_start, interval_end = proc_strategy.get_time_intervals_to_save(start_time, end_time)[0]
    out_path = proc_strategy.get_file_path(interval_start, interval_end, proc_strategy.output_files[0])
    assert out_path.exists(), "Output path does not exist!"

    assert_matches_reference(
        DataSet,
        lambda path: lcds_strategy(path, mag_field),
        processed_data_path,
        start_time,
        end_time,
        renew_solution=renew_solution,
        reference_path=REFERENCE_DATA / "LCDS",
    )


@pytest.mark.visual
@pytest.mark.parametrize("mag_field", MAG_FIELDS)
def test_lcds_plot_default(mag_field: MagneticFieldLiteral, plot_default: Callable[..., None]) -> None:
    """Save the default figure of `el-paso plot model lcds` for the reference data. Check it by eye."""
    start_time = datetime(2024, 5, 10, tzinfo=timezone.utc)
    end_time = datetime(2024, 5, 12, 12, tzinfo=timezone.utc)

    plot_default(
        "model",
        "lcds",
        REFERENCE_DATA / "LCDS",
        start_time,
        end_time,
        "--mag-field",
        mag_field,
    )
