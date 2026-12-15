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
from el_paso.recipes.rbsp import process_rbsp_ect_combined
from el_paso.saving_strategy import SavingStrategy

from tests.system.helpers import RAW_DATA, REFERENCE_DATA, assert_matches_reference


@pytest.mark.parametrize(
    ("mag_field", "save_strategy"),
    [
        pytest.param("T89", "gfz", marks=(pytest.mark.standard, pytest.mark.minimal)),
        pytest.param("T89", "netcdf", marks=pytest.mark.standard),
        pytest.param("TS04", "netcdf", marks=pytest.mark.standard),
    ],
)
def test_rbsp_ect_combined_snapshot(
    mag_field: Literal["T89", "TS04", "OP77", "T96"],
    save_strategy: Literal["gfz", "netcdf"],
    tmpdir: Path,
    *,
    renew_solution: bool,
) -> None:

    start_time = datetime(2017, 9, 8, tzinfo=timezone.utc)
    end_time = start_time + timedelta(days=0.4, seconds=-1)

    processed_data_path = tmpdir

    process_rbsp_ect_combined(
        start_time=start_time,
        end_time=end_time,
        satellite="a",
        mag_field=mag_field,
        raw_data_path=RAW_DATA,
        processed_data_path=processed_data_path,
        num_cores=32,
        bin_cadence=timedelta(hours=1),
        save_strategy=save_strategy,
    )

    start_date = start_time.replace(day=1)
    end_date = end_time.replace(day=30)

    match save_strategy:
        case "gfz":
            out_path = (
                processed_data_path
                / "RBSP"
                / "rbspa"
                / "Processed_Mat_Files"
                / f"rbspa_ect_combined_{start_date:%Y%m%d}to{end_date:%Y%m%d}_flux_ver4.mat"
            )

            def make_strategy(path: Path) -> SavingStrategy:
                return ep.saving_strategies.GFZStrategy(path, "RBSP", "rbspa", "ect_combined", mag_field)

        case "netcdf":
            out_path = (
                processed_data_path
                / "RBSP"
                / "rbspa"
                / "ect_combined"
                / f"rbspa_ect_combined_{start_date:%Y%m%d}to{end_date:%Y%m%d}_{mag_field}.nc"
            )

            def make_strategy(path: Path) -> SavingStrategy:
                return ep.saving_strategies.MonthlyRBStrategy(
                    path,
                    "RBSP",
                    "rbspa",
                    "ect_combined",
                    mag_field,
                    data_standard=ep.data_standards.GFZStandard(),
                    file_format="nc",
                )

    assert out_path.exists()

    assert_matches_reference(
        GFZDataSet,
        make_strategy,
        processed_data_path,
        start_time,
        end_time,
        renew_solution=renew_solution,
    )


@pytest.mark.visual
@pytest.mark.parametrize("save_strategy", ["gfz", "netcdf"])
def test_rbsp_ect_combined_plot_default(save_strategy: str, plot_default: Callable[..., None]) -> None:
    """Save the default figure of `el-paso plot rbsp ect-combined` for the reference data. Check it by eye."""
    start_time = datetime(2017, 9, 8, tzinfo=timezone.utc)
    end_time = start_time + timedelta(days=0.4, seconds=-1)

    plot_default(
        "rbsp",
        "ect-combined",
        REFERENCE_DATA,
        start_time,
        end_time,
        "--satellite",
        "a",
        "--mag-field",
        "T89",
        "--save-strategy",
        save_strategy,
    )
