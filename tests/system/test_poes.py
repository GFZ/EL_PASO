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
from el_paso.recipes.poes import process_poes_meped_electron, process_poes_ted_electron

from tests.system.helpers import RAW_DATA, REFERENCE_DATA, assert_matches_reference


@pytest.mark.standard
def test_poes_ted_electron(
    tmpdir: Path,
    *,
    renew_solution: bool,
) -> None:

    start_time = datetime(2013, 9, 8, tzinfo=timezone.utc)
    end_time = start_time + timedelta(hours=4)

    processed_data_path = tmpdir

    process_poes_ted_electron(
        start_time=start_time,
        end_time=end_time,
        satellite="metop1",
        raw_data_path=RAW_DATA,
        processed_data_path=processed_data_path,
        num_cores=32,
        calculate_Lstar=True,
    )

    out_path = (
        processed_data_path
        / "POES"
        / "metop1"
        / "ted"
        / f"{start_time:%Y}"
        / f"{start_time:%m}"
        / f"metop1_ted_{start_time:%Y%m%d}_T89.nc"
    )
    assert out_path.exists()

    assert_matches_reference(
        DataSet,
        lambda path: ep.saving_strategies.DailyLEORBStrategy(
            path, "POES", "metop1", "ted", "T89", data_standard=ep.data_standards.GFZStandard(), file_format="nc"
        ),
        processed_data_path,
        start_time,
        end_time,
        renew_solution=renew_solution,
    )


@pytest.mark.standard
@pytest.mark.minimal
def test_poes_meped_electron(
    tmpdir: Path,
    *,
    renew_solution: bool,
) -> None:

    start_time = datetime(2013, 9, 8, tzinfo=timezone.utc)
    end_time = start_time + timedelta(hours=4)

    processed_data_path = tmpdir

    process_poes_meped_electron(
        start_time=start_time,
        end_time=end_time,
        satellite="noaa18",
        raw_data_path=RAW_DATA,
        processed_data_path=processed_data_path,
        num_cores=32,
    )

    out_path = (
        processed_data_path
        / "POES"
        / "noaa18"
        / "meped"
        / f"{start_time:%Y}"
        / f"{start_time:%m}"
        / f"noaa18_meped_{start_time:%Y%m%d}_T89.nc"
    )
    assert out_path.exists()

    assert_matches_reference(
        DataSet,
        lambda path: ep.saving_strategies.DailyLEORBStrategy(
            path, "POES", "noaa18", "meped", "T89", data_standard=ep.data_standards.GFZStandard(), file_format="nc"
        ),
        processed_data_path,
        start_time,
        end_time,
        renew_solution=renew_solution,
    )


@pytest.mark.visual
@pytest.mark.parametrize(("recipe", "satellite"), [("ted", "metop1"), ("meped", "noaa18")])
def test_poes_plot_default(recipe: str, satellite: str, plot_default: Callable[..., None]) -> None:
    """Save the default figure of `el-paso plot poes <recipe>` for the reference data. Check it by eye."""
    start_time = datetime(2013, 9, 8, tzinfo=timezone.utc)
    end_time = start_time + timedelta(hours=4)

    plot_default("poes", recipe, REFERENCE_DATA, start_time, end_time, "--satellite", satellite)
