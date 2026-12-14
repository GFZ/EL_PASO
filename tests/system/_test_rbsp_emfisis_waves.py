# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timedelta, timezone
from pathlib import Path

import el_paso as ep
import matplotlib.pyplot as plt
import pytest
from el_paso.dataset import DataSet
from el_paso.recipes.rbsp.process_rbsp_emfisis_waves import process_rbsp_emfisis_waves

from tests.system.helpers import RAW_DATA, assert_matches_reference


@pytest.mark.standard
def test_rbsp_emfisis_waves(
    tmpdir: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    renew_solution: bool,
) -> None:

    monkeypatch.setattr(plt, "show", lambda: None)

    start_time = datetime(2017, 9, 8, tzinfo=timezone.utc)
    end_time = start_time + timedelta(hours=4)

    processed_data_path = tmpdir

    process_rbsp_emfisis_waves(
        start_time=start_time,
        end_time=end_time,
        satellite="a",
        raw_data_path=RAW_DATA,
        processed_data_path=processed_data_path,
    )

    out_path = (
        processed_data_path
        / "RBSP"
        / "rbspa"
        / "emfisis"
        / f"{start_time:%Y}"
        / f"{start_time:%m}"
        / f"rbspa_emfisis_{start_time:%Y%m%d}.nc"
    )
    assert out_path.exists()

    assert_matches_reference(
        DataSet,
        lambda path: ep.saving_strategies.DailyWaveStrategy(
            path, "RBSP", "rbspa", "EMFISIS", ep.data_standards.GFZStandard()
        ),
        processed_data_path,
        start_time,
        end_time,
        renew_solution=renew_solution,
    )
