# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from el_paso.dataset import GFZDataSet
from el_paso.recipes.goes import goes_eps_maged_and_epead_netcdf_strategy, process_goes_eps_maged_and_epead

from tests.system.helpers import RAW_DATA, REFERENCE_DATA, assert_matches_reference


@pytest.mark.standard
@pytest.mark.parametrize(
    ("mag_field", "epead_pad_method", "add_B_obs"),
    [
        pytest.param("T01s", "maged", False, id="maged_pad"),
        # the model name is part of the file name, so each case needs its own model
        pytest.param("T89", "Smirnov2022", True, id="smirnov2022_pad_with_B_obs"),
    ],
)
def test_goes_eps_maged_and_epead_snapshot(
    mag_field: str,
    epead_pad_method: str,
    tmpdir: Path,
    *,
    add_B_obs: bool,  # noqa: N803
    renew_solution: bool,
) -> None:
    start_time = datetime(2017, 9, 20, tzinfo=timezone.utc)
    end_time = start_time + timedelta(hours=2, seconds=-1)

    processed_data_path = Path(tmpdir)

    process_goes_eps_maged_and_epead(
        start_time=start_time,
        end_time=end_time,
        satellite="goes15",
        mag_field=mag_field,
        raw_data_path=RAW_DATA / "GOES",
        processed_data_path=processed_data_path,
        num_cores=32,
        save_strategy="netcdf",
        epead_pad_method=epead_pad_method,
        add_B_obs=add_B_obs,
    )

    out_path = (
        processed_data_path
        / "GOES"
        / "goes15"
        / "maged_epead"
        / f"goes15_maged_epead_20170901to20170930_{mag_field}.nc"
    )
    assert out_path.exists(), "File did not get written!"

    assert_matches_reference(
        GFZDataSet,
        lambda path: goes_eps_maged_and_epead_netcdf_strategy(path, mag_field, "goes15"),
        processed_data_path,
        start_time,
        end_time,
        renew_solution=renew_solution,
        # the invariant K (and V) is sensitive to floating-point differences of IRBEM on different hardware
        rtol=1e-3,
    )


@pytest.mark.visual
def test_goes_eps_maged_and_epead_plot_default(plot_default: Callable[..., None]) -> None:
    """Save the default figure of `el-paso plot goes eps-maged-epead` for the reference data. Check it by eye."""
    start_time = datetime(2017, 9, 20, tzinfo=timezone.utc)
    end_time = start_time + timedelta(hours=2, seconds=-1)

    plot_default(
        "goes",
        "eps-maged-epead",
        REFERENCE_DATA,
        start_time,
        end_time,
        "--satellite",
        "goes15",
        "--mag-field",
        "T01s",
        "--save-strategy",
        "netcdf",
    )
