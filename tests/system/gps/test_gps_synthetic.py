# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""System test of the LANL GPS CXD recipe on a synthetic input file (LANL data may not be redistributed)."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import numpy as np
import pytest
from el_paso.dataset import GFZDataSet
from el_paso.recipes.gps.process_gps import gps_cxd_strategy, process_gps_data, snap_to_weekly_grid

from tests.system.helpers import SYNTHETIC_REFERENCE_DATA, assert_matches_reference
from tests.system.synthetic import (
    MAG_FIELD_BY_RECIPE,
    SYNTHETIC_DAY,
    power_law_spectrum,
    sample_times,
    write_lanl_gps_file,
)

if TYPE_CHECKING:
    from pathlib import Path

SATELLITE = "ns64"
MAG_FIELD = MAG_FIELD_BY_RECIPE["gps"]
START_TIME = SYNTHETIC_DAY
END_TIME = SYNTHETIC_DAY + timedelta(hours=1, seconds=-1)
BIN_CADENCE = timedelta(minutes=4)

# channel energies like those of the real files
ENERGY_MEV = [0.12, 0.21, 0.3, 0.425, 0.6, 0.8, 1.0, 1.6, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]


def _write_input(raw_data_path: Path) -> None:
    """One weekly file, starting on the satellite's weekly grid, with one hour of 4 s data at the GPS altitude."""
    file_date = snap_to_weekly_grid(SATELLITE, START_TIME)
    timestamps = sample_times(START_TIME, timedelta(hours=1), timedelta(seconds=4))
    n = len(timestamps)

    flux = power_law_spectrum(timestamps, np.array(ENERGY_MEV), flux_at_e0=1e5, e0=1.0, index=3.0)
    flux[3, 2] = -1.0  # a negative flux, removed by the lower threshold
    dropped_data = np.zeros(n)
    dropped_data[40:43] = 1  # flagged records, set to NaN

    write_lanl_gps_file(
        raw_data_path / "GPS" / SATELLITE / f"{file_date:%y/%m/%d}" / f"{SATELLITE}_{file_date:%y%m%d}_v1.10.ascii",
        timestamps,
        {
            "Geographic_Latitude": np.linspace(-30.0, 40.0, n),
            "Geographic_Longitude": np.linspace(100.0, 160.0, n),
            "Rad_Re": np.full(n, 4.2),
            "electron_diff_flux": flux,
            "electron_diff_flux_energy": np.tile(ENERGY_MEV, (n, 1)),
            "dropped_data": dropped_data,
        },
    )


@pytest.mark.standard
@pytest.mark.usefixtures("disable_downloads")
def test_gps_synthetic(tmp_path: Path, *, renew_solution: bool) -> None:
    raw_data_path = tmp_path / "raw"
    processed_data_path = tmp_path / "processed"
    _write_input(raw_data_path)

    process_gps_data(
        START_TIME,
        END_TIME,
        satellite=SATELLITE,
        mag_field=MAG_FIELD,
        raw_data_path=raw_data_path,
        processed_data_path=processed_data_path,
        bin_cadence=BIN_CADENCE,
        num_cores=4,
    )

    assert_matches_reference(
        GFZDataSet,
        lambda path: gps_cxd_strategy(path, MAG_FIELD, SATELLITE),
        processed_data_path,
        START_TIME,
        END_TIME,
        renew_solution=renew_solution,
        reference_path=SYNTHETIC_REFERENCE_DATA,
    )
