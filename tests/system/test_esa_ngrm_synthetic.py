# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""System test of the ESA NGRM recipe on a synthetic input file (ESA SWE data may only go to registered users)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import numpy as np
import pytest
from el_paso.dataset import GFZDataSet
from el_paso.recipes.esa import esa_ngrm_strategy, process_ngrm_electron_fluxes
from el_paso.recipes.esa.process_ngrm_satellite import NGRM_ENERGIES

from tests.system.helpers import SYNTHETIC_REFERENCE_DATA, assert_matches_reference
from tests.system.synthetic import MAG_FIELD_BY_RECIPE, SYNTHETIC_DAY, power_law_spectrum, sample_times

if TYPE_CHECKING:
    from pathlib import Path

SATELLITE = "EDRS-C"
MAG_FIELD = MAG_FIELD_BY_RECIPE["ngrm"]
START_TIME = SYNTHETIC_DAY
END_TIME = SYNTHETIC_DAY + timedelta(hours=1, seconds=-1)
BIN_CADENCE = timedelta(minutes=5)

GEO_RADIUS_KM = 42164.0
GEO_LONGITUDE = np.radians(9.0)


def _write_input(raw_data_path: Path) -> None:
    """One daily HAPI CSV file with one hour of 30 s samples at the geostationary position of EDRS-C."""
    timestamps = sample_times(START_TIME, timedelta(hours=1), timedelta(seconds=30))
    n = len(timestamps)

    # Greenwich mean sidereal angle, to put the fixed geographic position into the inertial frame
    days_since_j2000 = (timestamps - datetime(2000, 1, 1, 12, tzinfo=timezone.utc).timestamp()) / 86400
    angle = np.radians(280.46061837 + 360.98564736629 * days_since_j2000) + GEO_LONGITUDE
    x_eci, y_eci, z_eci = GEO_RADIUS_KM * np.cos(angle), GEO_RADIUS_KM * np.sin(angle), np.full(n, 100.0)

    flux = power_law_spectrum(timestamps, np.array(NGRM_ENERGIES), flux_at_e0=1e5, e0=0.18, index=3.5)
    flux[20:42, 4] = -1.0  # negative for at least one whole (centred) bin, removed by the lower threshold

    columns = {
        "Time": [f"{datetime.fromtimestamp(t, tz=timezone.utc):%Y-%m-%dT%H:%M:%SZ}" for t in timestamps],
        **{f"Differential electron flux ({energy:.2f} MeV)": flux[:, i] for i, energy in enumerate(NGRM_ENERGIES)},
        "X": x_eci,
        "Y": y_eci,
        "Z": z_eci,
        "L": np.full(n, 6.6),
    }
    rows = [",".join(str(values[i]) for values in columns.values()) for i in range(n)]

    path = raw_data_path / "NGRM" / SATELLITE / f"{START_TIME:%Y/%m}" / f"{SATELLITE}_ngrm_{START_TIME:%Y%m%d}_L1d.csv"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join([",".join(columns), *rows]) + "\n")


@pytest.mark.standard
@pytest.mark.usefixtures("disable_downloads")
def test_ngrm_synthetic(tmp_path: Path, *, renew_solution: bool) -> None:
    raw_data_path = tmp_path / "raw"
    processed_data_path = tmp_path / "processed"
    _write_input(raw_data_path)

    process_ngrm_electron_fluxes(
        START_TIME,
        END_TIME,
        satellite=SATELLITE,
        mag_field=MAG_FIELD,
        raw_data_path=raw_data_path,
        processed_data_path=processed_data_path,
        bin_cadence=BIN_CADENCE,
        num_cores=4,
        client_id="unused",  # downloads are disabled
        client_secret="unused",  # noqa: S106
    )

    assert_matches_reference(
        GFZDataSet,
        lambda path: esa_ngrm_strategy(path, MAG_FIELD, SATELLITE),
        processed_data_path,
        START_TIME,
        END_TIME,
        renew_solution=renew_solution,
        reference_path=SYNTHETIC_REFERENCE_DATA,
    )
