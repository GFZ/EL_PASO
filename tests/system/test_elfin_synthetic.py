# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""System test of the ELFIN EPD electron recipe on synthetic input files (ELFIN's redistribution terms are unclear)."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import numpy as np
import pytest
from el_paso.dataset import GFZDataSet
from el_paso.recipes.elfin import elfin_epd_electron_strategy, process_elfin_epd_electrons

from tests.system.helpers import SYNTHETIC_REFERENCE_DATA, assert_matches_reference
from tests.system.synthetic import MAG_FIELD_BY_RECIPE, SYNTHETIC_DAY, power_law_spectrum, sample_times, write_cdf

if TYPE_CHECKING:
    from pathlib import Path

SATELLITE = "ela"
MAG_FIELD = MAG_FIELD_BY_RECIPE["elfin_epd_electrons"]
START_TIME = SYNTHETIC_DAY
END_TIME = SYNTHETIC_DAY + timedelta(minutes=10, seconds=-1)
BIN_CADENCE = timedelta(seconds=3)

# channel energies like those of the real files
ENERGY_KEV = [63.2, 97.9, 138.5, 183.4, 238.1, 305.9, 385.3, 520.4, 752.9, 1081.6, 1385.6, 1683.3, 2112.1, 2827.6,
              3740.3, 5404.5]  # fmt: skip
N_PITCH_ANGLES = 10
ORBIT_RADIUS_KM = 6371.2 + 450.0
ORBIT_PERIOD_S = 94 * 60
INCLINATION = np.radians(93.0)


def _write_input(raw_data_path: Path) -> None:
    """The daily state and EPD files with 10 minutes of a polar low Earth orbit and half-spin (1.4 s) spectra."""
    data_path = raw_data_path / "ELFIN" / SATELLITE / f"{START_TIME:%Y/%m}"

    state_time = sample_times(START_TIME, timedelta(minutes=10), timedelta(seconds=1))
    phase = 2 * np.pi * (state_time - state_time[0]) / ORBIT_PERIOD_S
    pos_gei = ORBIT_RADIUS_KM * np.column_stack(
        (np.cos(phase), np.sin(phase) * np.cos(INCLINATION), np.sin(phase) * np.sin(INCLINATION))
    )
    write_cdf(
        data_path / f"{SATELLITE}_l1_state_defn_{START_TIME:%Y%m%d}_v02.cdf",
        {f"{SATELLITE}_state_time": state_time, f"{SATELLITE}_pos_gei": pos_gei},
        tt2000_variables=frozenset({f"{SATELLITE}_state_time"}),
    )

    hs_time = sample_times(START_TIME, timedelta(minutes=10), timedelta(seconds=1.4))
    n = len(hs_time)
    # sector centres sweep a few degrees with the spin phase
    pitch_angle = np.linspace(9.0, 171.0, N_PITCH_ANGLES)[np.newaxis, :] + 3.0 * np.sin(hs_time / 7.0)[:, np.newaxis]
    loss_cone = np.linspace(65.0, 70.0, n)
    # trapped particles outside of the loss cone, a tenth of them inside
    pad = np.where((pitch_angle > loss_cone[:, None]) & (pitch_angle < 180 - loss_cone[:, None]), 1.0, 0.1)
    pad *= np.sin(np.radians(pitch_angle))
    eflux = power_law_spectrum(hs_time, np.array(ENERGY_KEV), flux_at_e0=1e4, e0=100.0, index=3.0, period_s=300.0)
    eflux = eflux[:, np.newaxis, :] * pad[:, :, np.newaxis]  # (time, pitch angle, energy)
    eflux[7, 2, 4] = np.nan  # a fill value
    eflux[11, 5, 0] = -1.0  # a negative flux, removed by the lower threshold

    write_cdf(
        data_path / f"{SATELLITE}_l2_epdef_{START_TIME:%Y%m%d}_v01.cdf",
        {
            f"{SATELLITE}_pef_hs_time": hs_time,
            f"{SATELLITE}_pef_hs_Epat_eflux": eflux,
            f"{SATELLITE}_pef_energies_mean": np.array(ENERGY_KEV),
            f"{SATELLITE}_pef_hs_epa_spec": pitch_angle,
            f"{SATELLITE}_pef_hs_LCdeg": loss_cone,
        },
        tt2000_variables=frozenset({f"{SATELLITE}_pef_hs_time"}),
    )


@pytest.mark.standard
@pytest.mark.usefixtures("disable_downloads")
def test_elfin_epd_electrons_synthetic(tmp_path: Path, *, renew_solution: bool) -> None:
    raw_data_path = tmp_path / "raw"
    processed_data_path = tmp_path / "processed"
    _write_input(raw_data_path)

    process_elfin_epd_electrons(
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
        lambda path: elfin_epd_electron_strategy(path, MAG_FIELD, SATELLITE),
        processed_data_path,
        START_TIME,
        END_TIME,
        renew_solution=renew_solution,
        reference_path=SYNTHETIC_REFERENCE_DATA,
    )
