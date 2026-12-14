# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""System tests of the LANL GeoGrid recipes on synthetic input files (LANL data may not be redistributed)."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import numpy as np
import pytest
from el_paso.dataset import GFZDataSet
from el_paso.recipes.lanl_geogrid import (
    lanl_geogrid_mpa_electron_strategy,
    lanl_geogrid_mpa_ion_strategy,
    lanl_geogrid_sopa_esp_electron_strategy,
    lanl_geogrid_sopa_proton_strategy,
    process_lanl_geogrid_mpa_electrons,
    process_lanl_geogrid_mpa_ions,
    process_lanl_geogrid_sopa_esp_electrons,
    process_lanl_geogrid_sopa_protons,
)

from tests.system.helpers import SYNTHETIC_REFERENCE_DATA, assert_matches_reference
from tests.system.synthetic import (
    MAG_FIELD_BY_RECIPE,
    SYNTHETIC_DAY,
    power_law_spectrum,
    sample_times,
    write_lanl_geogrid_file,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from el_paso.typing import MagneticFieldLiteral

SATELLITE = "010"
START_TIME = SYNTHETIC_DAY
END_TIME = SYNTHETIC_DAY + timedelta(hours=1, seconds=-1)
BIN_CADENCE = timedelta(minutes=10)

# channel energies like those of the real files
SOPA_E_ENERGY_KEV = [58.98, 84.47, 124.30, 178.19, 264.24, 385.29, 578.05, 849.54, 1212.79, 1565.87]
# ESP covers ~2 MeV to ~17 MeV, above the highest SOPA channel; the last channel is a fill value
ESP_E_ENERGY_KEV = [2000.0, 2700.0, 3600.0, 4800.0, 6400.0, 8500.0, 11300.0, 17000.0, -1e31]
SOPA_P_ENERGY_KEV = [56.0, 83.0, 125.0, 182.0, 270.0, 405.0, 625.0, 975.0, 1450.0, 2400.0, 6250.0, 23000.0]
MPA_E_ENERGY_EV = np.geomspace(1.0, 40e3, 40).round(3).tolist()
MPA_I_ENERGY_EV = np.geomspace(1.6, 40e3, 40).round(3).tolist()


def _write_sopa_esp_file(raw_data_path: Path) -> None:
    """One day file with 10.24 s cadence at a geosynchronous position near 10 deg east."""
    timestamps = sample_times(START_TIME, timedelta(hours=1), timedelta(seconds=10.24))
    n = len(timestamps)
    esp_energy = np.array(ESP_E_ENERGY_KEV)
    esp_energy[esp_energy <= -1e30] = np.nan

    # the files hold the fluxes per eV, although the header says per keV
    sopa_e_flux = power_law_spectrum(timestamps, np.array(SOPA_E_ENERGY_KEV), flux_at_e0=100.0, e0=100.0, index=2.5)
    sopa_e_flux[5, 3] = np.nan  # a fill value inside the data
    esp_e_flux = power_law_spectrum(timestamps, esp_energy, flux_at_e0=100.0, e0=100.0, index=2.5)
    sopa_p_flux = power_law_spectrum(timestamps, np.array(SOPA_P_ENERGY_KEV), flux_at_e0=10.0, e0=100.0, index=3.0)

    write_lanl_geogrid_file(
        raw_data_path
        / "LANL_GeoGrid"
        / SATELLITE
        / f"{START_TIME:%Y}"
        / f"{START_TIME:%Y%m%d}_LANL_GeoGrid_{SATELLITE}_LowRes_SOPA_ESP_v1.0.0.txt",
        timestamps,
        {
            "SC_RAD": np.full(n, 6.62),  # Earth radii, although the header says km
            "SC_LAT": np.linspace(0.5, 0.7, n),
            "SC_LON": np.linspace(9.8, 10.2, n),
            "Sopa_E_Flux": sopa_e_flux,
            "Esp_E_Flux": esp_e_flux,
            "Sopa_P_Flux": sopa_p_flux,
        },
        {
            "Sopa_E_Energy": SOPA_E_ENERGY_KEV,
            "Esp_E_Energy": ESP_E_ENERGY_KEV,
            "Sopa_P_Energy": SOPA_P_ENERGY_KEV,
        },
    )


def _write_mpa_file(raw_data_path: Path) -> None:
    """One day file with 86 s cadence, with an eclipse and a varying spacecraft potential."""
    timestamps = sample_times(START_TIME, timedelta(hours=1), timedelta(seconds=86))
    n = len(timestamps)
    lon = np.radians(np.linspace(9.8, 10.2, n))

    eclipse_flag = np.zeros(n)
    eclipse_flag[10:13] = 1  # penumbra
    eclipse_flag[13:15] = 2  # umbra
    eclipse_flag[20] = -1  # fill, kept
    sc_potential = np.linspace(-5.0, -40.0, n)
    sc_potential[30] = np.nan

    write_lanl_geogrid_file(
        raw_data_path
        / "LANL_GeoGrid"
        / SATELLITE
        / f"{START_TIME:%Y}"
        / f"{START_TIME:%Y%m%d}_LANL_GeoGrid_{SATELLITE}_LowRes_MPA_v1.0.0.txt",
        timestamps,
        {
            # Earth radii, although the header says km
            "SC_GEO": np.column_stack((6.62 * np.cos(lon), 6.62 * np.sin(lon), np.full(n, 0.05))),
            "AVE_FLUX_E": power_law_spectrum(
                timestamps, np.array(MPA_E_ENERGY_EV), flux_at_e0=1e6, e0=100.0, index=1.5
            ),
            "AVE_FLUX_I": power_law_spectrum(
                timestamps, np.array(MPA_I_ENERGY_EV), flux_at_e0=1e5, e0=100.0, index=1.2
            ),
            "ECLIPSE_FLAG": eclipse_flag,
            "SC_POTEN": sc_potential,
        },
        {"ECE4": MPA_E_ENERGY_EV, "ECP4": MPA_I_ENERGY_EV},
    )


@pytest.mark.standard
@pytest.mark.usefixtures("disable_downloads")
@pytest.mark.parametrize(
    ("process", "make_strategy", "write_input", "mag_field"),
    [
        pytest.param(
            process_lanl_geogrid_sopa_esp_electrons,
            lanl_geogrid_sopa_esp_electron_strategy,
            _write_sopa_esp_file,
            MAG_FIELD_BY_RECIPE["lanl_geogrid_sopa_esp_electrons"],
            id="sopa_esp_electrons",
        ),
        pytest.param(
            process_lanl_geogrid_sopa_protons,
            lanl_geogrid_sopa_proton_strategy,
            _write_sopa_esp_file,
            MAG_FIELD_BY_RECIPE["lanl_geogrid_sopa_protons"],
            id="sopa_protons",
        ),
        pytest.param(
            process_lanl_geogrid_mpa_electrons,
            lanl_geogrid_mpa_electron_strategy,
            _write_mpa_file,
            MAG_FIELD_BY_RECIPE["lanl_geogrid_mpa_electrons"],
            id="mpa_electrons",
        ),
        pytest.param(
            process_lanl_geogrid_mpa_ions,
            lanl_geogrid_mpa_ion_strategy,
            _write_mpa_file,
            MAG_FIELD_BY_RECIPE["lanl_geogrid_mpa_ions"],
            id="mpa_ions",
        ),
    ],
)
def test_lanl_geogrid_synthetic(
    process: Callable[..., None],
    make_strategy: Callable[..., object],
    write_input: Callable[[Path], None],
    mag_field: MagneticFieldLiteral,
    tmp_path: Path,
    *,
    renew_solution: bool,
) -> None:
    raw_data_path = tmp_path / "raw"
    processed_data_path = tmp_path / "processed"
    write_input(raw_data_path)

    process(
        START_TIME,
        END_TIME,
        satellite=SATELLITE,
        mag_field=mag_field,
        raw_data_path=raw_data_path,
        processed_data_path=processed_data_path,
        bin_cadence=BIN_CADENCE,
        num_cores=4,
    )

    assert_matches_reference(
        GFZDataSet,
        lambda path: make_strategy(path, mag_field, SATELLITE),
        processed_data_path,
        START_TIME,
        END_TIME,
        renew_solution=renew_solution,
        reference_path=SYNTHETIC_REFERENCE_DATA,
    )
