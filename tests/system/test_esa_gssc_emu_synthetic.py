# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""System tests of the ESA GSSC EMU recipes on a synthetic input file (GSSC's redistribution terms are unclear)."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import numpy as np
import pytest
from el_paso.dataset import GFZDataSet
from el_paso.recipes.esa import (
    gssc_emu_electron_strategy,
    gssc_emu_proton_strategy,
    process_gssc_emu_electrons,
    process_gssc_emu_protons,
)

from tests.system.helpers import SYNTHETIC_REFERENCE_DATA, assert_matches_reference
from tests.system.synthetic import MAG_FIELD_BY_RECIPE, SYNTHETIC_DAY, power_law_spectrum, sample_times, write_cdf

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from el_paso.typing import MagneticFieldLiteral

SATELLITE = "gsat0207"
START_TIME = SYNTHETIC_DAY
END_TIME = SYNTHETIC_DAY + timedelta(hours=1, seconds=-1)
BIN_CADENCE = timedelta(minutes=1)

ELECTRON_ENERGY_MEV = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
PROTON_ENERGY_MEV = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
# a circular Galileo orbit in J2000
ORBIT_RADIUS_KM = 29600.0
ORBIT_PERIOD_S = 14 * 3600 + 5 * 60
INCLINATION = np.radians(56.0)


def _write_input(raw_data_path: Path, *, valid_positions: bool = True) -> None:
    """One daily L1 file with one hour of 15 s samples of electrons, protons and the position.

    With `valid_positions` False, the position is zero-filled, and NaN in a few samples, as in some real files.
    """
    timestamps = sample_times(START_TIME, timedelta(hours=1), timedelta(seconds=15))
    # around the ascending node; during the storm of this day the field lines at higher latitudes are open in T01s
    phase = 2 * np.pi * (timestamps - timestamps[0]) / ORBIT_PERIOD_S - 0.2
    position = ORBIT_RADIUS_KM * np.column_stack(
        (np.cos(phase), np.sin(phase) * np.cos(INCLINATION), np.sin(phase) * np.sin(INCLINATION))
    )

    electron_flux = power_law_spectrum(timestamps, np.array(ELECTRON_ENERGY_MEV), flux_at_e0=1e5, e0=0.1, index=3.0)
    electron_flux[6:14, 2] = np.nan  # a fill value for at least one whole bin
    proton_flux = power_law_spectrum(timestamps, np.array(PROTON_ENERGY_MEV), flux_at_e0=10.0, e0=1.0, index=2.0)
    proton_flux[18:26, 0] = -1.0  # negative for at least one whole bin, removed by the lower threshold

    if not valid_positions:
        position = np.zeros_like(position)
        position[100:110] = np.nan

    write_cdf(
        raw_data_path
        / "GSSC_EMU"
        / SATELLITE
        / f"{START_TIME:%Y}"
        / f"galileo_gssc_emu_{SATELLITE}_sd_l1_{START_TIME:%Y%m%d}_V01.cdf",
        {
            "Epoch": timestamps,
            "FEDO": electron_flux,
            "FEDO_Energy": np.array(ELECTRON_ENERGY_MEV),
            "FPDO": proton_flux,
            "FPDO_Energy": np.array(PROTON_ENERGY_MEV),
            "ODI_Position": position,
        },
        cdf_epoch_variables=frozenset({"Epoch"}),
    )


@pytest.mark.standard
@pytest.mark.usefixtures("disable_downloads")
@pytest.mark.parametrize(
    ("process", "make_strategy", "mag_field"),
    [
        pytest.param(
            process_gssc_emu_electrons,
            gssc_emu_electron_strategy,
            MAG_FIELD_BY_RECIPE["gssc_emu_electrons"],
            id="electrons",
        ),
        pytest.param(
            process_gssc_emu_protons,
            gssc_emu_proton_strategy,
            MAG_FIELD_BY_RECIPE["gssc_emu_protons"],
            id="protons",
        ),
    ],
)
def test_gssc_emu_synthetic(
    process: Callable[..., None],
    make_strategy: Callable[..., object],
    mag_field: MagneticFieldLiteral,
    tmp_path: Path,
    *,
    renew_solution: bool,
) -> None:
    raw_data_path = tmp_path / "raw"
    processed_data_path = tmp_path / "processed"
    _write_input(raw_data_path)

    process(
        START_TIME,
        END_TIME,
        satellite=SATELLITE,
        mag_field=mag_field,
        raw_data_path=raw_data_path,
        processed_data_path=processed_data_path,
        bin_cadence=BIN_CADENCE,
        num_cores=4,
        username="unused",  # downloads are disabled
        password="unused",  # noqa: S106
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


# Galileo-like mean elements of the satellite (NORAD 41859), near the processed day
_OMM_RECORD = {
    "OBJECT_NAME": "GSAT0207 (GALILEO 15)",
    "OBJECT_ID": "2016-069A",
    "EPOCH": "2017-09-07T18:00:00.000000",
    "MEAN_MOTION": "1.70475000",
    "ECCENTRICITY": "0.00020000",
    "INCLINATION": "54.6000",
    "RA_OF_ASC_NODE": "26.4000",
    "ARG_OF_PERICENTER": "300.0000",
    "MEAN_ANOMALY": "60.0000",
    "EPHEMERIS_TYPE": "0",
    "CLASSIFICATION_TYPE": "U",
    "NORAD_CAT_ID": "41859",
    "ELEMENT_SET_NO": "999",
    "REV_AT_EPOCH": "1500",
    "BSTAR": "0.00000000000000",
    "MEAN_MOTION_DOT": "0.00000000",
    "MEAN_MOTION_DDOT": "0.0000000000000",
}


@pytest.mark.standard
@pytest.mark.usefixtures("disable_downloads")
def test_gssc_emu_positions_from_omm_synthetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, renew_solution: bool
) -> None:
    """Invalid positions in the L1 file are propagated from Space-Track OMM elements found in the raw data path."""
    import el_paso as ep  # noqa: PLC0415

    raw_data_path = tmp_path / "raw"
    processed_data_path = tmp_path / "processed"
    mag_field = MAG_FIELD_BY_RECIPE["gssc_emu_electrons_omm_positions"]
    _write_input(raw_data_path, valid_positions=False)

    omm_file = raw_data_path / "OMM" / "GSAT0207_GALILEO_15" / f"omm_{START_TIME:%Y%m%d}.csv"
    omm_file.parent.mkdir(parents=True)
    omm_file.write_text(",".join(_OMM_RECORD) + "\n" + ",".join(_OMM_RECORD.values()) + "\n")

    # download_omm always logs in to Space-Track, also when the files exist, so it is replaced
    omm_requests = []
    monkeypatch.setattr(ep, "download_omm", lambda norad_ids, *args, **kwargs: omm_requests.append(norad_ids))

    process_gssc_emu_electrons(
        START_TIME,
        END_TIME,
        satellite=SATELLITE,
        mag_field=mag_field,
        raw_data_path=raw_data_path,
        processed_data_path=processed_data_path,
        bin_cadence=BIN_CADENCE,
        num_cores=4,
        username="unused",  # downloads are disabled
        password="unused",  # noqa: S106
    )

    assert omm_requests == ["41859"]
    assert_matches_reference(
        GFZDataSet,
        lambda path: gssc_emu_electron_strategy(path, mag_field, SATELLITE),
        processed_data_path,
        START_TIME,
        END_TIME,
        renew_solution=renew_solution,
        reference_path=SYNTHETIC_REFERENCE_DATA,
    )
