# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""System tests of the PROBA-V EPT recipes on a synthetic input file (ESA SWE data may only go to registered users)."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import numpy as np
import pytest
from el_paso.dataset import GFZDataSet
from el_paso.recipes.probav import (
    probav_ept_electron_strategy,
    probav_ept_proton_strategy,
    process_ept_electron_fluxes,
    process_ept_proton_fluxes,
)

from tests.system.helpers import SYNTHETIC_REFERENCE_DATA, assert_matches_reference
from tests.system.synthetic import (
    MAG_FIELD_BY_RECIPE,
    SYNTHETIC_DAY,
    power_law_spectrum,
    sample_times,
    write_probav_ept_file,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from el_paso.typing import MagneticFieldLiteral

START_TIME = SYNTHETIC_DAY
END_TIME = SYNTHETIC_DAY + timedelta(minutes=10, seconds=-1)
BIN_CADENCE = timedelta(seconds=10)

# centres of the recipes' channel limits
ELECTRON_ENERGY_MEV = [0.55, 0.65, 0.75, 0.9, 1.7, 5.2]
PROTON_ENERGY_MEV = [11.25, 21.0, 45.0, 76.5, 109.0, 140.5, 168.5, 193.5, 216.0, 237.5]
ORBIT_RADIUS_KM = 6371.2 + 820.0
ORBIT_PERIOD_S = 101 * 60
INCLINATION = np.radians(98.7)


def _write_input(raw_data_path: Path) -> None:
    """One daily file with 10 minutes of 2 s samples on a sun-synchronous orbit, with electrons and protons."""
    timestamps = sample_times(START_TIME, timedelta(minutes=10), timedelta(seconds=2))
    n = len(timestamps)
    phase = 2 * np.pi * (timestamps - timestamps[0]) / ORBIT_PERIOD_S - 0.3  # from 17 deg S to 30 deg N
    lat = np.degrees(np.arcsin(np.sin(INCLINATION) * np.sin(phase)))
    lon = np.degrees(np.arctan2(np.cos(INCLINATION) * np.sin(phase), np.cos(phase))) + 20.0

    electron_flux = power_law_spectrum(timestamps, np.array(ELECTRON_ENERGY_MEV), flux_at_e0=1e3, e0=1.0, index=3.0)
    electron_flux[4, 1] = 1e-25  # below the lower threshold
    electron_chi2 = np.full(n, 0.5)
    electron_chi2[50:60] = 3.0  # bad quality for a whole bin, set to NaN
    proton_flux = power_law_spectrum(timestamps, np.array(PROTON_ENERGY_MEV), flux_at_e0=1.0, e0=10.0, index=2.0)
    proton_chi2 = np.full(n, 0.8)
    proton_chi2[100:110] = 2.0  # bad quality for a whole bin, set to NaN

    write_probav_ept_file(
        raw_data_path / "PROBAV" / f"{START_TIME:%Y/%m}" / f"PROBAV_ept_{START_TIME:%Y%m%d}_L1d.csv",
        timestamps,
        {
            "FLAG": np.zeros(n),
            "e-Chi2": electron_chi2,
            **{f"e-fl-{i:02d}": electron_flux[:, i] for i in range(len(ELECTRON_ENERGY_MEV))},
            "p-Chi2": proton_chi2,
            **{f"p-fl-{i:02d}": proton_flux[:, i] for i in range(len(PROTON_ENERGY_MEV))},
            "Pitch": 90.0 + 80.0 * np.sin(timestamps / 30.0),  # values above 90 deg are folded
            "Rad": np.full(n, ORBIT_RADIUS_KM),
            "Long": lon,
            "Lat": lat,
        },
    )


@pytest.mark.standard
@pytest.mark.usefixtures("disable_downloads")
@pytest.mark.parametrize(
    ("process", "make_strategy", "mag_field", "kwargs"),
    [
        pytest.param(
            process_ept_electron_fluxes,
            probav_ept_electron_strategy,
            MAG_FIELD_BY_RECIPE["probav_ept_electrons"],
            {},
            id="ept_electrons",
        ),
        pytest.param(
            process_ept_electron_fluxes,
            probav_ept_electron_strategy,
            MAG_FIELD_BY_RECIPE["probav_ept_electrons_corrected"],
            {"apply_correction_factors": True},
            id="ept_electrons_corrected",
        ),
        pytest.param(
            process_ept_proton_fluxes,
            probav_ept_proton_strategy,
            MAG_FIELD_BY_RECIPE["probav_ept_protons"],
            {},
            id="ept_protons",
        ),
    ],
)
def test_probav_synthetic(
    process: Callable[..., None],
    make_strategy: Callable[..., object],
    mag_field: MagneticFieldLiteral,
    kwargs: dict[str, object],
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
        mag_field=mag_field,
        raw_data_path=raw_data_path,
        processed_data_path=processed_data_path,
        bin_cadence=BIN_CADENCE,
        num_cores=4,
        client_id="unused",  # downloads are disabled
        client_secret="unused",  # noqa: S106
        **kwargs,
    )

    assert_matches_reference(
        GFZDataSet,
        lambda path: make_strategy(path, mag_field),
        processed_data_path,
        START_TIME,
        END_TIME,
        renew_solution=renew_solution,
        reference_path=SYNTHETIC_REFERENCE_DATA,
    )


@pytest.mark.standard
@pytest.mark.usefixtures("disable_downloads")
@pytest.mark.parametrize("process", [process_ept_electron_fluxes, process_ept_proton_fluxes])
@pytest.mark.parametrize(
    ("credentials", "message"),
    [({"client_secret": "unused"}, "Client ID not found"), ({"client_id": "unused"}, "Client secret not found")],
)
def test_probav_requires_esa_credentials(
    process: Callable[..., None],
    credentials: dict[str, str],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CLIENT_ID", raising=False)
    monkeypatch.delenv("CLIENT_SECRET", raising=False)

    with pytest.raises(ValueError, match=message):
        process(START_TIME, END_TIME, raw_data_path=tmp_path, processed_data_path=tmp_path, **credentials)
