# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""System tests of Arase recipes on synthetic input files (the ERG Science Center forbids redistributing its files)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import numpy as np
import pytest
from el_paso.dataset import DataSet
from el_paso.recipes.arase import (
    arase_hep_h_strategy,
    arase_hep_l_strategy,
    arase_mepe_strategy,
    arase_pwe_densities_strategy,
    arase_xep_realtime_strategy,
    arase_xep_strategy,
    process_arase_hep_h,
    process_arase_hep_l,
    process_arase_mepe,
    process_arase_pwe_density,
    process_arase_xep,
    process_arase_xep_real_time,
)

from tests.system.helpers import SYNTHETIC_REFERENCE_DATA, assert_matches_reference
from tests.system.synthetic import MAG_FIELD_BY_RECIPE, SYNTHETIC_DAY, power_law_spectrum, sample_times, write_cdf

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from el_paso.typing import MagneticFieldLiteral
    from numpy.typing import NDArray

START_TIME = SYNTHETIC_DAY
END_TIME = SYNTHETIC_DAY + timedelta(hours=1, seconds=-1)
BIN_CADENCE = timedelta(minutes=5)
DURATION = timedelta(hours=1)

PITCH_ANGLES = np.arange(5.0, 180.0, 10.0)
"""Pitch-angle bins of the Level 3 ``pa`` files, folded around 90 deg by the recipes."""
L3_ORBIT_PITCH_ANGLES = np.arange(90.0, 0.0, -10.0)
"""Local pitch angles of the columns of ``pos_lmc_*`` and ``pos_lstar_*`` in the Level 3 orbit files."""


def _orbit_sm(timestamps: NDArray[np.float64]) -> NDArray[np.float64]:
    """SM position in Earth radii: outbound from 4.5 to 5 RE close to the magnetic equator, on the dusk side."""
    fraction = (timestamps - timestamps[0]) / DURATION.total_seconds()
    radius = 4.5 + 0.5 * fraction
    phi = 2.0 + 0.2 * fraction
    return np.column_stack((radius * np.cos(phi), radius * np.sin(phi), 0.3 + 0.2 * fraction))


def _write_orbit_l2(path: Path) -> None:
    """A definitive (``orb/def``) or predicted (``orb/pre``) Level 2 orbit file with 1 min cadence."""
    timestamps = sample_times(START_TIME, DURATION, timedelta(minutes=1))
    write_cdf(path, {"epoch": timestamps, "pos_sm": _orbit_sm(timestamps)}, tt2000_variables=frozenset({"epoch"}))


# file and variable labels of the Level 3 orbit files of each model
_L3_ORBIT_LABELS = {"T89": ("t89", "t89"), "TS04": ("ts04", "TS04"), "OP77Q": ("op", "op")}


def _write_orbit_l3(raw_data_path: Path, mag_field: str) -> None:
    """A Level 3 orbit file with 1 min cadence: field strengths, Lm and L* per local pitch angle, equator."""
    file_label, variable_label = _L3_ORBIT_LABELS[mag_field]
    timestamps = sample_times(START_TIME, DURATION, timedelta(minutes=1))
    n = len(timestamps)
    radius = np.linalg.norm(_orbit_sm(timestamps), axis=1)
    b_eq = 31000.0 / radius**3
    b_local = b_eq * np.linspace(1.05, 1.15, n)
    # Lm and L* fall off slightly towards small pitch angles; L* is not defined for the smallest one
    lm = radius[:, np.newaxis] * (1 + 0.002 * (90 - L3_ORBIT_PITCH_ANGLES))[np.newaxis, :]
    lstar = 0.9 * lm
    lstar[:, -1] = np.nan  # fill value -1e31
    position_eq = np.column_stack((radius * 1.01, np.linspace(19.5, 20.2, n), np.zeros(n)))  # R0, MLT, unused
    write_cdf(
        raw_data_path / f"erg_orb_l3_{file_label}_{START_TIME:%Y%m%d}_v02.cdf",
        {
            "epoch": timestamps,
            f"pos_blocal_{variable_label}": b_local,
            f"pos_beq_{variable_label}": b_eq,
            f"pos_lmc_{variable_label}": lm,
            f"pos_lstar_{variable_label}": lstar,
            f"pos_eq_{variable_label}": position_eq,
        },
        tt2000_variables=frozenset({"epoch"}),
    )


def _write_mgf(raw_data_path: Path) -> None:
    """An MGF Level 2 file with the 8 s field magnitude and quality flags, some of them bad."""
    timestamps = sample_times(START_TIME, DURATION, timedelta(seconds=8))
    n = len(timestamps)
    radius = np.linalg.norm(_orbit_sm(timestamps), axis=1)
    quality = np.zeros((n, 16))
    # each bad run covers at least one whole (centred) 5 min bin
    quality[100:180, 0] = 1  # offset error
    quality[250:330, 3] = 20  # sine-fit RMS too large
    b_total = 1.1 * 31000.0 / radius**3
    b_total[350:430] = -1.0  # non-positive
    write_cdf(
        raw_data_path / f"erg_mgf_l2_8sec_{START_TIME:%Y%m%d}_v03_04.cdf",
        {"epoch_8sec": timestamps, "magt_8sec": b_total, "quality_8sec": quality},
        tt2000_variables=frozenset({"epoch_8sec"}),
    )


def _write_hep_l3_pa(raw_data_path: Path) -> None:
    """One HEP Level 3 pitch-angle file with 8 s spectra of both sensors; L keeps 14 channels, H keeps 5."""
    timestamps = sample_times(START_TIME, DURATION, timedelta(seconds=8))
    pad = np.sin(np.radians(PITCH_ANGLES)) ** 2

    variables = {}
    for sensor, edges, flux_at_e0, e0 in (
        ("L", np.geomspace(30.0, 2100.0, 17), 1e5, 100.0),
        ("H", np.geomspace(600.0, 12000.0, 12), 10.0, 1000.0),
    ):
        energy = np.sqrt(edges[:-1] * edges[1:])
        flux = power_law_spectrum(timestamps, energy, flux_at_e0=flux_at_e0, e0=e0, index=3.0)
        flux = flux[:, :, np.newaxis] * pad[np.newaxis, np.newaxis, :]  # (time, energy, pitch angle)
        flux[150:200, 1, :] = -1.0  # background subtracted to below zero, removed by the threshold after binning
        flux[300:350, 2, 4] = np.nan  # fill value
        variables |= {
            f"Epoch_{sensor}": timestamps,
            f"FEDU_{sensor}": flux,
            f"FEDU_{sensor}_Energy": np.vstack((edges[:-1], edges[1:])),  # lower and upper channel edges
            f"FEDU_{sensor}_Alpha": PITCH_ANGLES,
        }

    write_cdf(
        raw_data_path / f"erg_hep_l3_pa_{START_TIME:%Y%m%d}_v01_01.cdf",
        variables,
        tt2000_variables=frozenset({"Epoch_L", "Epoch_H"}),
    )


def _write_hep_l_input(raw_data_path: Path) -> None:
    _write_hep_l3_pa(raw_data_path)
    _write_orbit_l2(raw_data_path / f"erg_orb_l2_{START_TIME:%Y%m%d}_v05.cdf")


def _write_hep_h_input(raw_data_path: Path) -> None:
    _write_hep_l3_pa(raw_data_path)
    _write_orbit_l3(raw_data_path, "T89")
    _write_mgf(raw_data_path)


def _write_mepe_input(raw_data_path: Path) -> None:
    """One MEP-e Level 3 pitch-angle file with 8 s spectra, and the Level 2 orbit.

    As in the real files, the energies are descending and the highest one appears twice; the recipe drops one of them.
    """
    timestamps = sample_times(START_TIME, DURATION, timedelta(seconds=8))
    energy = np.geomspace(87.5, 7.0, 15)
    energy = np.concatenate(([energy[0]], energy))
    flux = power_law_spectrum(timestamps, energy, flux_at_e0=1e6, e0=10.0, index=2.5)
    flux = flux[:, :, np.newaxis] * (np.sin(np.radians(PITCH_ANGLES)) ** 1.5)[np.newaxis, np.newaxis, :]
    flux[150:200, 5, :] = -1.0  # background subtracted to below zero, removed by the threshold after binning
    flux[300:350, 8, 3] = np.nan  # fill value
    write_cdf(
        raw_data_path / f"erg_mepe_l3_pa_{START_TIME:%Y%m%d}_v01_01.cdf",
        {"epoch": timestamps, "FEDU": flux, "FEDU_Energy": energy, "FEDU_Alpha": PITCH_ANGLES},
        tt2000_variables=frozenset({"epoch"}),
    )
    _write_orbit_l2(raw_data_path / f"erg_orb_l2_{START_TIME:%Y%m%d}_v05.cdf")


def _write_mepe_level_3_input(raw_data_path: Path) -> None:
    _write_mepe_input(raw_data_path)
    _write_orbit_l3(raw_data_path, "TS04")
    _write_mgf(raw_data_path)


def _write_xep_input(raw_data_path: Path) -> None:
    """One XEP Level 2 omnidirectional flux file with 8 s spectra in 9 channels, and the Level 2 orbit."""
    timestamps = sample_times(START_TIME, DURATION, timedelta(seconds=8))
    edges = np.array([500.0, 600.0, 800.0, 1000.0, 1200.0, 1500.0, 1800.0, 2200.0, 2800.0, 3500.0])
    flux = power_law_spectrum(timestamps, np.sqrt(edges[:-1] * edges[1:]), flux_at_e0=10.0, e0=500.0, index=3.0)
    flux[150:200, 6] = -1.0  # background subtracted to below zero, removed by the threshold after binning
    flux[300:350, 2] = np.nan  # fill value
    write_cdf(
        raw_data_path / f"erg_xep_l2_omniflux_{START_TIME:%Y%m%d}_v01_00.cdf",
        {"Epoch": timestamps, "FEDO_SSD": flux, "FEDO_SSD_Energy": np.vstack((edges[:-1], edges[1:]))},
        tt2000_variables=frozenset({"Epoch"}),
    )
    _write_orbit_l2(raw_data_path / f"erg_orb_l2_{START_TIME:%Y%m%d}_v05.cdf")


def _write_xep_level_3_input(raw_data_path: Path) -> None:
    _write_xep_input(raw_data_path)
    _write_orbit_l3(raw_data_path, "OP77Q")
    _write_mgf(raw_data_path)


def _write_pwe_input(raw_data_path: Path) -> None:
    """One PWE HFA Level 3 file with 1 min densities falling from 100 to 50 cm^-3, and the Level 2 orbit."""
    timestamps = sample_times(START_TIME, DURATION, timedelta(minutes=1))
    density = np.linspace(100.0, 50.0, len(timestamps))
    density[10:20] = np.nan  # no density identified
    density[40:50] = 0.0  # removed by the lower threshold
    write_cdf(
        raw_data_path / f"erg_pwe_hfa_l3_1min_{START_TIME:%Y%m%d}_v03_04.cdf",
        {"Epoch": timestamps, "ne_mgf": density},
        tt2000_variables=frozenset({"Epoch"}),
    )
    _write_orbit_l2(raw_data_path / f"erg_orb_l2_{START_TIME:%Y%m%d}_v05.cdf")


XEP_ENERGY_KEV = [480.0, 770.0, 1210.0, 1800.0, 2730.0, 3880.0, 4810.0, 6530.0]


def _write_xep_realtime_input(raw_data_path: Path) -> None:
    """One real-time XEP text file (6 header lines, comma-separated) with 1 min fluxes, and the predicted orbit."""
    data_path = raw_data_path / "ARASE" / f"{START_TIME:%Y/%m}"
    timestamps = sample_times(START_TIME, DURATION, timedelta(minutes=1))
    flux = power_law_spectrum(timestamps, np.array(XEP_ENERGY_KEV), flux_at_e0=10.0, e0=500.0, index=3.0)
    flux[20:31, 3] = -999.0  # fill value, removed by the lower threshold

    header = [f"# synthetic Arase XEP real-time test file, line {i + 1}" for i in range(6)]
    rows = [
        f"{datetime.fromtimestamp(t, tz=timezone.utc):%Y-%m-%d %H:%M:%S}," + ",".join(f"{v:.6g}" for v in row)
        for t, row in zip(timestamps, flux, strict=True)
    ]
    data_path.mkdir(parents=True)
    (data_path / f"erg_real_xep_{START_TIME:%Y%m%d}_v002.txt").write_text("\n".join([*header, *rows]) + "\n")

    _write_orbit_l2(data_path / f"erg_orb_pre_l2_{START_TIME:%Y%m%d}_v03.cdf")


@pytest.mark.standard
@pytest.mark.usefixtures("disable_downloads")
@pytest.mark.parametrize(
    ("process", "make_strategy", "write_input", "mag_field", "kwargs"),
    [
        pytest.param(
            process_arase_hep_l,
            arase_hep_l_strategy,
            _write_hep_l_input,
            MAG_FIELD_BY_RECIPE["arase_hep_l"],
            {"save_strategy": "netcdf", "use_level_3_orbit_data": False},
            id="hep_l_level_2_orbit",
        ),
        pytest.param(
            process_arase_hep_h,
            arase_hep_h_strategy,
            _write_hep_h_input,
            MAG_FIELD_BY_RECIPE["arase_hep_h"],
            {"save_strategy": "netcdf", "use_level_3_orbit_data": True, "add_B_obs": True},
            id="hep_h_level_3_orbit_b_obs",
        ),
        pytest.param(
            process_arase_mepe,
            arase_mepe_strategy,
            _write_mepe_input,
            MAG_FIELD_BY_RECIPE["arase_mepe"],
            {"save_strategy": "netcdf", "use_level_3_orbit_data": False},
            id="mepe_level_2_orbit",
        ),
        pytest.param(
            process_arase_mepe,
            arase_mepe_strategy,
            _write_mepe_level_3_input,
            MAG_FIELD_BY_RECIPE["arase_mepe_level_3_orbit"],
            {"save_strategy": "netcdf", "use_level_3_orbit_data": True, "add_B_obs": True},
            id="mepe_level_3_orbit_b_obs",
        ),
        pytest.param(
            process_arase_pwe_density,
            arase_pwe_densities_strategy,
            _write_pwe_input,
            MAG_FIELD_BY_RECIPE["arase_pwe_densities"],
            {},
            id="pwe_densities",
        ),
        pytest.param(
            process_arase_xep,
            arase_xep_strategy,
            _write_xep_input,
            MAG_FIELD_BY_RECIPE["arase_xep"],
            {"use_level_3_orbit_data": False},
            id="xep_level_2_orbit",
            marks=pytest.mark.minimal,
        ),
        pytest.param(
            process_arase_xep,
            arase_xep_strategy,
            _write_xep_level_3_input,
            MAG_FIELD_BY_RECIPE["arase_xep_level_3_orbit"],
            {"use_level_3_orbit_data": True, "add_B_obs": True},
            id="xep_level_3_orbit_b_obs",
        ),
        pytest.param(
            process_arase_xep_real_time,
            arase_xep_realtime_strategy,
            _write_xep_realtime_input,
            MAG_FIELD_BY_RECIPE["arase_xep_realtime"],
            {"download": False, "erg_user": "unused", "erg_password": "unused"},
            id="xep_realtime",
        ),
    ],
)
def test_arase_synthetic(  # noqa: PLR0913
    process: Callable[..., None],
    make_strategy: Callable[..., object],
    write_input: Callable[[Path], None],
    mag_field: MagneticFieldLiteral,
    kwargs: dict[str, object],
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
        mag_field=mag_field,
        raw_data_path=raw_data_path,
        processed_data_path=processed_data_path,
        bin_cadence=BIN_CADENCE,
        num_cores=4,
        **kwargs,
    )

    assert_matches_reference(
        DataSet,  # the PWE density strategy uses the PRBEM standard, the others the GFZ standard
        lambda path: make_strategy(path, mag_field, kwargs.get("save_strategy", "netcdf")),
        processed_data_path,
        START_TIME,
        END_TIME,
        renew_solution=renew_solution,
        reference_path=SYNTHETIC_REFERENCE_DATA,
    )


@pytest.mark.visual
@pytest.mark.parametrize(
    ("recipe", "mag_field"),
    [("mepe", MAG_FIELD_BY_RECIPE["arase_mepe"]), ("xep", MAG_FIELD_BY_RECIPE["arase_xep"])],
)
def test_arase_plot_default_synthetic(recipe: str, mag_field: str, plot_default: Callable[..., None]) -> None:
    """Save the default figure of `el-paso plot arase <recipe>` for the synthetic reference data. Check it by eye."""
    plot_default(
        "arase",
        recipe,
        SYNTHETIC_REFERENCE_DATA,
        START_TIME,
        END_TIME,
        "--mag-field",
        mag_field,
        "--save-strategy",
        "netcdf",
    )
