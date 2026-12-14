# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""Synthetic raw input files for the system tests of recipes whose raw data may not be redistributed.

The files mimic the providers' formats (variable names, shapes, units and file names) and hold smooth,
deterministic values, so a recipe processes them like real data. They are written to a temporary
directory by each test and are never uploaded.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from el_paso.typing import MagneticFieldLiteral
    from numpy.typing import NDArray

SYNTHETIC_DAY = datetime(2017, 9, 8, tzinfo=timezone.utc)
"""Day of all synthetic data. The cached solar wind and index data used by the magnetic field models covers it."""

MAG_FIELD_BY_RECIPE: dict[str, MagneticFieldLiteral] = {
    "lanl_geogrid_sopa_esp_electrons": "T89",
    "lanl_geogrid_sopa_protons": "T96",
    "lanl_geogrid_mpa_electrons": "TS04",
    "lanl_geogrid_mpa_ions": "OP77",
    "gps": "Dip",
    "elfin_epd_electrons": "T01",
    "gssc_emu_electrons": "T01s",
    "gssc_emu_electrons_omm_positions": "Dip",
    "gssc_emu_protons": "T89",
    "ngrm": "T96",
    "probav_ept_electrons": "TS04",
    "probav_ept_electrons_corrected": "T01",
    "probav_ept_protons": "OP77",
    "arase_hep_l": "Dip",
    "arase_hep_h": "T89",
    "arase_mepe": "OP77",
    "arase_mepe_level_3_orbit": "TS04",
    "arase_pwe_densities": "T01",
    "arase_xep": "T96",
    "arase_xep_level_3_orbit": "OP77Q",
    "arase_xep_realtime": "T01s",
}
"""Magnetic field model of each synthetic test. Every distinct IRBEM model is used by two or three tests.

TS05 and T04s are aliases of TS04, and OP77Q of OP77, so they are not used with IRBEM. The Arase cases on
the Level 3 orbit (``arase_hep_h``, ``arase_mepe_level_3_orbit`` and ``arase_xep_level_3_orbit``) read the
field quantities from the Level 3 orbit files, which only exist for OP77Q, T89 and TS04. Cases of the
same recipe and satellite need different models, since the model is part of the output file name.
"""


def sample_times(start: datetime, duration: timedelta, cadence: timedelta) -> NDArray[np.float64]:
    """Return POSIX timestamps from `start` (inclusive) to `start + duration` (exclusive) at `cadence`."""
    return np.arange(start.timestamp(), (start + duration).timestamp(), cadence.total_seconds())


def power_law_spectrum(
    timestamps: NDArray[np.float64],
    energies: NDArray[np.float64],
    *,
    flux_at_e0: float,
    e0: float,
    index: float,
    period_s: float = 3600.0,
) -> NDArray[np.float64]:
    """Return a flux of shape (time, energy) falling off as (E / e0)^-index, modulated by 20 % in time.

    `energies` and `e0` must have the same unit. NaN energies give NaN fluxes.
    """
    modulation = 1 + 0.2 * np.sin(2 * np.pi * (timestamps - timestamps[0]) / period_s)
    with np.errstate(invalid="ignore"):
        spectrum = flux_at_e0 * (np.asarray(energies, dtype=np.float64) / e0) ** (-index)
    return modulation[:, np.newaxis] * spectrum[np.newaxis, :]


# ── LANL GeoGrid LowRes ASCII (SOPA_ESP and MPA) ──────────────────────────────

LANL_FILL_VALUE = -1e31


def write_lanl_geogrid_file(
    path: Path,
    timestamps: NDArray[np.float64],
    time_dependent: dict[str, NDArray[np.float64]],
    time_independent: dict[str, list[float]],
) -> Path:
    """Write a LANL GeoGrid LowRes file: a commented JSON header, then one whitespace-separated row per sample.

    Column 0 holds the ISO time string, columns 1 and 2 ``Date`` (YYYYMMDD) and ``UTC`` (decimal hours).
    The `time_dependent` variables follow in the given order, each with ``START_COLUMN`` and ``DIMENSION``
    in the header. The `time_independent` variables (e.g. energy grids) only appear in the header, as ``VALUES``.
    NaN values are written as the fill value -1e31.
    """
    datetimes = [datetime.fromtimestamp(t, tz=timezone.utc) for t in timestamps]
    columns: dict[str, NDArray[np.float64]] = {
        "Date": np.array([float(f"{dt:%Y%m%d}") for dt in datetimes]),
        "UTC": np.array([dt.hour + dt.minute / 60 + (dt.second + dt.microsecond / 1e6) / 3600 for dt in datetimes]),
        **time_dependent,
    }

    header: dict[str, dict] = {"DateTime": {"NAME": "IsoDateTime", "UNITS": "UTC", "START_COLUMN": 0}}
    blocks = []
    start_column = 1
    for name, values in columns.items():
        block = np.asarray(values, dtype=np.float64).reshape(len(timestamps), -1)
        header[name] = {"NAME": name, "START_COLUMN": start_column, "DIMENSION": [block.shape[1]]}
        blocks.append(block)
        start_column += block.shape[1]
    for name, values in time_independent.items():
        header[name] = {"NAME": name, "DIMENSION": [len(values)], "VALUES": values}

    data = np.hstack(blocks)
    data[np.isnan(data)] = LANL_FILL_VALUE

    header_lines = ["# " + line for line in (json.dumps(header, indent=1) + " end JSON").splitlines()]
    rows = [
        f"{dt:%Y-%m-%dT%H:%M:%S}Z " + " ".join(f"{value:.10g}" for value in row)
        for dt, row in zip(datetimes, data, strict=True)
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(header_lines + rows) + "\n")
    return path


# ── LANL GPS CXD ASCII ─────────────────────────────────────────────────────────


def write_lanl_gps_file(
    path: Path,
    timestamps: NDArray[np.float64],
    columns: dict[str, NDArray[np.float64]],
) -> Path:
    """Write a LANL GPS CXD file: a commented JSON header, then one whitespace-separated row per sample.

    Columns 0 and 1 hold ``decimal_day`` (day of year, 1 at the start of 1 January) and ``year``.
    The `columns` follow in the given order, each with a zero-based ``START_COLUMN`` and ``DIMENSION``
    in the header. Time-independent variables, such as the channel energies, are repeated in every row,
    as in the real files.
    """
    datetimes = [datetime.fromtimestamp(t, tz=timezone.utc) for t in timestamps]
    all_columns: dict[str, NDArray[np.float64]] = {
        "decimal_day": np.array(
            [(dt - datetime(dt.year, 1, 1, tzinfo=timezone.utc)).total_seconds() / 86400 + 1 for dt in datetimes]
        ),
        "year": np.array([float(dt.year) for dt in datetimes]),
        **columns,
    }

    header: dict[str, dict] = {}
    blocks = []
    start_column = 0
    for name, values in all_columns.items():
        block = np.asarray(values, dtype=np.float64).reshape(len(timestamps), -1)
        header[name] = {"NAME": name, "START_COLUMN": start_column, "DIMENSION": [block.shape[1]]}
        blocks.append(block)
        start_column += block.shape[1]

    header_lines = ["#" + line for line in json.dumps(header, indent=1).splitlines()]
    rows = [" ".join(f"{value:.10g}" for value in row) for row in np.hstack(blocks)]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(header_lines + rows) + "\n")
    return path


# ── CDF ────────────────────────────────────────────────────────────────────────

CDF_FILL_VALUE = -1e31


class _ProviderNames:
    """Data standard stand-in for `el_paso.utils.write_cdf_file` that keeps the providers' variable names."""

    @staticmethod
    def get_standard_name(internal_name: str) -> str:
        return internal_name


def write_cdf(
    path: Path,
    variables: dict[str, NDArray[np.float64]],
    *,
    tt2000_variables: frozenset[str] = frozenset(),
    cdf_epoch_variables: frozenset[str] = frozenset(),
) -> Path:
    """Write the `variables` with `el_paso.utils.write_cdf_file`, under the given names.

    Variables in `tt2000_variables` hold POSIX timestamps and are written as TT2000 nanoseconds (CDF_INT8),
    those in `cdf_epoch_variables` as CDF_EPOCH milliseconds (CDF_DOUBLE), the values the extractor reads.
    In all other variables NaN is replaced by the ``FILLVAL`` attribute -1e31. Every variable is
    record-varying, so a time-independent variable such as an energy grid has one record per channel.
    """
    import cdflib  # noqa: PLC0415
    from el_paso.utils import write_cdf_file  # noqa: PLC0415

    data_dict: dict = {"metadata": {}}
    for name, values in variables.items():
        if name in tt2000_variables:
            data_dict[name] = np.asarray(cdflib.cdfepoch.timestamp_to_tt2000(np.asarray(values, dtype=np.float64)))
        elif name in cdf_epoch_variables:
            data_dict[name] = np.asarray(cdflib.cdfepoch.timestamp_to_cdfepoch(np.asarray(values, dtype=np.float64)))
        else:
            data_dict[name] = np.where(np.isnan(values), CDF_FILL_VALUE, np.asarray(values, dtype=np.float64))
            data_dict["metadata"][name] = {"FILLVAL": CDF_FILL_VALUE}

    path.parent.mkdir(parents=True, exist_ok=True)
    write_cdf_file(path, data_dict, _ProviderNames())  # ty: ignore[invalid-argument-type]
    return path


# ── PROBA-V EPT L1d ASCII ──────────────────────────────────────────────────────

PROBAV_PREAMBLE_LINES = 24
"""Number of non-blank lines before the column names; the recipes read the files with ``header=24``."""


def write_probav_ept_file(path: Path, timestamps: NDArray[np.float64], columns: dict[str, NDArray[np.float64]]) -> Path:
    """Write a PROBA-V EPT L1d file: a 24-line preamble, a line of column names, then whitespace-separated rows.

    The time columns ``Y M D H MI S mS`` come first, followed by the `columns` in the given order.
    """
    datetimes = [datetime.fromtimestamp(t, tz=timezone.utc) for t in timestamps]
    preamble = [f"# synthetic PROBA-V EPT L1d test file, line {i + 1}" for i in range(PROBAV_PREAMBLE_LINES)]
    names = ["Y", "M", "D", "H", "MI", "S", "mS", *columns]
    rows = [
        f"{dt.year} {dt.month} {dt.day} {dt.hour} {dt.minute} {dt.second} {dt.microsecond // 1000} "
        + " ".join(f"{values[i]:.8g}" for values in columns.values())
        for i, dt in enumerate(datetimes)
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([*preamble, " ".join(names), *rows]) + "\n")
    return path
