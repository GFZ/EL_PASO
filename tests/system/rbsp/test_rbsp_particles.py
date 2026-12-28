# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""Snapshot tests of the RBSP HOPE, MagEIS, RBSPICE and REPT particle recipes on real RBSP-A data.

Each recipe uses a different magnetic field model, so the cases together cover more of the field models.
The raw input files are in ``tests/system/data/raw/rbsp``, except for REPT (see below).
"""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import el_paso as ep
import pytest
from el_paso.dataset import GFZDataSet
from el_paso.recipes.rbsp import (
    process_rbsp_hope_electrons,
    process_rbsp_hope_protons,
    process_rbsp_mageis_electrons,
    process_rbsp_mageis_protons,
    process_rbsp_rbspice_protons,
    process_rbsp_rept_electrons,
    rbsp_hope_electron_strategy,
    rbsp_hope_proton_strategy,
    rbsp_mageis_electron_strategy,
    rbsp_mageis_proton_strategy,
    rbsp_rbspice_proton_strategy,
    rbsp_rept_electron_strategy,
)

from tests.system.helpers import RAW_DATA, assert_matches_reference, assert_outputs_written

_START_TIME = datetime(2017, 9, 8, tzinfo=timezone.utc)
_END_TIME = _START_TIME + timedelta(days=0.4, seconds=-1)
_SATELLITE = "a"
_RAW = RAW_DATA / "rbsp"


@pytest.mark.standard
@pytest.mark.parametrize(
    ("process", "make_strategy", "mag_field", "raw_data_path"),
    [
        pytest.param(process_rbsp_hope_electrons, rbsp_hope_electron_strategy, "T96", _RAW, id="hope_electrons"),
        pytest.param(process_rbsp_hope_protons, rbsp_hope_proton_strategy, "OP77", _RAW, id="hope_protons"),
        pytest.param(process_rbsp_mageis_electrons, rbsp_mageis_electron_strategy, "TS04", _RAW, id="mageis_electrons"),
        pytest.param(process_rbsp_mageis_protons, rbsp_mageis_proton_strategy, "T01", _RAW, id="mageis_protons"),
        pytest.param(process_rbsp_rbspice_protons, rbsp_rbspice_proton_strategy, "Dip", _RAW, id="rbspice_protons"),
        # the REPT file is in raw/ itself, because the ECT combined test reads it from there too
        pytest.param(process_rbsp_rept_electrons, rbsp_rept_electron_strategy, "T89", RAW_DATA, id="rept_electrons"),
    ],
)
def test_rbsp_particles_snapshot(
    process: Callable[..., None],
    make_strategy: Callable[..., ep.SavingStrategy],
    mag_field: ep.typing.MagneticFieldLiteral,
    raw_data_path: Path,
    tmp_path: Path,
    *,
    renew_solution: bool,
) -> None:
    process(
        start_time=_START_TIME,
        end_time=_END_TIME,
        satellite=_SATELLITE,
        mag_field=mag_field,
        raw_data_path=raw_data_path,
        processed_data_path=tmp_path,
        num_cores=32,
        bin_cadence=timedelta(hours=1),
        save_strategy="netcdf",
    )

    def strategy(path: Path) -> ep.SavingStrategy:
        return make_strategy(path, mag_field, _SATELLITE, "netcdf")

    assert_outputs_written(strategy(tmp_path), _START_TIME, _END_TIME)
    assert_matches_reference(
        GFZDataSet, strategy, tmp_path, _START_TIME, _END_TIME, renew_solution=renew_solution, rtol=1e-3
    )
