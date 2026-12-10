# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import irbem
import numpy as np
from astropy import units as u

import el_paso as ep
from el_paso.recipes.solar_wind_indices.process_solar_wind_indices import process_solar_wind_indices

DEFAULT_ALPHA_EQ_DEG = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
"""Equatorial pitch angles the LCDS is computed for unless the caller asks for others."""


def lcds_strategy(
    processed_data_path: str | Path,
    mag_field: ep.typing.MagneticFieldLiteral,
    save_strategy: Literal["gfz"] = "gfz",
) -> ep.SavingStrategy:
    """Saving strategy of the LCDS recipe.

    Args:
        processed_data_path (str | Path): Base directory of the processed data.
        mag_field (ep.typing.MagneticFieldLiteral): Magnetic field model the data was processed with.
        save_strategy (Literal["gfz"]): Saving strategy of the output files. Defaults to "gfz".

    Returns:
        ep.SavingStrategy: Monthly LCDS saving strategy following the GFZ data standard.
    """
    file_format: ep.typing.MFSFormats = {"gfz": "nc"}[save_strategy]
    return ep.saving_strategies.LCDSStrategy(
        processed_data_path,
        mag_field,
        ep.data_standards.GFZStandard(),
        file_format=file_format,
    )


def process_lcds(
    start_time: datetime,
    end_time: datetime,
    satellite: Literal["none"] = "none",
    mag_field: ep.typing.MagneticFieldLiteral = "T89",
    raw_data_path: str | Path = ".",
    processed_data_path: str | Path = ".",
    bin_cadence: timedelta = timedelta(minutes=5),
    num_cores: int = 16,
    save_strategy: Literal["gfz"] = "gfz",
    alpha_eq: list[float] = DEFAULT_ALPHA_EQ_DEG,
    max_search_radius: float = 10,
    *,
    skip_existing: bool = True,
    save_indices_sw: bool = False,
    append: bool = False,
    keep_bifurcated: bool = False,
) -> None:
    """Compute the Last Closed Drift Shell (LCDS) over a time range and save it to disk.

    Builds a uniform time grid from `start_time` to `end_time` at `bin_cadence`, computes the
    LCDS L* and the corresponding second adiabatic invariant K for each equatorial pitch angle
    in `alpha_eq` at every time step, and writes the results (Epoch, LCDS, Alpha, InvK) to
    `processed_data_path` using the GFZ data standard. The LCDS is a property of the magnetic
    field model alone, so this recipe downloads no spacecraft data and takes no satellite.

    Args:
        start_time (datetime): Start of the time range (inclusive).
        end_time (datetime): End of the time range (exclusive).
        satellite (Literal["none"]): Unused. The LCDS does not belong to any spacecraft; the
                                     parameter only keeps the recipe interface uniform.
        mag_field (ep.typing.MagneticFieldLiteral): External magnetic field model to use
                                                    (e.g. "T89", "TS04").
        raw_data_path (str | Path): Unused. The recipe needs no raw spacecraft files; the
                                    magnetic field indices are fetched by the processing step.
        processed_data_path (str | Path): Base directory in which the results are saved.
        bin_cadence (timedelta): Time step between consecutive samples of the time grid.
        num_cores (int): Number of worker processes used to parallelize the computation
                         across time steps.
        save_strategy (Literal["gfz"]): The saving strategy used to write the results. The LCDS
                                        is only written in the GFZ monthly format.
        alpha_eq (list[float]): Equatorial pitch angles in degrees, applied identically at
                                every time step.
        max_search_radius (float): Outer ceiling for the radial search, in RE. A drift shell
                                   still closed at this radius is censored rather than
                                   reported as the LCDS.
        skip_existing (bool): Unused. The recipe downloads no files.
        save_indices_sw (bool): If True, also save all solar wind indices and parameters,
            independent of this recipe's own output. Defaults to False.
        append (bool): If True, append to existing output files instead of overwriting them.
            Defaults to False.
        keep_bifurcated (bool): If True, drift shells with a drift orbit bifurcation count as
            closed if they are otherwise, with the L* of a particle that samples every branch,
            and the search continues through field lines with more than one |B| minimum.
            If False, both count as open. Defaults to False.
    """
    del satellite, raw_data_path, skip_existing

    datetimes = []
    curr_time = start_time
    while curr_time < end_time:
        datetimes.append(curr_time)
        curr_time += bin_cadence

    timestamps = [t.timestamp() for t in datetimes]

    time_var = ep.Variable(data=np.asarray(timestamps), original_unit=ep.units.posixtime)
    alpha_eq_var = ep.Variable(data=np.tile(list(alpha_eq), (len(timestamps), 1)), original_unit=u.deg)

    search_params = irbem.LCDSSearchParams(max_r=max_search_radius, start_r=max_search_radius)

    lcds_var, inv_K_var = ep.processing.compute_LCDS(
        time_var,
        alpha_eq_var,
        mag_field,
        # 1e-2 keeps the search fast. In strong storms the LCDS can come out a few 0.1 too high;
        # 1e-4 is closer there, but several times slower.
        irbem.IrbemOptions(lstar_tolerance=1e-2, keep_bifurcated=keep_bifurcated),
        num_cores=num_cores,
        search_params=search_params,
    )

    variables_to_save: dict[ep.typing.InternalName, ep.Variable] = {
        "Epoch": time_var,
        "LCDS": lcds_var,
        "Alpha": alpha_eq_var,
        "InvK": inv_K_var,
    }

    ep.save(
        variables_to_save,
        lcds_strategy(processed_data_path, mag_field, save_strategy),
        start_time,
        end_time,
        time_var,
        append=append,
    )

    if save_indices_sw:
        process_solar_wind_indices(
            start_time,
            end_time,
            processed_data_path=processed_data_path,
            bin_cadence=bin_cadence,
        )


PLOT_DEFAULTS = {
    "panels": ["LCDS"],
}

if __name__ == "__main__":
    ep.run_recipe_cli(process_lcds, strategy=lcds_strategy, plot_defaults=PLOT_DEFAULTS)
