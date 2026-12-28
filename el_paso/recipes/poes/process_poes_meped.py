# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

import logging
import tomllib
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import irbem
import numpy as np
from astropy import units as u

import el_paso as ep
from el_paso.recipes.poes import POESSatellite
from el_paso.recipes.poes._sem1 import has_sem1_only
from el_paso.recipes.solar_wind_indices.process_solar_wind_indices import process_solar_wind_indices

logger = logging.getLogger(__name__)


def _read_availability(file_name: str) -> dict[str, list[tuple[date, date]]]:
    """Read the ``[satellites]`` table of an availability TOML file next to this module."""
    with Path(__file__).with_name(file_name).open("rb") as file:
        satellites = tomllib.load(file)["satellites"]
    return {satellite: [(first, last) for first, last in intervals] for satellite, intervals in satellites.items()}


# Days with data per satellite: the SEM-2 fluxes-2sec files (NOAA-15 and later, MetOp), and the
# 1-minute SEM-1 MEPED files of NOAA-14 and earlier, which have no fluxes-2sec directory.
# Regenerate with `python scripts/generate_satellite_availability.py poes-sem2-fluxes-2sec poes-other`.
SATELLITE_AVAILABILITY = _read_availability("sem2_fluxes_2sec_availability.toml") | _read_availability(
    "poes_other_availability.toml"
)

_SEM1_ELECTRON_ENERGIES = [30, 100, 300] * u.keV

_SEM1_MIN_BIN_CADENCE = timedelta(minutes=1)


def _sem2_extraction_infos() -> list[ep.ExtractionInfo]:
    """Variables of the SEM-2 fluxes-2sec files: electron flux per telescope (0 and 90 degrees) and energy."""
    return [
        ep.ExtractionInfo(result_key="Epoch", name_or_column="Epoch", unit=ep.units.tt2000),
        ep.ExtractionInfo(
            result_key="Energy", name_or_column="mep_ele_int_energies", unit=u.keV, is_time_dependent=False
        ),
        ep.ExtractionInfo(result_key="FEIU", name_or_column="mep_ele_flux", unit=(u.cm**2 * u.s * u.sr) ** (-1)),
        ep.ExtractionInfo(result_key="PA_local_t0", name_or_column="meped_alpha_0_sat", unit=u.deg),
        ep.ExtractionInfo(result_key="PA_local_t90", name_or_column="meped_alpha_90_sat", unit=u.deg),
        ep.ExtractionInfo(result_key="alt", name_or_column="alt", unit=u.km),
        ep.ExtractionInfo(result_key="lon", name_or_column="lon", unit=u.deg),
        ep.ExtractionInfo(result_key="lat", name_or_column="lat", unit=u.deg),
    ]


def _sem1_extraction_infos() -> list[ep.ExtractionInfo]:
    """Variables of the SEM-1 MEPED 1-minute files.

    Only the perpendicular electron flux ``Jperp_e`` (the 83 degree telescope, three integral
    channels) is a directional flux: the files hold only count rates for the 0 degree telescope.
    """
    return [
        ep.ExtractionInfo(result_key="Epoch", name_or_column="Epoch", unit=ep.units.cdf_epoch),
        ep.ExtractionInfo(result_key="FEIU", name_or_column="Jperp_e", unit=(u.cm**2 * u.s * u.sr) ** (-1)),
        ep.ExtractionInfo(result_key="PA_local", name_or_column="pa83", unit=u.deg),
        ep.ExtractionInfo(result_key="quality", name_or_column="quality", unit=u.dimensionless_unscaled),
        ep.ExtractionInfo(result_key="alt", name_or_column="altitude", unit=u.km),
        ep.ExtractionInfo(result_key="lon", name_or_column="longitude", unit=u.deg),
        ep.ExtractionInfo(result_key="lat", name_or_column="latitude", unit=u.deg),
    ]


def poes_meped_strategy(
    processed_data_path: str | Path,
    mag_field: ep.typing.MagneticFieldLiteral,
    satellite: POESSatellite,
    save_strategy: Literal["netcdf"] = "netcdf",
) -> ep.SavingStrategy:
    """Saving strategy of the POES MEPED recipe.

    Args:
        processed_data_path (str | Path): Base directory of the processed data.
        mag_field (ep.typing.MagneticFieldLiteral): Magnetic field model the data was processed with.
        satellite (POESSatellite): Satellite the data belongs to.
        save_strategy (Literal["netcdf"]): Saving strategy of the output files. Defaults to "netcdf".

    Returns:
        ep.SavingStrategy: Daily NetCDF saving strategy.
    """
    file_format: ep.typing.MFSFormats = {"netcdf": "nc"}[save_strategy]
    return ep.saving_strategies.DailyLEORBStrategy(
        Path(processed_data_path),
        "POES",
        satellite,
        "MEPED",
        mag_field,
        data_standard=ep.data_standards.GFZStandard(),
        file_format=file_format,
    )


def process_poes_meped_electron(
    start_time: datetime,
    end_time: datetime,
    satellite: POESSatellite = "noaa15",
    mag_field: ep.typing.MagneticFieldLiteral = "T89",
    raw_data_path: str | Path = ".",
    processed_data_path: str | Path = ".",
    bin_cadence: timedelta = timedelta(minutes=5),
    num_cores: int = 16,
    save_strategy: Literal["netcdf"] = "netcdf",
    *,
    skip_existing: bool = True,
    calculate_Lstar: bool = True,
    save_indices_sw: bool = False,
    append: bool = False,
) -> None:
    """Process POES/MetOp MEPED electron flux data into magnetic-field-resolved data products.

    Downloads and extracts the SEM-2 "fluxes-2sec" CDF files for the given POES/MetOp satellite,
    bins the integral electron flux, energy channels, local pitch angles, and ephemeris onto the
    given time cadence. The two local pitch angles (0 and 90 degrees relative to the spacecraft)
    are stacked into a single pitch-angle variable, and the geodetic position is converted to GEO
    coordinates. Magnetic field quantities (B_Calc, B_Eq, MLT_Eq, R_Eq, Alpha_Eq, L_star, L_m)
    are computed and the resulting variables are saved using a daily LEO saving strategy.

    The satellites before NOAA-15 (NOAA-05 to NOAA-14) carried the first generation instrument,
    SEM-1, and have no "fluxes-2sec" files. For them, the 1-minute MEPED files (`noaa/<satellite>/YYYY/`
    on SPDF) are used instead, with these differences to the SEM-2 output:

    - Only the perpendicular electron flux (the 83 degree telescope) is a directional flux in these
      files; the 0 degree telescope only has count rates. The output therefore has a single local
      pitch angle, and `FEIU` has the shape (time, energy, 1).
    - The three energy channels are integral (>30, >100 and >300 keV), against the four of SEM-2.
    - Samples that the files flag as bad (`quality` other than 0) are set to NaN.
    - The data has a 1 minute resolution, so a `bin_cadence` below 1 minute is raised to 1 minute.

    Args:
        start_time (datetime): Start of the time interval to process.
        end_time (datetime): End of the time interval to process.
        satellite (POESSatellite): The POES/MetOp satellite to process. With "all", only the
            satellites with data in the time range are processed (see `el-paso list-satellites`).
            NOAA-17 has no data on SPDF.
        mag_field (MagneticFieldLiteral): Magnetic field model used for the derived quantities.
        raw_data_path (str | Path): Directory where the raw downloaded data files are stored.
        processed_data_path (str | Path): Directory where the processed output files are saved.
        bin_cadence (timedelta): Time cadence used to bin the extracted variables.
        num_cores (int): Number of CPU cores used for the magnetic field computations.
        save_strategy (Literal["netcdf"]): The saving strategy used to write the processed
                                                    data. POES MEPED data only supports a single
                                                    netCDF-based strategy.
        skip_existing (bool): If True, skip downloading files that already exist locally.
                                            Defaults to True.
        calculate_Lstar (bool): If True, also compute the L* magnetic field quantity.
            Defaults to True.
        save_indices_sw (bool): If True, also save all solar wind indices and parameters,
            independent of this recipe's own output. Defaults to False.
        append (bool): If True, append to existing output files instead of overwriting them.
            Defaults to False.
    """
    sem1 = has_sem1_only(satellite)
    data_path_stem = f"{raw_data_path}/POES/{satellite}/YYYY/MM/"
    if sem1:
        url = f"https://spdf.gsfc.nasa.gov/pub/data/noaa/{satellite}/YYYY/"
        file_name_stem = satellite + r"_meped1min_sem_YYYYMMDD_v\d+\.cdf"
    else:
        url = f"https://spdf.gsfc.nasa.gov/pub/data/noaa/{satellite}/sem2_fluxes-2sec/YYYY/"
        file_name_stem = satellite + "_poes-sem2_fluxes-2sec_YYYYMMDD_.{3}.cdf"

    ep.download(
        start_time,
        end_time,
        save_path=data_path_stem,
        file_cadence="daily",
        download_url=url,
        file_name_stem=file_name_stem,
        skip_existing=skip_existing,
    )

    ep.exit_if_download_only()

    variables = ep.extract_variables_from_files(
        start_time,
        end_time,
        file_cadence="daily",
        data_path=data_path_stem,
        file_name_stem=file_name_stem,
        extraction_infos=_sem1_extraction_infos() if sem1 else _sem2_extraction_infos(),
        global_attribute_infos=["PI_name", "PI_affiliation", "Logical_source", "Acknowledgement"]
        if sem1
        else ["PI_name", "PI_affiliation", "Logical_source", "institution"],
    )

    time_bin_methods = {
        "Energy": ep.TimeBinMethod.Repeat,
        "alt": ep.TimeBinMethod.NanMean,
        "lat": ep.TimeBinMethod.NanMean,
        "lon": ep.TimeBinMethod.NanMean,
        "FEIU": ep.TimeBinMethod.NanMedian,
    }

    if sem1:
        # the files flag bad detector data with quality != 0
        good = variables["quality"].get_data() == 0
        variables["FEIU"].apply_mask(np.broadcast_to(good[:, np.newaxis], variables["FEIU"].get_data().shape))
        del variables["quality"]

        variables["Energy"] = ep.Variable(
            data=_SEM1_ELECTRON_ENERGIES.value, original_unit=_SEM1_ELECTRON_ENERGIES.unit
        )
        time_bin_methods["PA_local"] = ep.TimeBinMethod.NanMean

        if bin_cadence < _SEM1_MIN_BIN_CADENCE:
            logger.warning(
                f"SEM-1 data have a 1 minute resolution, using a bin cadence of 1 minute, not {bin_cadence}."
            )
            bin_cadence = _SEM1_MIN_BIN_CADENCE
    else:
        time_bin_methods["PA_local_t0"] = ep.TimeBinMethod.NanMean
        time_bin_methods["PA_local_t90"] = ep.TimeBinMethod.NanMean

    binned_time_var = ep.processing.bin_by_time(
        variables["Epoch"], variables, time_bin_methods, bin_cadence, start_time=start_time, end_time=end_time
    )

    variables["FEIU"].apply_thresholds_on_data(lower_threshold=0)

    if sem1:
        # a single directional flux, at the local pitch angle of the 83 degree telescope: (time, energy, 1 pitch angle)
        variables["FEIU"].set_data(variables["FEIU"].get_data()[:, :, np.newaxis], "same")
        pa_arr = variables["PA_local"].get_data(u.deg)[:, np.newaxis].astype(np.float64)
        variables["PA_local"] = ep.Variable(data=pa_arr, original_unit=u.deg)
    else:
        variables["FEIU"].transpose_data((0, 2, 1))

        # stack pitch angles
        pa_arr = np.stack(
            (variables["PA_local_t0"].get_data(u.deg), variables["PA_local_t90"].get_data(u.deg))
        ).T.astype(np.float64)
        variables["PA_local"] = ep.Variable(data=pa_arr, original_unit=u.deg)

        del variables["PA_local_t0"]
        del variables["PA_local_t90"]

    xGDZ_arr = np.stack(
        (variables["alt"].get_data(), variables["lat"].get_data(), variables["lon"].get_data())
    ).T.astype(np.float64)
    model_coord = irbem.Coords()

    # convert time_array to datetimes for transform function
    time_var_datetime = [
        datetime.fromtimestamp(t, tz=timezone.utc) for t in binned_time_var.get_data(ep.units.posixtime)
    ]
    xgeo_arr = model_coord.transform(time_var_datetime, xGDZ_arr, ep.IRBEM_SYSAXIS_GDZ, ep.IRBEM_SYSAXIS_GEO)
    variables["xGEO"] = ep.Variable(data=xgeo_arr, original_unit=ep.units.RE)

    del variables["alt"]
    del variables["lon"]
    del variables["lat"]

    variables_to_compute: ep.processing.VariableRequest = [
        ("B_Calc", mag_field),
        ("MLT_Eq", mag_field),
        ("B_Eq", mag_field),
        ("R_Eq", mag_field),
        ("Alpha_Eq", mag_field),
        ("L_m", mag_field),
    ]

    if calculate_Lstar:
        variables_to_compute.append(("L_star", mag_field))

    irbem_options = irbem.IrbemOptions(
        lstar_quantity=irbem.LstarQuantity.LSTAR if calculate_Lstar else irbem.LstarQuantity.NONE,
    )

    magnetic_field_variables = ep.processing.compute_magnetic_field_variables(
        time_var=binned_time_var,
        xgeo_var=variables["xGEO"],
        energy_var=variables["Energy"],
        pa_local_var=variables["PA_local"],
        particle_species="electron",
        variables_to_compute=variables_to_compute,
        irbem_options=irbem_options,
        num_cores=num_cores,
    )

    variables |= magnetic_field_variables

    variables_to_save: ep.typing.VariablesDict = {
        "Epoch": binned_time_var,
        "FEIU": variables["FEIU"],
        "Energy_FEIU": variables["Energy"],
        "Alpha": variables["PA_local"],
        "Alpha_Eq": magnetic_field_variables[f"Alpha_Eq_{mag_field}"],
        "R_Eq": magnetic_field_variables[f"R_Eq_{mag_field}"],
        "MLT": magnetic_field_variables[f"MLT_Eq_{mag_field}"],
        "L_m": magnetic_field_variables[f"L_m_{mag_field}"],
        "B_Calc": magnetic_field_variables[f"B_Calc_{mag_field}"],
        "B_Eq": magnetic_field_variables[f"B_Eq_{mag_field}"],
        "Position": variables["xGEO"],
    }

    saving_strategy = poes_meped_strategy(processed_data_path, mag_field, satellite, save_strategy)

    ep.save(variables_to_save, saving_strategy, start_time, end_time, time_var=binned_time_var, append=append)

    if save_indices_sw:
        process_solar_wind_indices(
            start_time,
            end_time,
            processed_data_path=processed_data_path,
            bin_cadence=bin_cadence,
        )


CLI_DEFAULTS = {
    "bin_cadence": timedelta(seconds=10),
}

PLOT_DEFAULTS = {
    "panels": ["Kp", "FEIU"],
    "FEIU": {
        "pitch_angle": 90 * u.deg,
        "energies": [100, 500, 1000] * u.keV,  # placeholder energies, to be replaced by the instrument channels
        "along": "L_m",
    },
}

if __name__ == "__main__":
    ep.run_recipe_cli(
        process_poes_meped_electron,
        defaults=CLI_DEFAULTS,
        strategy=poes_meped_strategy,
        plot_defaults=PLOT_DEFAULTS,
        availability=SATELLITE_AVAILABILITY,
    )
