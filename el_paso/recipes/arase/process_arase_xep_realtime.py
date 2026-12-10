# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import logging
import os
import sys
import typing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from astropy import units as u

from el_paso.utils import timed_function

if TYPE_CHECKING:
    from numpy.typing import NDArray

import irbem

import el_paso as ep
from el_paso.recipes import _global_attributes as global_attributes
from el_paso.recipes.solar_wind_indices.process_solar_wind_indices import process_solar_wind_indices


def arase_xep_realtime_gfz_strategy(
    processed_data_path: str | Path, mag_field: ep.typing.MagneticFieldLiteral
) -> ep.SavingStrategy:
    """Legacy GFZ .mat saving strategy for Arase XEP."""
    return ep.saving_strategies.GFZStrategy(Path(processed_data_path), "Arase", "Arase", "XEP", mag_field)


def arase_xep_realtime_strategy(
    processed_data_path: str | Path,
    mag_field: ep.typing.MagneticFieldLiteral,
    save_strategy: Literal["gfz", "netcdf"] = "netcdf",
) -> ep.SavingStrategy:
    """Saving strategy of the Arase XEP real-time recipe.

    Args:
        processed_data_path (str | Path): Base directory of the processed data.
        mag_field (ep.typing.MagneticFieldLiteral): Magnetic field model the data was processed with.
        save_strategy (Literal["gfz", "netcdf"]): Saving strategy of the output files. Defaults to "netcdf".

    Returns:
        ep.SavingStrategy: Legacy GFZ strategy for "gfz", otherwise a monthly NetCDF strategy.
    """
    if save_strategy == "gfz":
        return arase_xep_realtime_gfz_strategy(processed_data_path, mag_field)

    return ep.saving_strategies.MonthlyRBStrategy(
        Path(processed_data_path),
        "Arase",
        "arase",
        "xep",
        mag_field,
        data_standard=ep.data_standards.GFZStandard(),
        file_format="nc",
    )


@timed_function("process_arase_xep_real_time")
def process_arase_xep_real_time(
    start_time: datetime,
    end_time: datetime,
    satellite: Literal["arase"] = "arase",
    mag_field: ep.typing.MagneticFieldLiteral = "T89",
    raw_data_path: str | Path = ".",
    processed_data_path: str | Path = ".",
    bin_cadence: timedelta = timedelta(minutes=5),
    num_cores: int = 16,
    erg_user: str | None = None,
    erg_password: str | None = None,
    save_strategy: Literal["gfz", "netcdf"] = "netcdf",
    *,
    download: bool = True,
    skip_existing: bool = True,
    do_xep_extraction: bool = True,
    calculate_Lstar: bool = True,
    save_indices_sw: bool = False,
    append: bool = True,
) -> None:
    """Process Arase XEP real-time electron flux data and save derived products.

    Downloads (unless `download` is False) and extracts the daily Arase real-time XEP
    omnidirectional flux (FEDO) text files and the public predicted orbit (``orb/pre``) Level 2 CDF
    files for the requested time range, converts the orbit position from SM to GEO coordinates, time-bins the
    flux and position variables onto a common cadence, computes magnetic-field-related
    quantities (B_Calc, B_Eq, MLT, R_Eq, Alpha_Eq, L_star, L_m, InvMu, InvK) for `mag_field` via
    IRBEM, constructs a pitch-angle distribution (FEDU) from the omnidirectional flux, applies a
    lower flux threshold, computes the electron phase space density, and saves the resulting
    variables using the requested saving strategy/strategies.

    Args:
        start_time (datetime): Start of the time range to process.
        end_time (datetime): End of the time range to process.
        satellite (Literal["arase"]): Identifier of the satellite to process. Arase is a
                                                    single-satellite mission, so this has only one value.
        mag_field (MagneticFieldLiteral): Magnetic field model used for the derived quantities.
        raw_data_path (str | Path): Base directory where downloaded raw data files are stored.
        processed_data_path (str | Path): Base directory where the processed output data is saved.
        bin_cadence (timedelta): Time binning cadence applied to the flux and position variables.
        num_cores (int): Number of CPU cores used for the IRBEM magnetic field computations.
        erg_user (str | None): Username for the ERG data server, only needed for the XEP files. If None,
            it is read from the ``ERG_USER`` environment variable.
        erg_password (str | None): Password for the ERG data server, only needed for the XEP files. If None,
            it is read from the ``ERG_PASSWORD`` environment variable.
        save_strategy (Literal["gfz", "netcdf"]): Which saving strategy/strategies
            to use for writing the processed data.
        download (bool): Whether to download the raw data files before processing.
        skip_existing (bool): Whether to skip downloading files that already exist locally.
        do_xep_extraction (bool): Whether to extract the XEP flux product. If False, only the
            orbit data is processed.
        calculate_Lstar (bool): If True, also compute the L* magnetic field quantity.
            Defaults to True.
        save_indices_sw (bool): If True, also save all solar wind indices and parameters,
            independent of this recipe's own output. Defaults to False.
        append (bool): If True, append to existing output files instead of overwriting them.
            Defaults to True.

    Raises:
        ValueError: If `do_xep_extraction` is True and `erg_user` is not provided and the ``ERG_USER``
                environment variable is not set, or if `erg_password` is not provided and the
                ``ERG_PASSWORD`` environment variable is not set.
    """
    del satellite

    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    if do_xep_extraction:
        # only the real-time XEP files are access restricted, the orbit CDF files are public
        if erg_user is None:
            erg_user = os.environ.get("ERG_USER")
        if erg_password is None:
            erg_password = os.environ.get("ERG_PASSWORD")

        if erg_user is None:
            msg = "ERG_USER not found! Either load it from environment variables or pass it as an argument."
            raise ValueError(msg)

        if erg_password is None:
            msg = "ERG_PASSWORD not found! Either load it from environment variables or pass it as an argument."
            raise ValueError(msg)

    data_path_stem = f"{raw_data_path}/ARASE/YYYY/MM/"
    base_url = "https://ergsc.isee.nagoya-u.ac.jp/data/ergsc/satellite/erg/swx/"
    orb_url = "https://ergsc.isee.nagoya-u.ac.jp/data/ergsc/satellite/erg/orb/pre/YYYY/"
    orb_filename = "erg_orb_pre_l2_YYYYMMDD_v.{2}.cdf"

    if download and do_xep_extraction:
        ep.download(
            start_time,
            end_time,
            save_path=data_path_stem,
            file_cadence="daily",
            download_url=base_url + "xep/l2/",
            authentication_info=(cast("str", erg_user), cast("str", erg_password)),
            file_name_stem="erg_real_xep_YYYYMMDD_v002.txt",
            skip_existing=skip_existing,
        )

    if download:
        ep.download(
            start_time,
            end_time,
            save_path=data_path_stem,
            file_cadence="daily",
            download_url=orb_url,
            file_name_stem=orb_filename,
            skip_existing=skip_existing,
        )

    ep.exit_if_download_only()

    if do_xep_extraction:
        xep_variables = _get_xep_variables(raw_data_path, start_time, end_time)
    orb_variables = _get_orb_variables(raw_data_path, start_time, end_time, orb_filename)

    time_bin_methods_xep = {
        "FEDO": ep.TimeBinMethod.NanMedian,
        "Energy_FEDO": ep.TimeBinMethod.Repeat,
        "PA_local_FEDU": ep.TimeBinMethod.Repeat,
    }
    binned_time_var = ep.processing.bin_by_time(
        xep_variables["Epoch"],
        xep_variables,
        time_bin_methods_xep,
        time_binning_cadence=bin_cadence,
        start_time=start_time,
        end_time=end_time,
    )

    time_bin_methods_orb = {
        "xGEO": ep.TimeBinMethod.NanMedian,
    }
    _ = ep.processing.bin_by_time(
        orb_variables["Epoch"],
        orb_variables,
        time_bin_methods_orb,
        time_binning_cadence=bin_cadence,
        start_time=start_time,
        end_time=end_time,
    )

    variables_combined = xep_variables | orb_variables

    variables_to_compute: ep.processing.VariableRequest = [
        ("B_Calc", mag_field),
        ("B_Eq", mag_field),
        ("MLT", mag_field),
        ("R_Eq", mag_field),
        ("Alpha_Eq", mag_field),
        ("L_m", mag_field),
        ("InvMu", mag_field),
        ("InvK", mag_field),
    ]

    if calculate_Lstar:
        variables_to_compute.append(("L_star", mag_field))

    irbem_options = irbem.IrbemOptions(
        lstar_quantity=irbem.LstarQuantity.LSTAR if calculate_Lstar else irbem.LstarQuantity.NONE,
    )

    magnetic_field_variables = ep.processing.compute_magnetic_field_variables(
        time_var=binned_time_var,
        xgeo_var=variables_combined["xGEO"],
        energy_var=variables_combined["Energy_FEDO"],
        pa_local_var=variables_combined["PA_local_FEDU"],
        particle_species="electron",
        variables_to_compute=variables_to_compute,
        irbem_options=irbem_options,
        num_cores=num_cores,
    )

    variables_combined |= magnetic_field_variables

    FEDU_var = ep.processing.construct_pitch_angle_distribution(
        variables_combined["FEDO"],
        variables_combined["PA_local_FEDU"],
        magnetic_field_variables[f"Alpha_Eq_{mag_field}"],
        flux_type="omni",
        method="sin",
        time_var=binned_time_var,
        L_var=magnetic_field_variables[f"R_Eq_{mag_field}"],
        MLT_var=magnetic_field_variables[f"MLT_{mag_field}"],
        energy_var=variables_combined["Energy_FEDO"],
    )
    FEDU_var.apply_thresholds_on_data(lower_threshold=0)

    psd_var = ep.processing.compute_phase_space_density(
        FEDU_var, variables_combined["Energy_FEDO"], particle_species="electron"
    )

    variables_to_save: ep.typing.VariablesDict = {
        "Epoch": binned_time_var,
        "FEDU": FEDU_var,
        "Energy_FEDU": variables_combined["Energy_FEDO"],
        "Alpha": variables_combined["PA_local_FEDU"],
        "Alpha_Eq": magnetic_field_variables[f"Alpha_Eq_{mag_field}"],
        "R_Eq": magnetic_field_variables[f"R_Eq_{mag_field}"],
        "MLT": magnetic_field_variables[f"MLT_{mag_field}"],
        "B_Calc": magnetic_field_variables[f"B_Calc_{mag_field}"],
        "B_Eq": magnetic_field_variables[f"B_Eq_{mag_field}"],
        "PSD": psd_var,
        "InvMu": magnetic_field_variables[f"InvMu_{mag_field}"],
        "InvK": magnetic_field_variables[f"InvK_{mag_field}"],
        "Position": variables_combined["xGEO"],
    }

    if calculate_Lstar:
        variables_to_save["L_star"] = magnetic_field_variables[f"L_star_{mag_field}"]

    saving_strategy = arase_xep_realtime_strategy(processed_data_path, mag_field, save_strategy)

    ep.save(
        variables_to_save,
        saving_strategy,
        start_time,
        end_time,
        time_var=binned_time_var,
        append=append,
    )

    if save_indices_sw:
        process_solar_wind_indices(
            start_time,
            end_time,
            processed_data_path=processed_data_path,
            bin_cadence=bin_cadence,
        )


def _get_xep_variables(
    raw_data_path: str | Path,
    start_time: datetime,
    end_time: datetime,
) -> dict[str, ep.Variable]:
    # Energies from the User's guide
    energy_min = np.asarray((400.0, 600.0, 1000.0, 1500.0, 2200.0, 3500.0, 4300.0, 5400.0))
    energy_max = np.asarray((600.0, 1000.0, 1500.0, 2200.0, 3500.0, 4300.0, 5400.0, 9800.0))
    energy_mean = _get_mean_energy(energy_min, energy_max)

    data_path_stem = f"{raw_data_path}/ARASE/YYYY/MM/"
    file_name_stem = "erg_real_xep_YYYYMMDD_v002.txt"

    fedo_unit = typing.cast("u.Unit", (u.cm**2 * u.s * u.keV) ** (-1))

    extraction_infos = [
        ep.ExtractionInfo(name_or_column="time", unit=u.dimensionless_unscaled, result_key="Epoch"),
        ep.ExtractionInfo(name_or_column="ch1", unit=fedo_unit, result_key="FEDO_ch1"),
        ep.ExtractionInfo(name_or_column="ch2", unit=fedo_unit, result_key="FEDO_ch2"),
        ep.ExtractionInfo(name_or_column="ch3", unit=fedo_unit, result_key="FEDO_ch3"),
        ep.ExtractionInfo(name_or_column="ch4", unit=fedo_unit, result_key="FEDO_ch4"),
        ep.ExtractionInfo(name_or_column="ch5", unit=fedo_unit, result_key="FEDO_ch5"),
        ep.ExtractionInfo(name_or_column="ch6", unit=fedo_unit, result_key="FEDO_ch6"),
        ep.ExtractionInfo(name_or_column="ch7", unit=fedo_unit, result_key="FEDO_ch7"),
        ep.ExtractionInfo(name_or_column="ch8", unit=fedo_unit, result_key="FEDO_ch8"),
    ]

    # Bernhard: the header is also in the file, but there is a comment after it, so it cannot be read by pd.read_csv
    xep_header = ("time", "ch1", "ch2", "ch3", "ch4", "ch5", "ch6", "ch7", "ch8")
    xep_variables = ep.extract_variables_from_files(
        extraction_infos=extraction_infos,
        global_attribute_infos=global_attributes.ERG_SWX_XEP_TEXT,
        data_path=data_path_stem,
        file_name_stem=file_name_stem,
        start_time=start_time,
        end_time=end_time,
        file_cadence="daily",
        pd_read_csv_kwargs={"skiprows": 6, "names": xep_header},
    )

    # convert time variable
    # parse time strings
    datetimes = ep.processing.convert_string_to_datetime(xep_variables["Epoch"])
    xep_variables["Epoch"].set_data(np.asarray([t.timestamp() for t in datetimes]), unit=ep.units.posixtime)

    # add energy variable
    energy_var = ep.Variable(original_unit=u.keV, data=energy_mean)
    xep_variables["Energy_FEDO"] = energy_var

    # add local pitch angle variable
    pa_local_data = np.arange(5, 91, 5)
    xep_variables["PA_local_FEDU"] = ep.Variable(data=pa_local_data, original_unit=u.deg)

    # build flux variable from channels
    fedo_data = np.vstack(
        (
            xep_variables["FEDO_ch1"].get_data().astype(np.float64),
            xep_variables["FEDO_ch2"].get_data().astype(np.float64),
            xep_variables["FEDO_ch3"].get_data().astype(np.float64),
            xep_variables["FEDO_ch4"].get_data().astype(np.float64),
            xep_variables["FEDO_ch5"].get_data().astype(np.float64),
            xep_variables["FEDO_ch6"].get_data().astype(np.float64),
            xep_variables["FEDO_ch7"].get_data().astype(np.float64),
            xep_variables["FEDO_ch8"].get_data().astype(np.float64),
        )
    ).T

    # the data inside the files is /sr, so we have to multiple by 4*pi
    fedo_data *= 4 * np.pi

    fedo_var = ep.Variable(
        original_unit=fedo_unit,
        data=fedo_data,
    )
    fedo_var.apply_thresholds_on_data(lower_threshold=0)
    xep_variables["FEDO"] = fedo_var

    # delete unused variables
    del xep_variables["FEDO_ch1"]
    del xep_variables["FEDO_ch2"]
    del xep_variables["FEDO_ch3"]
    del xep_variables["FEDO_ch4"]
    del xep_variables["FEDO_ch5"]
    del xep_variables["FEDO_ch6"]
    del xep_variables["FEDO_ch7"]
    del xep_variables["FEDO_ch8"]

    return xep_variables


def _get_orb_variables(
    raw_data_path: str | Path,
    start_time: datetime,
    end_time: datetime,
    orb_file_stem: str,
) -> dict[str, ep.Variable]:
    data_path_stem = f"{raw_data_path}/ARASE/YYYY/MM/"

    extraction_infos = [
        ep.ExtractionInfo(name_or_column="epoch", unit=ep.units.tt2000, result_key="Epoch"),
        ep.ExtractionInfo(name_or_column="pos_sm", unit=ep.units.RE, result_key="pos_sm"),
    ]

    orb_variables = ep.extract_variables_from_files(
        extraction_infos=extraction_infos,
        global_attribute_infos=global_attributes.ERG_PREDICTED_ORBIT,
        data_path=data_path_stem,
        file_name_stem=orb_file_stem,
        start_time=start_time,
        end_time=end_time,
        file_cadence="daily",
    )

    datetimes = [
        datetime.fromtimestamp(t, tz=timezone.utc) for t in orb_variables["Epoch"].get_data(ep.units.posixtime)
    ]

    # convert SM to GEO
    xsm_arr = orb_variables["pos_sm"].get_data(ep.units.RE).astype(np.float64)

    xgeo_arr = irbem.Coords().transform(datetimes, xsm_arr, ep.IRBEM_SYSAXIS_SM, ep.IRBEM_SYSAXIS_GEO)
    orb_variables["xGEO"] = ep.Variable(data=xgeo_arr, original_unit=ep.units.RE)

    # delete unused variables
    del orb_variables["pos_sm"]

    return orb_variables


def _get_mean_energy(e_min: NDArray[np.float64], e_max: NDArray[np.float64]) -> NDArray[np.float64]:
    b = 7.068e-3

    weighted_max = (1 / b) * np.exp(-b * e_max)
    weighted_min = (1 / b) * np.exp(-b * e_min)

    tmp = (weighted_min - weighted_max) / (e_max - e_min)

    return -np.log(tmp) / b


CLI_DEFAULTS = {
    "download": False,
}

PLOT_DEFAULTS = {
    "panels": ["Kp", "FEDU"],
    "FEDU": {
        "pitch_angle": 90 * u.deg,
        "energies": [500, 1000, 2000] * u.keV,
        "along": "L_star",
    },
}

if __name__ == "__main__":
    ep.run_recipe_cli(
        process_arase_xep_real_time,
        defaults=CLI_DEFAULTS,
        strategy=arase_xep_realtime_strategy,
        plot_defaults=PLOT_DEFAULTS,
    )
