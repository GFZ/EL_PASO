# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import irbem
import numpy as np
from astropy import units as u

import el_paso as ep
from el_paso.recipes.dmsp import DMSPSatellite
from el_paso.recipes.solar_wind_indices.process_solar_wind_indices import process_solar_wind_indices

logging.captureWarnings(capture=True)
logger = logging.getLogger(__name__)

TELE_ALPHA_ANGLES = np.array([0.0, 0.0])
TELE_BETA_ANGLES = np.array([-180.0, 90.0])


def dmsp_ssj_electron_strategy(
    processed_data_path: str | Path,
    mag_field: ep.typing.MagneticFieldLiteral,
    satellite: DMSPSatellite,
    save_strategy: Literal["netcdf"] = "netcdf",
) -> ep.SavingStrategy:
    """Saving strategy of the DMSP SSJ electron recipe.

    Args:
        processed_data_path (str | Path): Base directory of the processed data.
        mag_field (ep.typing.MagneticFieldLiteral): Magnetic field model the data was processed with.
        satellite (DMSPSatellite): Satellite the data belongs to.
        save_strategy (Literal["netcdf"]): Saving strategy of the output files. Defaults to "netcdf".

    Returns:
        ep.SavingStrategy: Daily NetCDF saving strategy.
    """
    file_format: ep.typing.MFSFormats = {"netcdf": "nc"}[save_strategy]
    return ep.saving_strategies.DailyLEORBStrategy(
        Path(processed_data_path),
        "DMSP",
        satellite,
        "SSJ",
        mag_field,
        data_standard=ep.data_standards.GFZStandard(),
        file_format=file_format,
    )


def process_dmsp_ssj_electrons(
    start_time: datetime,
    end_time: datetime,
    satellite: DMSPSatellite = "f17",
    mag_field: ep.typing.MagneticFieldLiteral = "T89",
    raw_data_path: str | Path = ".",
    processed_data_path: str | Path = ".",
    bin_cadence: timedelta = timedelta(seconds=10),
    num_cores: int = 16,
    save_strategy: Literal["netcdf"] = "netcdf",
    *,
    skip_existing: bool = True,
    save_indices_sw: bool = False,
    append: bool = False,
) -> None:
    """Process DMSP SSJ precipitating electron data into omnidirectional fluxes with magnetic field coordinates.

    This downloads and extracts SSM magnetometer data and SSJ precipitating electron/ion data for the
    given DMSP satellite and time range, bins both to a common 10-second cadence, and converts the SSJ
    differential energy flux into an omnidirectional differential flux (assuming a 90-degree SSJ-5
    field of view). It computes the spacecraft position in GEO coordinates, derives local pitch angles
    for the two SSJ telescopes from the SSM magnetic field, folds them around 90 degrees, and computes
    magnetic field model quantities (B_Calc, B_Eq, MLT, B_fofl, R_Eq, Alpha_Eq, Alpha_LC_Eq,
    Alpha_LC, Alpha_DLC, Alpha_DLC_Eq). The resulting variables are saved to disk using a daily LEO/RB
    saving strategy. Alpha_DLC is calculated in the IGRF field without external field model,
    independent of `mag_field`, while Alpha_DLC_Eq is mapped to the equator with `mag_field`,
    consistently with Alpha_Eq.

    Args:
        start_time (datetime): Start of the time range to process.
        end_time (datetime): End of the time range to process.
        satellite (DMSPSatellite): Identifier of the DMSP satellite to process ("f16", "f17" or "f18").
        mag_field (MagneticFieldLiteral): Magnetic field model used for the derived quantities.
        raw_data_path (str | Path): Base directory used for downloading and locating the raw SSM/SSJ CDF files.
        processed_data_path (str | Path): Base directory in which the processed output files are saved.
        bin_cadence (timedelta): Time cadence used to bin the SSM and SSJ variables.
        num_cores (int): Number of CPU cores used for the magnetic field computations.
        skip_existing (bool): If True, skip downloading files that already exist locally.
                                            Defaults to True.
        save_strategy (Literal["netcdf"]): The saving strategy used to write the processed
                                                    data. DMSP SSJ electron data only supports a single
                                                    netCDF-based strategy.
        save_indices_sw (bool): If True, also save all solar wind indices and parameters,
            independent of this recipe's own output. Defaults to False.
        append (bool): If True, append to existing output files instead of overwriting them.
            Defaults to False.
    """
    data_path_stem = f"{raw_data_path}/DMSP/{satellite}/YYYY/MM/"

    ssm_url = f"https://spdf.gsfc.nasa.gov/pub/data/dmsp/dmsp{satellite}/ssm/magnetometer/YYYY/"

    ssm_file_name_stem = "dmsp-" + satellite + "_ssm_magnetometer_YYYYMMDD_.{6}.cdf"

    ep.download(
        start_time,
        end_time,
        save_path=data_path_stem,
        file_cadence="daily",
        download_url=ssm_url,
        file_name_stem=ssm_file_name_stem,
        skip_existing=skip_existing,
    )

    ssj_url = f"https://spdf.gsfc.nasa.gov/pub/data/dmsp/dmsp{satellite}/ssj/precipitating-electrons-ions/YYYY/"

    ssj_file_name_stem = "dmsp-" + satellite + "_ssj_precipitating-electrons-ions_YYYYMMDD_.{6}.cdf"

    ep.download(
        start_time,
        end_time,
        save_path=data_path_stem,
        file_cadence="daily",
        download_url=ssj_url,
        file_name_stem=ssj_file_name_stem,
        skip_existing=skip_existing,
    )

    ep.exit_if_download_only()

    ssm_vars = _get_ssm_variables(ssm_file_name_stem, data_path_stem, start_time, end_time)
    ssj_vars = _get_ssj_variables(ssj_file_name_stem, data_path_stem, start_time, end_time)

    time_bin_methods_ssm = {
        "b_brf": ep.TimeBinMethod.NanMean,
    }
    binned_time_var = ep.processing.bin_by_time(
        time_variable=ssm_vars["time"],
        variables=ssm_vars,
        time_bin_method_dict=time_bin_methods_ssm,
        time_binning_cadence=bin_cadence,
        start_time=start_time,
        end_time=end_time,
    )

    time_bin_methods_ssj = {
        "diff_energy_flux": ep.TimeBinMethod.NanMedian,
        "diff_energy": ep.TimeBinMethod.Repeat,
        "R_geo": ep.TimeBinMethod.NanMean,
        "lat_geo": ep.TimeBinMethod.NanMean,
        "lon_geo": ep.TimeBinMethod.NanMean,
    }

    _ = ep.processing.bin_by_time(
        time_variable=ssj_vars["time"],
        variables=ssj_vars,
        time_bin_method_dict=time_bin_methods_ssj,
        time_binning_cadence=bin_cadence,
        start_time=start_time,
        end_time=end_time,
    )

    # calculate differential omnidirectional flux
    ssj_vars["diff_energy_flux"].apply_thresholds_on_data(lower_threshold=0)

    en = ssj_vars["diff_energy"].get_data(u.eV)
    sort_idx = np.argsort(en[0, :])
    ssj_vars["diff_energy"].set_data(en[:, sort_idx], unit=u.eV)

    diff_flux = ssj_vars["diff_energy_flux"].get_data().astype(np.float64)
    diff_flux = diff_flux[:, sort_idx]
    diff_flux /= ssj_vars["diff_energy"].get_data(u.eV)

    diff_omni_flux = 4 * np.pi * diff_flux  # SSJ-5 observes 90 deg FOV

    diff_omni_flux = diff_omni_flux[:, :, np.newaxis]  # add pitch angle dimension
    ssj_vars["diff_omni_flux"] = ep.Variable(data=diff_omni_flux, original_unit=(u.cm**2 * u.s * u.eV) ** (-1))

    del ssj_vars["diff_energy_flux"]

    # calculate xGEO
    geo_spherical = np.vstack(
        (
            ssj_vars["R_geo"].get_data(ep.units.RE).astype(np.float64),
            ssj_vars["lat_geo"].get_data(u.deg).astype(np.float64),
            ssj_vars["lon_geo"].get_data(u.deg).astype(np.float64),
        )
    ).T

    datetimes = [datetime.fromtimestamp(t, tz=timezone.utc) for t in binned_time_var.get_data(ep.units.posixtime)]
    xgeo_data = irbem.Coords().transform(
        datetimes,
        geo_spherical,
        ep.IRBEM_SYSAXIS_SPH,
        ep.IRBEM_SYSAXIS_GEO,
    )
    xgeo_var = ep.Variable(data=xgeo_data, original_unit=ep.units.RE)

    # calculate pitch angles
    tele_alpha_angles_var = ep.Variable(data=TELE_ALPHA_ANGLES, original_unit=u.deg)
    tele_beta_angles_var = ep.Variable(data=TELE_BETA_ANGLES, original_unit=u.deg)
    local_pa_var = ep.processing.compute_pitch_angles_for_telescopes(
        ssm_vars["b_brf"],
        tele_alpha_angles_var,
        tele_beta_angles_var,
    )
    local_pa_var.set_data(local_pa_var.get_data()[:, np.newaxis, :], unit="same")

    # fold pitch angles around 90 degree
    local_pa = local_pa_var.get_data(u.degree)
    local_pa_folded = np.where(local_pa > 90, 180 - local_pa, local_pa)
    local_pa_var.set_data(local_pa_folded, unit=u.degree)

    # Calculate magnetic field variables
    variables_to_compute: ep.processing.VariableRequest = [
        ("B_Calc", mag_field),
        ("B_Eq", mag_field),
        ("MLT", mag_field),
        ("B_fofl", mag_field),
        ("R_Eq", mag_field),
        ("Alpha_Eq", mag_field),
        ("Alpha_LC_Eq", mag_field),
        ("Alpha_LC", mag_field),
        ("Alpha_DLC", "Dip"),
        ("Alpha_DLC_Eq", mag_field),
    ]

    magnetic_field_variables = ep.processing.compute_magnetic_field_variables(
        time_var=binned_time_var,
        xgeo_var=xgeo_var,
        energy_var=ssj_vars["diff_energy"],
        pa_local_var=local_pa_var,
        particle_species="electron",
        variables_to_compute=variables_to_compute,
        irbem_options=irbem.IrbemOptions(),
        num_cores=num_cores,
    )

    variables_to_save: ep.typing.VariablesDict = {
        "Epoch": binned_time_var,
        "FEDO": ssj_vars["diff_omni_flux"],
        "Energy_FEDO": ssj_vars["diff_energy"],
        "Alpha_range": local_pa_var,
        "Alpha_Eq_range": magnetic_field_variables[f"Alpha_Eq_{mag_field}"],
        "R_Eq": magnetic_field_variables[f"R_Eq_{mag_field}"],
        "MLT": magnetic_field_variables[f"MLT_{mag_field}"],
        "B_Calc": magnetic_field_variables[f"B_Calc_{mag_field}"],
        "B_Eq": magnetic_field_variables[f"B_Eq_{mag_field}"],
        "Position": xgeo_var,
        "Position_geo_alt": ssj_vars["R_geo"],
        "Position_geo_lat": ssj_vars["lat_geo"],
        "Position_geo_lon": ssj_vars["lon_geo"],
        "Alpha_LC": magnetic_field_variables[f"Alpha_LC_{mag_field}"],
        "Alpha_LC_Eq": magnetic_field_variables[f"Alpha_LC_Eq_{mag_field}"],
        "Alpha_DLC": magnetic_field_variables["Alpha_DLC_Dip"],
        "Alpha_DLC_Eq": magnetic_field_variables[f"Alpha_DLC_Eq_{mag_field}"],
    }

    saving_strategy = dmsp_ssj_electron_strategy(processed_data_path, mag_field, satellite, save_strategy)

    ep.save(variables_to_save, saving_strategy, start_time, end_time, time_var=binned_time_var, append=append)

    if save_indices_sw:
        process_solar_wind_indices(
            start_time,
            end_time,
            processed_data_path=processed_data_path,
            bin_cadence=bin_cadence,
        )


def _get_ssm_variables(
    file_name_stem: str,
    data_path_stem: str | Path,
    start_time: datetime,
    end_time: datetime,
) -> dict[str, ep.Variable]:
    extraction_infos = [
        ep.ExtractionInfo(name_or_column="Epoch", unit=ep.units.cdf_epoch, result_key="time"),
        ep.ExtractionInfo(name_or_column="B_SC_OBS_ORIG", unit=u.nT, result_key="b_brf"),
    ]

    return ep.extract_variables_from_files(
        start_time,
        end_time,
        file_cadence="daily",
        data_path=data_path_stem,
        file_name_stem=file_name_stem,
        extraction_infos=extraction_infos,
        global_attribute_infos=["Rules_of_use", "PI_name", "PI_affiliation", "Data_version", "Logical_source"],
    )


def _get_ssj_variables(
    file_name_stem: str,
    data_path_stem: str | Path,
    start_time: datetime,
    end_time: datetime,
) -> dict[str, ep.Variable]:
    extraction_infos = [
        ep.ExtractionInfo(name_or_column="Epoch", unit=ep.units.cdf_epoch, result_key="time"),
        ep.ExtractionInfo(
            name_or_column="ELE_DIFF_ENERGY_FLUX",
            unit=u.eV * (u.cm**2 * u.s * u.eV * u.sr) ** (-1),
            result_key="diff_energy_flux",
        ),
        ep.ExtractionInfo(
            name_or_column="CHANNEL_ENERGIES", unit=u.eV, result_key="diff_energy", is_time_dependent=False
        ),
        ep.ExtractionInfo(name_or_column="SC_GEOCENTRIC_R", unit=u.km, result_key="R_geo"),
        ep.ExtractionInfo(name_or_column="SC_GEOCENTRIC_LAT", unit=u.deg, result_key="lat_geo"),
        ep.ExtractionInfo(name_or_column="SC_GEOCENTRIC_LON", unit=u.deg, result_key="lon_geo"),
    ]

    return ep.extract_variables_from_files(
        start_time,
        end_time,
        file_cadence="daily",
        data_path=data_path_stem,
        file_name_stem=file_name_stem,
        extraction_infos=extraction_infos,
        global_attribute_infos=["Rules_of_use", "PI_name", "PI_affiliation", "Data_version", "Logical_source"],
    )


CLI_DEFAULTS = {
    "raw_data_path": "dmsp/raw/",
    "processed_data_path": "dmsp/processed/",
}

PLOT_DEFAULTS = {
    "panels": ["Kp", "FEDO", "R_Eq", "MLT"],
}

if __name__ == "__main__":
    ep.run_recipe_cli(
        process_dmsp_ssj_electrons,
        defaults=CLI_DEFAULTS,
        strategy=dmsp_ssj_electron_strategy,
        plot_defaults=PLOT_DEFAULTS,
    )
