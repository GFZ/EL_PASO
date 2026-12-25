# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0
import logging
import os
import typing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import irbem
import numpy as np
from astropy import units as u
from dotenv import load_dotenv

import el_paso as ep
from el_paso.recipes import _global_attributes as global_attributes
from el_paso.recipes.solar_wind_indices.process_solar_wind_indices import process_solar_wind_indices
from el_paso.utils import timed_function

CHI2_BAD_QUALITY_THRESHOLD = 2
EPT_ENERGY_LIMITS = [0.5, 0.6, 0.7, 0.8, 1.0, 2.4, 8.0]
EPT_ELECTRON_CORRECTION_FACTORS = [2, 5, 3, 4, 10, 10]

logger = logging.getLogger(__name__)


def probav_ept_electron_gfz_strategy(
    processed_data_path: str | Path, mag_field: ep.typing.MagneticFieldLiteral
) -> ep.SavingStrategy:
    """Legacy GFZ .mat saving strategy for PROBA-V EPT electrons."""
    return ep.saving_strategies.GFZStrategy(Path(processed_data_path), "PROBAV", "probav", "ept", mag_field)


def probav_ept_electron_netcdf_strategy(
    processed_data_path: str | Path,
    mag_field: ep.typing.MagneticFieldLiteral,
    *,
    file_format: ep.typing.MFSFormats = ".nc",
) -> ep.SavingStrategy:
    """Daily LEO/RB NetCDF saving strategy for PROBA-V EPT electrons."""
    return ep.saving_strategies.DailyLEORBStrategy(
        Path(processed_data_path),
        "PROBAV",
        "probav",
        "ept",
        mag_field,
        data_standard=ep.data_standards.GFZStandard(),
        file_format=file_format,
    )


load_dotenv()


def probav_ept_electron_strategy(
    processed_data_path: str | Path,
    mag_field: ep.typing.MagneticFieldLiteral,
    save_strategy: typing.Literal["gfz", "netcdf"] = "netcdf",
) -> ep.SavingStrategy:
    """Saving strategy of the PROBA-V EPT electron recipe.

    Args:
        processed_data_path (str | Path): Base directory of the processed data.
        mag_field (ep.typing.MagneticFieldLiteral): Magnetic field model the data was processed with.
        save_strategy (typing.Literal["gfz", "netcdf"]): Saving strategy of the output files. Defaults to "netcdf".

    Returns:
        ep.SavingStrategy: Legacy GFZ strategy for "gfz", otherwise a monthly or daily NetCDF strategy.
    """
    if save_strategy == "gfz":
        return probav_ept_electron_gfz_strategy(processed_data_path, mag_field)

    return probav_ept_electron_netcdf_strategy(processed_data_path, mag_field)


@timed_function("process_ept_electron_fluxes")
def process_ept_electron_fluxes(
    start_time: datetime,
    end_time: datetime,
    satellite: typing.Literal["probav"] = "probav",
    mag_field: ep.typing.MagneticFieldLiteral = "T89",
    raw_data_path: str | Path = ".",
    processed_data_path: str | Path = ".",
    bin_cadence: timedelta = timedelta(seconds=10),
    num_cores: int = 16,
    client_id: str | None = None,
    client_secret: str | None = None,
    save_strategy: typing.Literal["gfz", "netcdf"] = "netcdf",
    skip_existing: bool = True,  # noqa: FBT001, FBT002,
    *,
    apply_correction_factors: bool = False,
    calculate_Lstar: bool = False,
    save_indices_sw: bool = False,
    append: bool = True,
) -> None:
    """Process PROBA-V EPT electron flux data into pitch-angle-resolved fluxes with magnetic field coordinates.

    This downloads the PROBA-V EPT L1d data for the given time range from the ESA SWE service,
    extracts the per-channel differential electron fluxes, quality flag (chi2), local pitch angle,
    timestamps, and spacecraft position, and combines the six energy channels into a single FEDU
    flux variable. Values with a chi2 quality flag above a fixed threshold are masked to NaN. The
    local pitch angle is folded around 90 degrees, the timestamps are converted to POSIX time, and
    center energies are computed from a fixed set of energy limits. The data is then time-binned to
    `bin_cadence`, the spacecraft position is transformed from spherical to GEO coordinates, and
    magnetic field model quantities (B_Calc, B_Eq, MLT_Eq, R_Eq, Alpha_Eq, L_m, Alpha_LC, Alpha_LC_Eq,
    Alpha_DLC, Alpha_DLC_Eq) are computed using `mag_field`. Alpha_DLC is calculated in the IGRF field
    without external field model, independent of `mag_field`, while Alpha_DLC_Eq is mapped to the
    equator with `mag_field`, consistently with Alpha_Eq. The resulting variables are saved to disk
    (appending to existing files) using a GFZ and/or NetCDF daily LEO/RB saving strategy depending on `save_strategy`.

    Args:
        start_time (datetime): Start of the time range to process.
        end_time (datetime): End of the time range to process.
        satellite (Literal["probav"]): Identifier of the satellite/platform to process.
            PROBA-V is a single-platform mission, so this has only one value.
        mag_field (MagneticFieldLiteral): Magnetic field model used for the derived quantities.
        raw_data_path (str | Path): Base directory used for downloading and locating the raw EPT data files.
        processed_data_path (str | Path): Base directory in which the processed output files are saved.
        bin_cadence (timedelta): Time binning cadence applied to the extracted variables.
        num_cores (int): Number of CPU cores used for the magnetic field computations.
        client_id (str | None): Client ID for the ESA SWE authentication. If None, it is read
            from the `CLIENT_ID` environment variable.
        client_secret (str | None): Client secret for the ESA SWE authentication. If None, it
            is read from the `CLIENT_SECRET` environment variable.
        save_strategy (typing.Literal["gfz", "netcdf"]): Which saving strategy (or
            strategies) to use for the processed output.
        skip_existing (bool): If True, skip downloading files that already exist locally.
        apply_correction_factors (bool): Flag whether to apply correction factors to fluxes.
        calculate_Lstar (bool): If True, also compute the L* magnetic field quantity.
            Defaults to False.
        save_indices_sw (bool): If True, also save all solar wind indices and parameters,
            independent of this recipe's own output. Defaults to False.
        append (bool): If True, append to existing output files instead of overwriting them.
            Defaults to True.

    Raises:
        ValueError: If `client_id` or `client_secret` is not provided and not available via the
            `CLIENT_ID`/`CLIENT_SECRET` environment variables.
    """
    del satellite

    if client_id is None:
        client_id = os.environ.get("CLIENT_ID")
    if client_secret is None:
        client_secret = os.environ.get("CLIENT_SECRET")

    if client_id is None:
        msg = "Client ID not found! Either load it from environment variables or pass it as an argument."
        raise ValueError(msg)

    if client_secret is None:
        msg = "Client secret not found! Either load it from environment variables or pass it as an argument."
        raise ValueError(msg)

    data_path_stem = f"{raw_data_path}/PROBAV/YYYY/MM/"

    url = "https://sso-csr-ucl-ac-be.content.swe.s2p.esa.int/r109_111/ascii/YYYYMM/PROBAV_EPT_YYYYMMDD_L1d.dat.gz"
    rename_file_name_stem = "PROBAV_ept_YYYYMMDD_L1d.csv"

    ep.download(
        start_time,
        end_time,
        save_path=data_path_stem,
        method="esa_swe",
        file_cadence="daily",
        download_url=url,
        file_name_stem="",
        rename_file_name_stem=rename_file_name_stem,
        authentication_info=(client_id, client_secret),
        skip_existing=skip_existing,
    )

    ep.exit_if_download_only()

    flux_unit = typing.cast("u.Unit", (u.cm**2 * u.s * u.sr * u.MeV) ** (-1))

    extraction_infos = [
        ep.ExtractionInfo(result_key="year", name_or_column="Y", unit=u.dimensionless_unscaled, np_dtype=np.int32),
        ep.ExtractionInfo(result_key="month", name_or_column="M", unit=u.dimensionless_unscaled, np_dtype=np.int32),
        ep.ExtractionInfo(result_key="day", name_or_column="D", unit=u.dimensionless_unscaled, np_dtype=np.int32),
        ep.ExtractionInfo(result_key="hour", name_or_column="H", unit=u.dimensionless_unscaled, np_dtype=np.int32),
        ep.ExtractionInfo(result_key="minute", name_or_column="MI", unit=u.dimensionless_unscaled, np_dtype=np.int32),
        ep.ExtractionInfo(result_key="second", name_or_column="S", unit=u.dimensionless_unscaled, np_dtype=np.int32),
        ep.ExtractionInfo(
            result_key="millisecond", name_or_column="mS", unit=u.dimensionless_unscaled, np_dtype=np.int32
        ),
        ep.ExtractionInfo(result_key="flag", name_or_column="FLAG", unit=u.dimensionless_unscaled),
        ep.ExtractionInfo(result_key="chi2", name_or_column="e-Chi2", unit=u.dimensionless_unscaled),
        ep.ExtractionInfo(result_key="ch0", name_or_column="e-fl-00", unit=flux_unit),
        ep.ExtractionInfo(result_key="ch1", name_or_column="e-fl-01", unit=flux_unit),
        ep.ExtractionInfo(result_key="ch2", name_or_column="e-fl-02", unit=flux_unit),
        ep.ExtractionInfo(result_key="ch3", name_or_column="e-fl-03", unit=flux_unit),
        ep.ExtractionInfo(result_key="ch4", name_or_column="e-fl-04", unit=flux_unit),
        ep.ExtractionInfo(result_key="ch5", name_or_column="e-fl-05", unit=flux_unit),
        ep.ExtractionInfo(result_key="PA_local", name_or_column="Pitch", unit=u.deg),
        ep.ExtractionInfo(result_key="rad", name_or_column="Rad", unit=u.km),
        ep.ExtractionInfo(result_key="lon", name_or_column="Long", unit=u.deg),
        ep.ExtractionInfo(result_key="lat", name_or_column="Lat", unit=u.deg),
    ]

    variables = ep.extract_variables_from_files(
        start_time,
        end_time,
        file_cadence="daily",
        data_path=data_path_stem,
        file_name_stem=rename_file_name_stem,
        extraction_infos=extraction_infos,
        global_attribute_infos=global_attributes.PROBAV_EPT_ASCII,
        pd_read_csv_kwargs={"sep": r"\s+", "header": 24},
    )

    # create flux variable
    flux_data = np.stack(
        [
            variables["ch0"].get_data(),
            variables["ch1"].get_data(),
            variables["ch2"].get_data(),
            variables["ch3"].get_data(),
            variables["ch4"].get_data(),
            variables["ch5"].get_data(),
        ]
    ).T
    flux_data = flux_data[:, :, np.newaxis]
    variables["FEDU"] = ep.Variable(data=flux_data, original_unit=flux_unit)
    del variables["ch0"], variables["ch1"], variables["ch2"], variables["ch3"], variables["ch4"], variables["ch5"]

    variables["FEDU"].apply_thresholds_on_data(lower_threshold=1e-21)

    if apply_correction_factors:
        variables["FEDU"].set_data(
            variables["FEDU"].get_data() * np.asarray(EPT_ELECTRON_CORRECTION_FACTORS)[np.newaxis, :, np.newaxis],  # ty: ignore[unsupported-operator]
            unit="same",
        )
        variables["FEDU"].metadata.add_processing_note(
            f"Applied correction factors: {', '.join(str(f) for f in EPT_ELECTRON_CORRECTION_FACTORS)}"
        )
        logger.info("Applied flux correction factors.")

    # apply chi-2 quality check
    variables["FEDU"].apply_mask(variables["chi2"].get_data().astype(np.float64) < CHI2_BAD_QUALITY_THRESHOLD)
    variables["FEDU"].metadata.add_processing_note(
        f"Values with CHI2 >= {CHI2_BAD_QUALITY_THRESHOLD:0.1f} are set to NaN."
    )

    # expand PA variable
    variables["PA_local"].set_data(variables["PA_local"].get_data()[:, np.newaxis], unit="same")
    pa_arr = variables["PA_local"].get_data(u.deg)
    pa_arr = np.where(pa_arr > 90, 180 - pa_arr, pa_arr)
    variables["PA_local"].set_data(pa_arr, unit=u.deg)

    # create Epoch variable
    epoch_datetime = [
        datetime(y, m, d, h, mi, s, int(ms), tzinfo=timezone.utc)
        for (y, m, d, h, mi, s, ms) in zip(
            variables["year"].get_data(),
            variables["month"].get_data(),
            variables["day"].get_data(),
            variables["hour"].get_data(),
            variables["minute"].get_data(),
            variables["second"].get_data(),
            variables["millisecond"].get_data().astype(np.int32) * 1e3,
            strict=True,
        )
    ]
    epoch_data = [t.timestamp() for t in epoch_datetime]

    variables["Epoch"] = ep.Variable(data=np.asarray(epoch_data), original_unit=ep.units.posixtime)
    del variables["year"], variables["month"], variables["day"], variables["hour"], variables["minute"]
    del variables["second"], variables["millisecond"]

    # calculate mean of energy limits to get center energies
    energy_data = np.convolve(EPT_ENERGY_LIMITS, np.ones(2), "valid") / 2
    variables["Energy_FEDU"] = ep.Variable(data=energy_data, original_unit=u.MeV)
    variables["Energy_FEDU"].metadata.add_processing_note(
        f"Created by calculating center energies from {', '.join(map(str, EPT_ENERGY_LIMITS))}."
    )

    time_bin_methods = {
        "Energy_FEDU": ep.TimeBinMethod.Repeat,
        "rad": ep.TimeBinMethod.NanMean,
        "lat": ep.TimeBinMethod.NanMean,
        "lon": ep.TimeBinMethod.NanMean,
        "PA_local": ep.TimeBinMethod.NanMean,
        "FEDU": ep.TimeBinMethod.NanMedian,
    }

    binned_time_var = ep.processing.bin_by_time(
        variables["Epoch"], variables, time_bin_methods, bin_cadence, start_time=start_time, end_time=end_time
    )

    xsph_arr = np.stack(
        (
            variables["rad"].get_data(ep.units.RE),
            variables["lat"].get_data(u.degree),
            variables["lon"].get_data(u.degree),
        )
    ).T.astype(np.float64)
    model_coord = irbem.Coords()

    epoch_datetime = [datetime.fromtimestamp(t, tz=timezone.utc) for t in binned_time_var.get_data()]
    xgeo_arr = model_coord.transform(epoch_datetime, xsph_arr, ep.IRBEM_SYSAXIS_SPH, ep.IRBEM_SYSAXIS_GEO)
    variables["xGEO"] = ep.Variable(data=xgeo_arr, original_unit=ep.units.RE)

    del variables["rad"], variables["lon"], variables["lat"]

    variables_to_compute: ep.processing.VariableRequest = [
        ("B_Calc", mag_field),
        ("B_Eq", mag_field),
        ("MLT_Eq", mag_field),
        ("R_Eq", mag_field),
        ("Alpha_Eq", mag_field),
        ("L_m", mag_field),
        ("Alpha_LC", mag_field),
        ("Alpha_LC_Eq", mag_field),
        ("Alpha_DLC", "Dip"),
        ("Alpha_DLC_Eq", mag_field),
    ]

    if calculate_Lstar:
        variables_to_compute.append(("L_star", mag_field))

    magnetic_field_variables = ep.processing.compute_magnetic_field_variables(
        time_var=binned_time_var,
        xgeo_var=variables["xGEO"],
        energy_var=variables["Energy_FEDU"],
        pa_local_var=variables["PA_local"],
        particle_species="electron",
        variables_to_compute=variables_to_compute,
        irbem_options=irbem.IrbemOptions(
            lstar_quantity=irbem.LstarQuantity.LSTAR if calculate_Lstar else irbem.LstarQuantity.NONE,
        ),
        num_cores=num_cores,
    )

    variables |= magnetic_field_variables

    variables_to_save: ep.typing.VariablesDict = {
        "Epoch": binned_time_var,
        "FEDU": variables["FEDU"],
        "Energy_FEDU": variables["Energy_FEDU"],
        "Alpha": variables["PA_local"],
        "Alpha_Eq": magnetic_field_variables[f"Alpha_Eq_{mag_field}"],
        "R_Eq": magnetic_field_variables[f"R_Eq_{mag_field}"],
        "MLT": magnetic_field_variables[f"MLT_Eq_{mag_field}"],
        "L_m": magnetic_field_variables[f"L_m_{mag_field}"],
        "B_Calc": magnetic_field_variables[f"B_Calc_{mag_field}"],
        "B_Eq": magnetic_field_variables[f"B_Eq_{mag_field}"],
        "Alpha_LC": magnetic_field_variables[f"Alpha_LC_{mag_field}"],
        "Alpha_LC_Eq": magnetic_field_variables[f"Alpha_LC_Eq_{mag_field}"],
        "Alpha_DLC": magnetic_field_variables["Alpha_DLC_Dip"],
        "Alpha_DLC_Eq": magnetic_field_variables[f"Alpha_DLC_Eq_{mag_field}"],
        "Position": variables["xGEO"],
    }

    if calculate_Lstar:
        variables_to_save["L_star"] = magnetic_field_variables[f"L_star_{mag_field}"]

    strategy = probav_ept_electron_strategy(processed_data_path, mag_field, save_strategy)

    ep.save(variables_to_save, strategy, start_time, end_time, time_var=binned_time_var, append=append)

    if save_indices_sw:
        process_solar_wind_indices(
            start_time,
            end_time,
            processed_data_path=processed_data_path,
            bin_cadence=bin_cadence,
        )


PLOT_DEFAULTS = {
    "panels": ["Kp", "FEDU"],
    "FEDU": {
        "pitch_angle": 90 * u.deg,
        "energies": [500, 1000, 2000] * u.keV,
        "along": "L_m",
    },
}

if __name__ == "__main__":
    ep.run_recipe_cli(process_ept_electron_fluxes, strategy=probav_ept_electron_strategy, plot_defaults=PLOT_DEFAULTS)
