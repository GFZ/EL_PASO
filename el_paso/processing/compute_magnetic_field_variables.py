# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import atexit
import dataclasses
import logging
import os
import typing
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
from astropy import units as u
from joblib import Memory

import el_paso as ep
import el_paso.processing.magnetic_field_utils as mag_utils
from el_paso import Variable
from el_paso.cache import clear_cache_on_success, get_cache_dir
from el_paso.processing.compute_electron_gyrofrequency import compute_electron_gyrofrequency
from el_paso.typing import MagFieldVarTypes, MagneticFieldLiteral
from el_paso.utils import make_dict_hashable, timed_function

if TYPE_CHECKING:
    import irbem

    from el_paso.typing import VariablesDict

logger = logging.getLogger(__name__)

VariableRequest = list[tuple[MagFieldVarTypes, MagneticFieldLiteral | mag_utils.MagneticField]]
"""Type alias for a request to compute magnetic field variables, consisting of a list of tuples where each tuple
    specifies the variable type and the magnetic field model to use for its computation."""


class MagFieldVar(NamedTuple):
    """A named tuple to represent a request for a magnetic field variable.

    Attributes:
        type (MagFieldVarTypes): The type of magnetic field variable to compute (e.g., "B_local", "Lstar").
        mag_field (str | mag_utils.MagneticField): The magnetic field model to use for the computation .
    """

    type: MagFieldVarTypes
    mag_field: str | mag_utils.MagneticField


_cleanup_registered = False


def compute_magnetic_field_variables(
    time_var: Variable,
    xgeo_var: Variable,
    variables_to_compute: VariableRequest,
    irbem_options: irbem.IrbemOptions,
    num_cores: int,
    indices_solar_wind: VariablesDict | None = None,
    pa_local_var: Variable | None = None,
    energy_var: Variable | None = None,
    particle_species: Literal["electron", "proton"] | None = None,
    *,
    irbem_lib_path: str | Path | None = None,
    cache_dir: str | Path | None = "_default_",
    overwrite_cache: bool = False,
) -> dict[str, Variable]:
    """Computes various magnetic field-related variables using the IRBEM library.

    This function serves as a wrapper to calculate a suite of magnetic field
    and related invariants (like L-star, MLT, B_local, B_eq, invariant Mu,
    and invariant K) based on provided time and geocentric coordinates. It
    leverages the IRBEM library for the underlying computations.

    Results are cached to disk by default so that a crash in downstream code
    does not force re-computation.  The cache is cleaned on graceful exit
    and stale entries (>7 days) are purged automatically at import time.
    Caching can be disabled by setting the env var 'EL_PASO_USE_MAG_FIELD_CACHE'
    to 'False'.

    Args:
        time_var (Variable): A Variable object containing time data. The data should be a 1D array of timestamps.
        xgeo_var (Variable): A Variable object containing geocentric (XGEO)
            coordinates. Expected to be a 2D array (time, 3) where the last
            dimension represents X, Y, Z coordinates.
        variables_to_compute (Sequence[tuple[MagFieldVarTypes, str | mag_utils.MagneticField]]):
            A sequence of tuples, where each tuple specifies a variable to compute. The first element is the
            variable type (e.g., "Lstar"), and the second is the magnetic field model to use (e.g., "IGRF").
        irbem_options (irbem.IrbemOptions): The IRBEM-LIB options for the IRBEM
            library calls, controlling aspects like model selection, bounce tracing, etc.
        num_cores (int): The number of CPU cores to use for parallel processing
            within IRBEM calls.
        indices_solar_wind (VariablesDict | None): Optional. A dictionary
            containing solar wind indices (e.g., "Kp", "Dst") as `Variable` objects.
            Defaults to None.
        pa_local_var (Variable | None): Optional. A Variable object containing
            local pitch angle data in degrees. Required if any pitch-angle dependent variables
            (e.g., "Alpha_Eq", "L_star", "InvMu", "InvK") are requested. Defaults to None.
        energy_var (Variable | None): Optional. A Variable object containing
            particle energy data in MeV. Required if "InvMu" is requested. Defaults to None.
        particle_species (Literal["electron", "proton"] | None): Optional. The
            species of particle (e.g., "electron", "proton"). Required if "InvMu"
            is requested. Defaults to None.
        irbem_lib_path (str | Path | None): Optional. The file path to the IRBEM library (e.g., "libirbem.so").
            Defaults to None, which uses the library bundled with the irbem package.
        cache_dir (str | Path | None): Directory for disk caching of results.
            ``"default"`` uses ``$HOME/.elpaso/joblib_cache``.  Pass an explicit
            path to use a custom location, or ``None`` to disable caching.
        overwrite_cache (bool): If ``True``, recompute and overwrite the cached
            result even when a cache hit exists.  The fresh result is still
            written to cache.  Defaults to ``False``.

    Returns:
        dict[str, Variable]: A dictionary where keys are the computed variable
        names and values are their corresponding `Variable` objects containing
        the calculated data and metadata.

    Raises:
        FileNotFoundError: If no IRBEM library object is found at the provided `irbem_lib_path`.
        ValueError:
            - If a pitch-angle dependent variable is requested but `pa_local_var` is not provided.
            - If an energy-dependent variable ("InvMu") is requested but `energy_var` is not provided.
            - If a particle-species dependent variable ("InvMu") is requested but `particle_species` is not provided.
        NotImplementedError: If a requested variable name in `variables_to_compute`
            is not supported by this function.

    Notes:
        - The function internally constructs an `IrbemInput` object for each unique
          magnetic field model encountered in `variables_to_compute`.
        - Intermediate computed variables (e.g., `B_eq`, `B_local`) are cached
          within the function to avoid redundant IRBEM calls when multiple
          dependent variables are requested.
        - With IGRF as the internal field model, `Alpha_DLC` and `Alpha_DLC_Eq` are traced once per call in the
          IGRF field without external field, for every requested field model, and kept as the critical mirror
          field of the drift shell. Each request converts it with `B_Calc` and `B_Eq` of its own model, so
          requesting e.g. `("Alpha_DLC", "Dip")` and `("Alpha_DLC_Eq", "T89")` traces the drift shells only once.
          For external field models this neglects their effect on the drift shell, which can lead to small
          deviations at L > 5. With other internal field models, the drift loss cone is traced in the requested
          model itself.
    """
    if cache_dir == "_default_":
        cache_dir = get_cache_dir()

    if (env_cache_flag := os.environ.get("EL_PASO_USE_MAG_FIELD_CACHE")) is not None:  # noqa: SIM102
        if env_cache_flag.strip().lower() in ("0", "false", "no", "off", ""):
            cache_dir = None

    if cache_dir is not None:
        global _cleanup_registered
        if not _cleanup_registered:
            atexit.register(clear_cache_on_success)
            _cleanup_registered = True

        memory = Memory(cache_dir, verbose=0)
        cached_fn = memory.cache(_compute_core, ignore=["num_cores", "irbem_lib_path"])

        call_args = (
            time_var,
            xgeo_var,
            variables_to_compute,
            irbem_options,
            num_cores,
            indices_solar_wind,
            pa_local_var,
            energy_var,
            particle_species,
        )
        if overwrite_cache:
            logger.info("Overwriting cached magnetic field variables (overwrite_cache=True).")
            computed_variables, _ = cached_fn.call(*call_args, irbem_lib_path=irbem_lib_path)
            logger.info("Magnetic field variables computed and cached at %s.", cache_dir)
            return computed_variables

        if cached_fn.check_call_in_cache(*call_args, irbem_lib_path=irbem_lib_path):
            logger.info("Loading magnetic field variables from cache at %s.", cache_dir)
        else:
            logger.info("No cache hit at %s — computing magnetic field variables.", cache_dir)

        return cached_fn(*call_args, irbem_lib_path=irbem_lib_path)

    return _compute_core(
        time_var,
        xgeo_var,
        variables_to_compute,
        irbem_options,
        num_cores,
        indices_solar_wind,
        pa_local_var,
        energy_var,
        particle_species,
        irbem_lib_path=irbem_lib_path,
    )


def _compute_core(
    time_var: Variable,
    xgeo_var: Variable,
    variables_to_compute: VariableRequest,
    irbem_options: irbem.IrbemOptions,
    num_cores: int,
    indices_solar_wind: VariablesDict | None = None,
    pa_local_var: Variable | None = None,
    energy_var: Variable | None = None,
    particle_species: Literal["electron", "proton"] | None = None,
    *,
    irbem_lib_path: str | Path | None = None,
) -> dict[str, Variable]:
    if irbem_lib_path is not None and not Path(irbem_lib_path).is_file():
        msg = f"No library object found under the provided irbem_lib_path: {irbem_lib_path}"
        raise FileNotFoundError(msg)

    mag_variables_to_compute = [
        MagFieldVar(mag_field_var[0], mag_field_var[1]) for mag_field_var in variables_to_compute
    ]

    if _requires_pa_var(mag_variables_to_compute) and pa_local_var is None:
        msg = "Pitch-angle dependent variable is requested but local pitch angles are not provided!"
        raise ValueError(msg)
    pa_local_var = typing.cast("Variable", pa_local_var)

    if _requires_energy_var(mag_variables_to_compute) and energy_var is None:
        msg = "Energy dependent variable is requested but energies are not provided!"
        raise ValueError(msg)
    energy_var = typing.cast("Variable", energy_var)

    if _requires_particle_species(mag_variables_to_compute) and particle_species is None:
        msg = "Particle-species dependent variable is requested but particle_species is not provided!"
        raise ValueError(msg)
    particle_species = typing.cast("Literal['electron', 'proton']", particle_species)

    # collect magnetic_field results in this dictionary
    computed_variables: dict[str, Variable] = {}
    var_names_to_compute: list[str] = []

    for mag_field_var in mag_variables_to_compute:
        var_type = mag_field_var.type
        mag_field = mag_field_var.mag_field

        if isinstance(mag_field, str):
            mag_field = mag_utils.MagneticField(mag_field)

        variable_name = mag_utils.create_var_name(var_type, mag_field)
        var_names_to_compute.append(variable_name)

        # check if the value has been calculated already
        if variable_name in computed_variables:
            continue

        indices_solar_wind_hashable = make_dict_hashable(indices_solar_wind)

        maginput = mag_utils.construct_maginput(time_var, mag_field, indices_solar_wind_hashable)

        irbem_input = mag_utils.IrbemInput(
            magnetic_field=mag_field,
            maginput=maginput,
            irbem_options=irbem_options,
            num_cores=num_cores,
            irbem_lib_path=irbem_lib_path,
        )

        computed_variables |= _get_result(
            var_type, xgeo_var, time_var, pa_local_var, energy_var, computed_variables, irbem_input, particle_species
        )

    # only return the requested variables
    return {
        var_name: computed_variables[var_name] for var_name in computed_variables if var_name in var_names_to_compute
    }


def _get_result(
    var_type: MagFieldVarTypes,
    xgeo_var: Variable,
    time_var: Variable,
    pa_local_var: Variable,
    energy_var: Variable,
    computed_vars: dict[str, Variable],
    irbem_input: mag_utils.IrbemInput,
    particle_species: Literal["electron", "proton"],
) -> dict[str, Variable]:
    """Helper function to get the result for a specific magnetic field variable.

    Args:
        var_type (MagFieldVarTypes): The type of magnetic field variable to compute.
        xgeo_var (Variable): Variable containing geocentric (XGEO) coordinates.
        time_var (Variable): Variable containing time data.
        pa_local_var (Variable): Variable containing local pitch angles.
        energy_var (Variable): Variable containing particle energies.
        computed_vars (dict[str, Variable]): A dictionary of already computed variables to reuse.
        irbem_input (mag_utils.IrbemInput): A named tuple containing all necessary IRBEM inputs.
        particle_species (Literal["electron", "proton"]): The species of the particle.

    Returns:
        dict[str, Variable]: A dictionary containing the newly computed variables.

    Raises:
        NotImplementedError: If the requested variable type is not supported.
    """
    match var_type:
        case "B_Calc":
            result_dict = mag_utils.get_local_B_field(xgeo_var, time_var, irbem_input)

        case "B_fofl":
            result_dict = mag_utils.get_footpoint_atmosphere(xgeo_var, time_var, irbem_input)

        case "B_mirr":
            result_dict = mag_utils.get_mirror_point(xgeo_var, time_var, pa_local_var, irbem_input)

        case "MLT":
            result_dict = mag_utils.get_MLT(xgeo_var, time_var, irbem_input)

        case "R_Eq" | "B_Eq" | "xGEO_Eq" | "MLT_Eq":
            result_dict = mag_utils.get_magequator(xgeo_var, time_var, irbem_input)

        case "f_ce" | "f_ce_Eq":
            result_dict = _get_electron_gyrofrequency(
                var_type,
                xgeo_var,
                time_var,
                computed_vars,
                irbem_input,
            )

        case "L_star" | "L_m" | "I":
            result_dict = mag_utils.get_Lstar(xgeo_var, time_var, pa_local_var, irbem_input)

        case "Alpha_Eq":
            result_dict = _get_pa_eq(
                xgeo_var,
                time_var,
                pa_local_var,
                computed_vars,
                irbem_input,
            )

        case "InvMu":
            result_dict = _get_invariant_mu(
                xgeo_var,
                time_var,
                pa_local_var,
                energy_var,
                computed_vars,
                irbem_input,
                particle_species,
            )

        case "InvK":
            result_dict = _get_invariant_K(
                xgeo_var,
                time_var,
                pa_local_var,
                computed_vars,
                irbem_input,
            )

        case "Alpha_LC_Eq":
            result_dict = _get_eq_loss_cone_angle(
                xgeo_var,
                time_var,
                computed_vars,
                irbem_input,
            )

        case "Alpha_LC":
            result_dict = _get_local_loss_cone_angle(
                xgeo_var,
                time_var,
                computed_vars,
                irbem_input,
            )

        case "Alpha_DLC" | "Alpha_DLC_Eq":
            if _uses_igrf_drift_shell(irbem_input):
                result_dict = _get_drift_loss_cone_of_igrf_drift_shell(xgeo_var, time_var, computed_vars, irbem_input)
            else:
                result_dict = mag_utils.get_drift_loss_cone(xgeo_var, time_var, irbem_input)

        case _:
            msg = f"Variable '{var_type}' is not implemented in compute_magnetic_field_variables."
            raise NotImplementedError(msg)

    return result_dict


def _requires_particle_species(vars_to_compute: list[MagFieldVar]) -> bool:
    """Checks if any of the requested magnetic field variables require particle species information.

    Args:
        vars_to_compute (list[MagFieldVar]): A list of named tuples specifying the variables to compute.

    Returns:
        bool: True if "InvMu" is in the list of variables to compute, False otherwise.
    """
    var_types = [mag_field_var.type for mag_field_var in vars_to_compute]

    return any(var_type == "InvMu" for var_type in var_types)


def _requires_energy_var(vars_to_compute: list[MagFieldVar]) -> bool:
    """Checks if any of the requested magnetic field variables require energy data.

    Args:
        vars_to_compute (list[MagFieldVar]): A list of named tuples specifying the variables to compute.

    Returns:
        bool: True if "InvMu" is in the list of variables to compute, False otherwise.
    """
    var_types = [mag_field_var.type for mag_field_var in vars_to_compute]

    return any(var_type == "InvMu" for var_type in var_types)


def _requires_pa_var(vars_to_compute: list[MagFieldVar]) -> bool:
    """Checks if any of the requested magnetic field variables require local pitch angle data.

    Args:
        vars_to_compute (list[MagFieldVar]): A list of named tuples specifying the variables to compute.

    Returns:
        bool: True if any of the specified variables require pitch angle data, False otherwise.
    """
    var_types = [mag_field_var.type for mag_field_var in vars_to_compute]

    return any(var_type in ["L_star", "Alpha_Eq", "InvMu", "InvK", "B_mirr", "I", "L_m"] for var_type in var_types)


@timed_function("Electron gyrofrequency calculation")
def _get_electron_gyrofrequency(
    var_type: Literal["f_ce", "f_ce_Eq"],
    xgeo_var: Variable,
    time_var: Variable,
    computed_vars: dict[str, Variable],
    irbem_input: mag_utils.IrbemInput,
) -> dict[str, Variable]:
    """Calculates the electron gyrofrequency from the modelled magnetic field strength.

    The gyrofrequency follows from the field strength alone, so it inherits the magnetic field
    model: `f_ce` uses the field at the satellite, `f_ce_Eq` the field at the magnetic equator
    of the same field line.

    Note that this is the gyrofrequency of the *modelled* field. A recipe holding a
    magnetometer observation is usually better served computing it from that measurement
    directly, which does not depend on a field model at all.

    Args:
        var_type (Literal["f_ce", "f_ce_Eq"]): Whether to use the local or the equatorial field.
        xgeo_var (Variable): Variable containing geocentric (XGEO) coordinates.
        time_var (Variable): Variable containing time data.
        computed_vars (dict[str, Variable]): A dictionary of already computed variables to reuse.
        irbem_input (mag_utils.IrbemInput): A named tuple containing all necessary IRBEM inputs.

    Returns:
        dict[str, Variable]: A dictionary containing the newly computed gyrofrequency variable.
    """
    logger.info("\tCalculating electron gyrofrequency ...")

    if var_type == "f_ce_Eq":
        b_name = mag_utils.create_var_name("B_Eq", irbem_input.magnetic_field)
        if b_name not in computed_vars:
            computed_vars |= mag_utils.get_magequator(xgeo_var, time_var, irbem_input)
        source = "the magnetic equator"
    else:
        b_name = mag_utils.create_var_name("B_Calc", irbem_input.magnetic_field)
        if b_name not in computed_vars:
            computed_vars |= mag_utils.get_local_B_field(xgeo_var, time_var, irbem_input)
        source = "the satellite location"

    f_ce_var = compute_electron_gyrofrequency(computed_vars[b_name])
    f_ce_var.metadata.add_processing_note(
        f"Computed electron gyrofrequency from the magnetic field strength at {source} "
        f"using {irbem_input.magnetic_field} and options: {irbem_input.irbem_options}."
    )

    computed_vars[mag_utils.create_var_name(var_type, irbem_input.magnetic_field)] = f_ce_var

    return computed_vars


@timed_function("Equatorial pitch angle calculation")
def _get_pa_eq(
    xgeo_var: Variable,
    time_var: Variable,
    pa_local_var: Variable,
    computed_vars: dict[str, Variable],
    irbem_input: mag_utils.IrbemInput,
) -> dict[str, Variable]:
    """Calculates the equatorial pitch angle (PA_eq) and returns the result in a dictionary.

    Args:
        xgeo_var (Variable): Variable containing geocentric (XGEO) coordinates.
        time_var (Variable): Variable containing time data.
        pa_local_var (Variable): Variable containing local pitch angles.
        computed_vars (dict[str, Variable]): A dictionary of already computed variables to reuse.
        irbem_input (mag_utils.IrbemInput): A named tuple containing all necessary IRBEM inputs.

    Returns:
        dict[str, Variable]: A dictionary containing the newly computed PA_eq variable.
    """
    logger.info("\tCalculating equatorial pitch angle ...")

    pa_local = pa_local_var.get_data(u.radian)

    B_eq_name = mag_utils.create_var_name("B_Eq", irbem_input.magnetic_field)
    B_local_name = mag_utils.create_var_name("B_Calc", irbem_input.magnetic_field)

    if B_eq_name not in computed_vars:
        computed_vars |= mag_utils.get_magequator(xgeo_var, time_var, irbem_input)
    if B_local_name not in computed_vars:
        computed_vars |= mag_utils.get_local_B_field(xgeo_var, time_var, irbem_input)

    B_eq = computed_vars[B_eq_name].get_data(u.nT)
    B_local = computed_vars[B_local_name].get_data(u.nT)

    # cast B ratio into correct shape
    b_ratio = np.sqrt(B_eq / B_local).reshape(-1, *(1,) * (pa_local.ndim - 1))

    pa_eq_rad = np.asin(np.sin(pa_local) * b_ratio)

    pa_var = Variable(data=pa_eq_rad, original_unit=u.radian)
    pa_var.metadata.add_processing_note(
        "Computed equatorial pitch angle from local pitch angle and B_eq/B_local ratio "
        f"using {irbem_input.magnetic_field} and options: {irbem_input.irbem_options}."
    )

    computed_vars[mag_utils.create_var_name("Alpha_Eq", irbem_input.magnetic_field)] = pa_var

    return computed_vars


@timed_function("Invariant mu calculation")
def _get_invariant_mu(
    xgeo_var: Variable,
    time_var: Variable,
    pa_local_var: Variable,
    energy_var: Variable,
    computed_vars: dict[str, Variable],
    irbem_input: mag_utils.IrbemInput,
    particle_species: Literal["electron", "proton"],
) -> dict[str, Variable]:
    """Calculates the first adiabatic invariant (invariant mu) and returns the result in a dictionary.

    Args:
        xgeo_var (Variable): Variable containing geocentric (XGEO) coordinates.
        time_var (Variable): Variable containing time data.
        pa_local_var (Variable): Variable containing local pitch angles.
        energy_var (Variable): Variable containing particle energies.
        computed_vars (dict[str, Variable]): A dictionary of already computed variables to reuse.
        irbem_input (mag_utils.IrbemInput): A named tuple containing all necessary IRBEM inputs.
        particle_species (Literal["electron", "proton"]): The species of the particle.

    Returns:
        dict[str, Variable]: A dictionary containing the newly computed invariant mu variable.
    """
    logger.info("\tCalculating invariant mu ...")

    B_local_name = mag_utils.create_var_name("B_Calc", irbem_input.magnetic_field)

    if B_local_name not in computed_vars:
        computed_vars |= mag_utils.get_local_B_field(xgeo_var, time_var, irbem_input)

    # load needed data and convert to correct units
    B_local = computed_vars[B_local_name]

    mu_var = ep.processing.compute_invariant_mu(energy_var, pa_local_var, B_local, particle_species)

    computed_vars[mag_utils.create_var_name("InvMu", irbem_input.magnetic_field)] = mu_var

    return computed_vars


@timed_function("Invariant K calculation")
def _get_invariant_K(
    xgeo_var: Variable,
    time_var: Variable,
    pa_local_var: Variable,
    computed_vars: dict[str, Variable],
    irbem_input: mag_utils.IrbemInput,
) -> dict[str, Variable]:
    """Calculates the second adiabatic invariant (invariant K) and returns the result in a dictionary.

    Args:
        xgeo_var (Variable): Variable containing geocentric (XGEO) coordinates.
        time_var (Variable): Variable containing time data.
        pa_local_var (Variable): Variable containing local pitch angles.
        computed_vars (dict[str, Variable]): A dictionary of already computed variables to reuse.
        irbem_input (mag_utils.IrbemInput): A named tuple containing all necessary IRBEM inputs.

    Returns:
        dict[str, Variable]: A dictionary containing the newly computed invariant K variable.
    """
    logger.info("\tCalculating invariant K ...")

    xj_name = mag_utils.create_var_name("I", irbem_input.magnetic_field)
    B_mirr_name = mag_utils.create_var_name("B_mirr", irbem_input.magnetic_field)

    if xj_name not in computed_vars:
        computed_vars |= mag_utils.get_Lstar(xgeo_var, time_var, pa_local_var, irbem_input)
    if B_mirr_name not in computed_vars:
        computed_vars |= mag_utils.get_mirror_point(xgeo_var, time_var, pa_local_var, irbem_input)

    # load needed data and convert to correct units
    B_mirr = computed_vars[B_mirr_name]
    xj = computed_vars[xj_name]

    inv_k_name = mag_utils.create_var_name("InvK", irbem_input.magnetic_field)
    computed_vars[inv_k_name] = ep.processing.compute_invariant_K(B_mirr, xj)

    return computed_vars


@timed_function("Equatorial loss cone angle calculation")
def _get_eq_loss_cone_angle(
    xgeo_var: Variable,
    time_var: Variable,
    computed_vars: dict[str, Variable],
    irbem_input: mag_utils.IrbemInput,
) -> dict[str, Variable]:
    logger.info("\tCalculating eq loss cone angle ...")

    B_fofl_name = mag_utils.create_var_name("B_fofl", irbem_input.magnetic_field)
    B_eq_name = mag_utils.create_var_name("B_Eq", irbem_input.magnetic_field)

    if B_fofl_name not in computed_vars:
        computed_vars |= mag_utils.get_footpoint_atmosphere(xgeo_var, time_var, irbem_input)
    if B_eq_name not in computed_vars:
        computed_vars |= mag_utils.get_magequator(xgeo_var, time_var, irbem_input)

    # load needed data and convert to correct units
    B_fofl = computed_vars[B_fofl_name].get_data(u.nT).astype(np.float64)
    B_eq = computed_vars[B_eq_name].get_data(u.nT).astype(np.float64)

    # One bounce loss cone per magnetic hemisphere (columns: north, south). B_eq is the minimum along the field line,
    # so the ratio cannot exceed 1 beyond round-off.
    pa_lc_eq = np.asin(np.sqrt(np.clip(B_eq[:, np.newaxis] / B_fofl, 0, 1)))

    pa_lc_eq_name = mag_utils.create_var_name("Alpha_LC_Eq", irbem_input.magnetic_field)
    computed_vars[pa_lc_eq_name] = ep.Variable(data=pa_lc_eq, original_unit=u.rad)
    computed_vars[pa_lc_eq_name].metadata.add_processing_note(
        "Calculated the equatorial bounce loss cone separately for the foot points at 100 km in the northern "
        f"(index 0) and southern (index 1) magnetic hemisphere using {irbem_input.magnetic_field} and options: "
        f"{irbem_input.irbem_options}."
    )

    return computed_vars


@timed_function("Local loss cone angle calculation")
def _get_local_loss_cone_angle(
    xgeo_var: Variable,
    time_var: Variable,
    computed_vars: dict[str, Variable],
    irbem_input: mag_utils.IrbemInput,
) -> dict[str, Variable]:
    logger.info("\tCalculating local loss cone angle ...")

    B_fofl_name = mag_utils.create_var_name("B_fofl", irbem_input.magnetic_field)
    B_local_name = mag_utils.create_var_name("B_Calc", irbem_input.magnetic_field)

    if B_fofl_name not in computed_vars:
        computed_vars |= mag_utils.get_footpoint_atmosphere(xgeo_var, time_var, irbem_input)
    if B_local_name not in computed_vars:
        computed_vars |= mag_utils.get_local_B_field(xgeo_var, time_var, irbem_input)

    # load needed data and convert to correct units
    B_fofl = computed_vars[B_fofl_name].get_data(u.nT).astype(np.float64)
    B_local = computed_vars[B_local_name].get_data(u.nT).astype(np.float64)

    # One bounce loss cone per magnetic hemisphere (columns: north, south). Where a foot point field is below the
    # local field, as on field lines whose other end lies in the South Atlantic Anomaly, every particle seen here
    # reaches below 100 km at that end: the whole distribution is inside that hemisphere's loss cone, i.e. 90 degrees.
    pa_lc_local = np.asin(np.sqrt(np.clip(B_local[:, np.newaxis] / B_fofl, 0, 1)))

    pa_lc_local_name = mag_utils.create_var_name("Alpha_LC", irbem_input.magnetic_field)
    computed_vars[pa_lc_local_name] = ep.Variable(data=pa_lc_local, original_unit=u.rad)
    computed_vars[pa_lc_local_name].metadata.add_processing_note(
        "Calculated the local bounce loss cone separately for the foot points at 100 km in the northern (index 0) "
        f"and southern (index 1) magnetic hemisphere using {irbem_input.magnetic_field} and options: "
        f"{irbem_input.irbem_options}."
    )

    return computed_vars


_B_M_CRIT_NAME = "B_m_crit_IGRF"
"""Key of the critical mirror field of the IGRF drift shell in `computed_vars`. It does not depend on the requested
magnetic field model, so all drift loss cone requests of one call share it."""


def _uses_igrf_drift_shell(irbem_input: mag_utils.IrbemInput) -> bool:
    """Whether the drift loss cone is taken from the drift shell of the IGRF field, i.e. IGRF is the internal field."""
    return mag_utils.IrbemOptions(*irbem_input.irbem_options).internal_field_model == mag_utils.InternalFieldModel.IGRF


@timed_function("Drift loss cone calculation")
def _get_drift_loss_cone_of_igrf_drift_shell(
    xgeo_var: Variable,
    time_var: Variable,
    computed_vars: dict[str, Variable],
    irbem_input: mag_utils.IrbemInput,
) -> dict[str, Variable]:
    """Drift loss cone of the IGRF drift shell, converted to pitch angles with the fields of the requested model.

    The drift loss cone is traced once per call, in the IGRF field without external field, and kept as the critical
    mirror field `B_m_crit` of the drift shell, i.e. the mirror field of a marginally trapped particle. `B_m_crit` is
    conserved along bounce and drift, so it only depends on the field line, and is shared by all requests of the call
    under `_B_M_CRIT_NAME`. The pitch angles follow with `B_Calc` and `B_Eq` of the requested model,
    `sin^2(Alpha_DLC) = B_Calc / B_m_crit` and `sin^2(Alpha_DLC_Eq) = B_Eq / B_m_crit`, bounded from below by the bounce
    loss cone of that model. Both share the ratio `B_Eq / B_Calc` with which `Alpha_Eq` is mapped, so a measurement
    inside the local drift loss cone is also inside the equatorial one.

    `B_m_crit` is derived from the traced equatorial drift loss cone, `B_m_crit = B_Eq / sin^2(Alpha_DLC_Eq)` in IGRF,
    since the local one is capped at 90 degrees wherever all locally observable pitch angles are lost.

    For an external field model, its effect on the drift shell itself is neglected, which can lead to small deviations
    at L > 5.
    """
    mag_field = irbem_input.magnetic_field

    if _B_M_CRIT_NAME not in computed_vars:
        # the drift shell, and with it B_m_crit, belongs to the IGRF field without external field
        igrf_input = dataclasses.replace(irbem_input, magnetic_field=mag_utils.MagneticField.Dip)
        traced = mag_utils.get_drift_loss_cone(xgeo_var, time_var, igrf_input)

        b_eq_igrf_name = mag_utils.create_var_name("B_Eq", mag_utils.MagneticField.Dip)
        if b_eq_igrf_name not in computed_vars:
            computed_vars |= mag_utils.get_magequator(xgeo_var, time_var, igrf_input)

        alpha_dlc_eq_igrf = traced[mag_utils.create_var_name("Alpha_DLC_Eq", mag_utils.MagneticField.Dip)]
        b_m_crit = (
            computed_vars[b_eq_igrf_name].get_data(u.nT).astype(np.float64)
            / np.sin(alpha_dlc_eq_igrf.get_data(u.rad).astype(np.float64)) ** 2
        )
        computed_vars[_B_M_CRIT_NAME] = ep.Variable(data=b_m_crit, original_unit=u.nT)

    logger.info("\tConverting drift loss cone to pitch angles of %s ...", mag_field)

    names = {name: mag_utils.create_var_name(name, mag_field) for name in ("B_Calc", "B_Eq", "B_fofl")}
    if names["B_Calc"] not in computed_vars:
        computed_vars |= mag_utils.get_local_B_field(xgeo_var, time_var, irbem_input)
    if names["B_Eq"] not in computed_vars:
        computed_vars |= mag_utils.get_magequator(xgeo_var, time_var, irbem_input)
    if names["B_fofl"] not in computed_vars:
        computed_vars |= mag_utils.get_footpoint_atmosphere(xgeo_var, time_var, irbem_input)

    b_m_crit = computed_vars[_B_M_CRIT_NAME].get_data(u.nT).astype(np.float64)
    b_local = computed_vars[names["B_Calc"]].get_data(u.nT).astype(np.float64)
    b_eq = computed_vars[names["B_Eq"]].get_data(u.nT).astype(np.float64)
    # the bounce loss cone is set by the weaker of the two foot points; fmin skips one that was not found
    b_fofl = np.fmin.reduce(computed_vars[names["B_fofl"]].get_data(u.nT).astype(np.float64), axis=1)

    def pitch_angle(b_ratio: np.ndarray) -> np.ndarray:
        return np.asin(np.sqrt(np.clip(b_ratio, 0, 1)))

    # The drift loss cone is never narrower than the bounce loss cone. Where the local field line is already the
    # weakest on its drift shell, the two coincide, and a different field model for the bounce loss cone could
    # otherwise undercut it.
    dlc = pitch_angle(b_local / b_m_crit)
    dlc_eq = pitch_angle(b_eq / b_m_crit)
    alpha_dlc = np.where(np.isfinite(dlc), np.fmax(dlc, pitch_angle(b_local / b_fofl)), np.nan)
    alpha_dlc_eq = np.where(np.isfinite(dlc_eq), np.fmax(dlc_eq, pitch_angle(b_eq / b_fofl)), np.nan)

    conversion_note = (
        "Drift loss cone (lost below 100 km) traced by bisection over full drift shells in the IGRF field without "
        f"external field with options {irbem_input.irbem_options}, kept as the critical mirror field B_m_crit of the "
        f"drift shell, and converted to local and equatorial pitch angles with B_Calc and B_Eq of model "
        f"{mag_field} (sin^2(Alpha_DLC) = B_Calc / B_m_crit, sin^2(Alpha_DLC_Eq) = B_Eq / B_m_crit), bounded from "
        "below by the bounce loss cone of that model."
    )
    if mag_field != mag_utils.MagneticField.Dip:
        conversion_note += (
            f" The drift shell is the one of the IGRF field without external field: the effect of the external field "
            f"of {mag_field} on the drift shell is neglected, which can lead to small deviations at L > 5."
        )

    for name, data in (("Alpha_DLC", alpha_dlc), ("Alpha_DLC_Eq", alpha_dlc_eq)):
        var = ep.Variable(data=data, original_unit=u.rad)
        var.metadata.add_processing_note(conversion_note)
        computed_vars[mag_utils.create_var_name(name, mag_field)] = var

    return computed_vars
