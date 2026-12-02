# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import stat
from typing import TYPE_CHECKING, Any, get_args

import numpy as np

import el_paso as ep
from el_paso.one_of import alternatives_of, describe, resolve_name
from el_paso.processed_data import ensure_author_file_loaded
from el_paso.source_metadata import collapse_attributes, el_paso_provenance
from el_paso.typing import InternalName, Variable
from el_paso.utils import enforce_utc_timezone, timed_function

if TYPE_CHECKING:
    from collections.abc import Mapping
    from datetime import datetime

    from el_paso.saving_strategy import SavingStrategy
    from el_paso.typing import SavedDataDict, VariablesDict

logger = logging.getLogger(__name__)


@timed_function()
def save(
    variables_dict: VariablesDict,
    saving_strategy: SavingStrategy,
    start_time: datetime,
    end_time: datetime,
    time_var: Variable | None = None,
    *,
    append: bool = False,
    ignore_validation: bool = False,
) -> None:
    """Saves variables to files based on the specified saving strategy and time intervals.

    This function iterates through defined time intervals, calling the saving strategy
    to save a set of variables to corresponding files. It handles variable filtering
    and includes a check for missing data.

    Args:
        variables_dict (VariablesDict): A dictionary mapping variable names to their
            `Variable` objects to be saved.
        saving_strategy (SavingStrategy): The strategy object that defines how to
            organize, standardize, and save the data (e.g., file paths, formats).
        start_time (datetime): The start of the overall time range for which data
            should be saved.
        end_time (datetime): The end of the overall time range.
        time_var (Variable, optional): The variable representing time. If not provided,
            the saving strategy must handle time internally. Defaults to None.
        append (bool, optional): If `True`, data will be appended to existing files
            rather than overwriting them. Defaults to `False`.
        ignore_validation (bool, optional): If `True`, validation of the input against the `ep.typing.InternalName`
            variables will be skipped. Defaults to `False`.

    Raises:
        TypeError: If `variables_dict` is not a dictionary of `Variable` objects.
        KeyError: If `variables_dict` contains invalid internal variable names.
        ValueError: If `variables_dict` contains variables that are not part of the saving strategy's
            data standard, or misses data for a dimension that a saved variable depends on.

    Note:
        If an output file is missing one or more of its required variables, a
        warning is logged and that output file is skipped (no exception is raised).
    """
    # after this step, we know that all required dependencies are present for the
    # full set of variables
    ensure_author_file_loaded()

    if not ignore_validation:
        _validate_variables_dict(variables_dict)
        saving_strategy.data_standard.validate(variables_dict)

    _warn_about_unsaved_variables(variables_dict, saving_strategy)

    start_time = enforce_utc_timezone(start_time)
    end_time = enforce_utc_timezone(end_time)

    time_intervals_to_save = saving_strategy.get_time_intervals_to_save(start_time, end_time)

    for interval_start, interval_end in time_intervals_to_save:
        if time_var is not None and not _has_records_in_interval(time_var, interval_start, interval_end):
            logger.info(f"No data between {interval_start} and {interval_end}! Skipping ...")
            continue

        for output_file in saving_strategy.output_files:
            file_path = saving_strategy.get_file_path(interval_start, interval_end, output_file)

            target_variables = saving_strategy.get_target_variables(
                output_file, variables_dict, time_var, interval_start, interval_end
            )

            if target_variables is None:
                logger.warning(
                    f"Saving attempted, but product is missing some required variables for output {output_file.name}!",
                    stacklevel=2,
                )
            else:
                data_dict = _get_data_dict_to_save(target_variables)

                if data_dict.keys() <= {"metadata", "global_metadata"}:
                    logger.info("No data to save! Skipping...")
                    continue

                saving_strategy.save_single_file(file_path, data_dict, append=append)
                file_path.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IWGRP)


def _warn_about_unsaved_variables(
    variables_dict: dict[InternalName, Variable], saving_strategy: SavingStrategy
) -> None:
    """Logs a warning for passed variables that no output file of the saving strategy writes.

    Entries are resolved like the strategy resolves them when writing, so of a `OneOf` only the
    first present alternative counts as saved. A passed variable that lost a `OneOf` to an earlier
    alternative is dropped too, and the warning names the alternative that won.

    Args:
        variables_dict (dict[str, Variable]): The variables passed to ``save``.
        saving_strategy (SavingStrategy): The strategy whose output files define what is written.
    """
    names_to_save: set[str] = set()
    lost_one_of: dict[str, str] = {}
    for output_file in saving_strategy.output_files:
        # an output file without names saves every variable
        if len(output_file.names_to_save) == 0:
            return

        for entry in output_file.names_to_save:
            resolved = resolve_name(entry, variables_dict)
            if resolved is None:
                continue

            names_to_save.add(resolved)
            for alternative in alternatives_of(entry):
                if alternative != resolved and alternative in variables_dict:
                    lost_one_of.setdefault(alternative, f"{describe(entry)} resolved to {resolved}")

    unsaved_names = [name for name in variables_dict if name not in names_to_save]
    if unsaved_names:
        message = f"Variable(s) {', '.join(unsaved_names)} will be dropped!"
        reasons = [lost_one_of[name] for name in unsaved_names if name in lost_one_of]
        if reasons:
            message += f" ({'; '.join(reasons)})"
        logger.warning(message)


def _has_records_in_interval(time_var: Variable, interval_start: datetime, interval_end: datetime) -> bool:
    """Returns whether any sample of `time_var` falls inside the interval.

    Args:
        time_var (Variable): The time variable the saved data is indexed by.
        interval_start (datetime): Inclusive start of the interval.
        interval_end (datetime): Inclusive end of the interval.

    Returns:
        bool: True if at least one timestamp lies within the interval.
    """
    times = np.asarray(time_var.get_data(ep.units.posixtime))

    if times.size == 0:
        return False

    in_interval = (times >= enforce_utc_timezone(interval_start).timestamp()) & (
        times <= enforce_utc_timezone(interval_end).timestamp()
    )

    return bool(np.any(in_interval))


def _validate_variables_dict(variables_dict: VariablesDict) -> None:
    """Validates runtime types for data passed to ``save``.

    This guard complements static type checking by rejecting invalid keys and
    values even when annotations are ignored.
    """
    valid_internal_names = {arg for names in get_args(InternalName) for arg in get_args(names)}

    invalid_keys = [key for key in variables_dict if not isinstance(key, str) or key not in valid_internal_names]
    if invalid_keys:
        msg = (
            "variables_dict contains invalid internal name keys: "
            f"{invalid_keys}. Allowed keys are: {valid_internal_names}"
        )
        raise KeyError(msg)

    invalid_values = {
        key: type(value).__name__ for key, value in variables_dict.items() if not isinstance(value, Variable)
    }
    if invalid_values:
        msg = f"variables_dict must map each internal name to an ep.Variable. Invalid entries: {invalid_values}"
        raise TypeError(msg)


def _get_data_dict_to_save(
    target_variables: VariablesDict,
) -> SavedDataDict:
    """Generates a dictionary of data and metadata for saving.

    This internal function iterates through a dictionary of variables, extracts their
    data and metadata, and formats them into a single dictionary suitable for
    persistence. It also sanitizes the metadata to handle `None` values.

    Args:
        target_variables (VariablesDict): A dictionary of variables to be prepared
            for saving.

    Returns:
        dict[str, Any]: The formatted dictionary containing all variable data and
            associated metadata.
    """
    data_dict: SavedDataDict = {}
    metadata_dict: dict[Any, Any] = {}

    for save_name, variable in target_variables.items():
        data_content = variable.get_data()

        if data_content.size == 0:
            logger.debug(f"Variable {save_name} does not hold any content! Skipping ...", stacklevel=2)
            continue

        if np.all(np.isnan(data_content)):
            logger.warning(f"Variable {save_name} only holds NaN values!")

        # Save the data_content into a field named by save_name
        data_dict[save_name] = data_content

        # Create metadata for each variable
        metadata_dict[save_name] = {
            "unit": str(variable.metadata.unit),
            "original_cadence_seconds": variable.metadata.original_cadence_seconds,
            "source_files": variable.metadata.source_files,
            "description": variable.metadata.description,
            "processing_notes": variable.metadata.processing_notes,
            "standard_name": variable.metadata.standard_name or save_name,
        }

    # Add metadata to the dictionary
    data_dict["metadata"] = _sanitize_metadata_dict(metadata_dict)
    data_dict["global_metadata"] = _get_global_metadata(target_variables, data_dict)

    return data_dict


def _get_global_metadata(target_variables: VariablesDict, data_dict: SavedDataDict) -> dict[str, Any]:
    """Builds the file-level metadata of one output file from the variables it holds.

    Args:
        target_variables (VariablesDict): The variables prepared for this output file, already
            restricted to its time interval.
        data_dict (SavedDataDict): The data that is saved; only variables in it count.

    Returns:
        dict[str, Any]: The source files, the requested global attributes of the source files
            (equal values stored once), the optional processed data information and the EL-PASO provenance.
    """
    source_files: list[str] = []
    attributes: dict[str, Mapping[str, Any]] = {}

    for save_name, variable in target_variables.items():
        if save_name not in data_dict:
            continue

        source_files += variable.metadata.source_files
        for file_name, info in variable.metadata.source_file_info.items():
            if info.attributes:
                attributes[file_name] = info.attributes

    # not "source_files": CDF shares one namespace for global and variable attributes
    global_metadata: dict[str, Any] = {"source_file_names": sorted(dict.fromkeys(source_files))}
    if attributes:
        global_metadata["source_attributes"] = collapse_attributes(dict(sorted(attributes.items())))
    if processed_data := ep.get_processed_data():
        global_metadata["processed_data"] = processed_data
    global_metadata["el_paso"] = el_paso_provenance()

    return global_metadata


def _sanitize_metadata_dict(metadata_dict: dict[Any, Any]) -> dict[Any, Any]:
    """Recursively sanitizes a metadata dictionary by replacing `None` with empty NumPy arrays.

    This function ensures that the metadata dictionary is free of `None` values,
    which can cause issues with certain serialization formats (e.g., MAT files).
    It traverses the dictionary and its nested dictionaries to replace any `None`
    instance with an empty `numpy.ndarray`.

    Args:
        metadata_dict (dict): The dictionary to be sanitized. It can contain nested
            dictionaries.

    Returns:
        dict: The sanitized dictionary with `None` values replaced.
    """
    sanitized_dict: dict[Any, Any] = {}

    for key, value in metadata_dict.items():
        if isinstance(value, dict):
            # Recursively sanitize nested dictionaries
            sanitized_dict[key] = _sanitize_metadata_dict(value)
        elif value is None:
            # Replace None with an empty numpy array
            sanitized_dict[key] = np.array([])
        else:
            # Retain other values as they are
            sanitized_dict[key] = value

    return sanitized_dict
