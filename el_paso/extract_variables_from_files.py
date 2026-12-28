# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import DTypeLike, NDArray

from el_paso import Variable
from el_paso.processed_data import ensure_author_file_loaded
from el_paso.source_metadata import read_global_attributes
from el_paso.utils import enforce_utc_timezone, fill_str_template_with_time, get_file_by_version
from el_paso.variable import SourceFileInfo

if TYPE_CHECKING:
    from astropy import units as u

    from el_paso.typing import FileCadence, TimeInterval

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, eq=False)
class ExtractionInfo:
    """Store metadata required to extract a variable from a source file.

    Attributes:
        name_or_column:
            Name of the variable or column to extract from the source file.

        unit:
            Physical unit associated with the extracted variable.

        is_time_dependent:
            Whether the variable is time-dependent.

            If ``True``, data from multiple files will be concatenated
            along the time axis.

            If ``False``, data from multiple files will be used to fill
            missing (`np.nan`) values instead of being concatenated.

        result_key:
            Key to use for the extracted variable in the resulting
            variables dictionary.

            If ``None``, ``name_or_column`` is used as the key.

        dependent_variables:
            Names of variables that the extracted variable depends on.

            This is mainly used for JSON extraction to determine how
            extracted data should be reshaped.

        np_dtype:
            Optional NumPy dtype used to cast the extracted data.

            If ``None``, the dtype is inferred from the source data.
    """

    name_or_column: str | int
    unit: u.UnitBase
    is_time_dependent: bool = True
    result_key: str | None = None
    dependent_variables: list[str] | None = None
    np_dtype: DTypeLike | None = None


@dataclass(frozen=True, slots=True)
class GlobalAttributeInfo:
    """Names a global (file-level) attribute of the source files to carry into the processed files.

    Global attributes are only read when requested. Run ``el-paso inspect <file|url> --metadata`` to see
    which attributes a source file has. Reading is supported for CDF, netCDF and HDF5 files. For other
    formats (e.g. ASCII or JSON), which hold no global attributes, set ``value`` to give the attribute
    by hand.

    The attribute is stored in the processed files under its ``name``, exactly as it is spelled in the
    source files. For attributes that are only read, a plain string with the name can be passed to
    ``extract_variables_from_files`` instead of a ``GlobalAttributeInfo``.

    Attributes:
        name:
            Name of the global attribute in the source file, and the key it is stored under.

        value:
            Value of the attribute, set by hand. If given, the attribute is not read from the
            source files and this value is used for every source file. If ``None`` (default), the
            attribute is read from each source file.
    """

    name: str
    value: Any = None

    @classmethod
    def from_text_files(cls, folder: Path | str) -> list[GlobalAttributeInfo]:
        """Gives the ``*.txt`` files of a folder as attributes, for source files that hold no readable attributes.

        The file name without suffix is the attribute name and the stripped text is its value. This is meant
        for the terms of use and credits that a data product states on its web page or in its documentation.

        Args:
            folder (Path | str): The folder with the text files.

        Returns:
            list[GlobalAttributeInfo]: One attribute per file, sorted by file name.
        """
        return [cls(file.stem, value=file.read_text().strip()) for file in sorted(Path(folder).glob("*.txt"))]


DataModifierType = Callable[
    [dict[str | int, NDArray[np.generic]], Iterable[ExtractionInfo]], dict[str | int, NDArray[np.generic]]
]


def extract_variables_from_files(
    start_time: datetime,
    end_time: datetime,
    file_cadence: FileCadence,
    data_path: Path | str,
    file_name_stem: str,
    extraction_infos: Iterable[ExtractionInfo],
    pd_read_csv_kwargs: dict[str, Any] | None = None,
    custom_extractors: dict[str, Callable] | None = None,
    data_modifier: DataModifierType | None = None,
    global_attribute_infos: Iterable[str | GlobalAttributeInfo] | None = None,
) -> dict[str, Variable]:
    """Extract variable data from files with any file format.

    Args:
        start_time (datetime): The start time for data extraction.
        end_time (datetime): The end time for data extraction.
        file_cadence (FileCadence): The cadence at which files are organized. Either one of the built-in
            literals ("daily", "monthly", "single_file"), or a callable taking the current time and
            returning the next file boundary time, for cadences that don't fit a fixed interval (e.g.
            irregular weekly files).
        data_path (Path or str): The directory path where data files are stored.
        file_name_stem (str): The stem of the file name to match files.
        extraction_infos (Iterable[ExtractionInfo]): Information about which variables to extract and how.
        pd_read_csv_kwargs (dict[str, Any], optional): Additional keyword arguments to pass to pandas.read_csv.
        custom_extractors (dict[str, Callable], optional): A dictionary mapping file suffixes to custom extractor functions.
        data_modifier (Callable, optional): A callable to modify data of single files before data concatination.
        global_attribute_infos (Iterable[str | GlobalAttributeInfo], optional): Global attributes of the source files to
            carry into the processed files. A string is the name of an attribute to read. Use a `GlobalAttributeInfo`
            to give a value by hand. None are read by default.

    Returns:
        dict[str, Variable]: A dictionary mapping result keys to extracted Variable objects.

    Raises:
        ValueError: If no files are found for extraction.

    """  # noqa: E501
    ensure_author_file_loaded()

    logger.info("Extracting variables ...")

    if pd_read_csv_kwargs is None:
        pd_read_csv_kwargs = {}

    start_time = enforce_utc_timezone(start_time)
    end_time = enforce_utc_timezone(end_time)

    if start_time > end_time:
        msg = "start_time must be before end_time!"
        logger.error(msg)
        raise ValueError(msg)

    data_path = Path(data_path)

    files_list, file_intervals = _construct_file_list(start_time, end_time, file_cadence, data_path / file_name_stem)

    if len(files_list) == 0:
        msg = f"No file found to extract variables! Search at: {data_path / file_name_stem}"
        logger.error(msg)
        raise ValueError(msg)

    variable_data = _extract_data_from_files(
        files_list, extraction_infos, pd_read_csv_kwargs, custom_extractors, data_modifier
    )

    source_file_info = _get_source_file_info(files_list, file_intervals, global_attribute_infos)

    # create variables based on the extraction_infos
    variables: dict[str, Variable] = {}

    for info in extraction_infos:
        if info.result_key is None:
            if isinstance(info.name_or_column, str):
                dict_key = info.name_or_column
            else:
                msg = "Result key cannot be inferred from a integer column! Please provide a result_key!"
                logger.error(msg)
                raise ValueError(msg)
        else:
            dict_key = info.result_key
        variables[dict_key] = Variable(
            original_unit=info.unit,
            data=variable_data[info.name_or_column],
            source_files=[path.name for path in files_list],
            source_file_info=source_file_info,
        )

    return variables


def _get_source_file_info(
    files_list: list[Path],
    file_intervals: list[TimeInterval],
    global_attribute_infos: Iterable[str | GlobalAttributeInfo] | None,
) -> dict[str, SourceFileInfo]:
    """Collects the covered time interval and the requested global attributes of each source file."""
    attribute_infos = tuple(
        GlobalAttributeInfo(info) if isinstance(info, str) else info for info in global_attribute_infos or ()
    )

    source_file_info: dict[str, SourceFileInfo] = {}
    manual = {info.name: info.value for info in attribute_infos if info.value is not None}
    names_to_read = [info.name for info in attribute_infos if info.value is None]

    for path, (interval_start, interval_end) in zip(files_list, file_intervals, strict=True):
        found = {**read_global_attributes(path, names_to_read), **manual}

        attributes = {info.name: found[info.name] for info in attribute_infos if info.name in found}

        source_file_info[path.name] = SourceFileInfo(
            start=enforce_utc_timezone(interval_start).timestamp(),
            end=enforce_utc_timezone(interval_end).timestamp(),
            attributes=attributes,
        )

    return source_file_info


def _construct_file_list(
    start_time: datetime, end_time: datetime, file_cadence: FileCadence, file_path: Path
) -> tuple[list[Path], list[TimeInterval]]:
    file_paths: list[Path] = []
    time_intervals: list[TimeInterval] = []

    if callable(file_cadence):
        current_time = start_time

        while current_time <= end_time:
            next_time = file_cadence(current_time)

            file_path_current = _fill_file_name_and_check_version(current_time, file_path)
            if file_path_current is None:
                logger.warning(
                    (
                        f"No file found for {current_time.strftime('%Y-%m-%d')} under path: {file_path}."
                        "Skipping this interval."
                    ),
                    stacklevel=2,
                )
            else:
                file_paths.append(file_path_current)
                interval_end = min(next_time, end_time) - timedelta(seconds=1)
                time_intervals.append((current_time, interval_end))

            current_time = next_time

        return file_paths, time_intervals

    match file_cadence:
        case "daily":
            # start at midnight, so the end day is not skipped when start_time lies later in its day than end_time
            current_time = start_time.replace(hour=0, minute=0, second=0, microsecond=0)
            while current_time <= end_time:
                file_path_current = _fill_file_name_and_check_version(current_time, file_path)
                if file_path_current is None:
                    logger.warning(
                        (
                            f"No file found for {current_time.strftime('%Y-%m-%d')} under path: {file_path}."
                            "Skipping this day."
                        ),
                        stacklevel=2,
                    )
                else:
                    file_paths.append(file_path_current)

                    day_start = datetime(
                        current_time.year, current_time.month, current_time.day, 0, 0, 0, tzinfo=timezone.utc
                    )
                    day_end = datetime(
                        current_time.year, current_time.month, current_time.day, 23, 59, 59, tzinfo=timezone.utc
                    )
                    time_intervals.append((day_start, day_end))

                current_time += timedelta(days=1)

        case "monthly":
            current_time = start_time.replace(day=1)
            while current_time <= end_time:
                file_path_current = _fill_file_name_and_check_version(current_time, file_path)
                if file_path_current is None:
                    logger.warning(
                        (
                            f"No file found for {current_time.strftime('%Y-%m')} under path: {file_path}."
                            "Skipping this month."
                        ),
                        stacklevel=2,
                    )
                else:
                    file_paths.append(file_path_current)

                    month_start = current_time.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
                    if month_start.month == 12:
                        next_month_start = month_start.replace(year=month_start.year + 1, month=1)
                    else:
                        next_month_start = month_start.replace(month=month_start.month + 1)
                    month_end = next_month_start - timedelta(seconds=1)

                    time_intervals.append((month_start, month_end))

                month_start_for_advance = current_time.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
                if month_start_for_advance.month == 12:
                    current_time = month_start_for_advance.replace(year=month_start_for_advance.year + 1, month=1)
                else:
                    current_time = month_start_for_advance.replace(month=month_start_for_advance.month + 1)

        case "single_file":
            file_path_current = _fill_file_name_and_check_version(start_time, file_path)
            if file_path_current is None:
                msg = f"No file found under the specified path: {file_path}. Please check your data_path."
                logger.error(msg)
                raise FileNotFoundError(msg)

            file_paths.append(file_path_current)
            time_intervals.append((start_time, end_time))

    return file_paths, time_intervals


def _extract_data_from_files(
    files_list: list[Path],
    extraction_infos: Iterable[ExtractionInfo],
    pd_read_csv_kwargs: dict[str, Any] | None,
    custom_extractors: dict[str, Callable] | None,
    data_modifier: DataModifierType | None,
) -> dict[str | int, NDArray[np.generic]]:
    extraction_infos = tuple(extraction_infos)

    variable_data = {info.name_or_column: np.array([]) for info in extraction_infos}

    custom_extractor_msg = f" If you have a custom extractor, pass it via the `custom_extractors` argument with the key '{files_list[0].suffix}'."  # noqa: E501

    EXTRACTOR_MAP: dict[str, Callable[..., dict[str | int, NDArray[np.generic]]]] = {
        ".cdf": lambda path: _extract_data_from_cdf(path, extraction_infos),
        ".txt": lambda path: _extract_data_from_ascii(path, extraction_infos, pd_read_csv_kwargs),
        ".asc": lambda path: _extract_data_from_ascii(path, extraction_infos, pd_read_csv_kwargs),
        ".ascii": lambda path: _extract_data_from_ascii(path, extraction_infos, pd_read_csv_kwargs),
        ".csv": lambda path: _extract_data_from_ascii(path, extraction_infos, pd_read_csv_kwargs),
        ".tab": lambda path: _extract_data_from_ascii(path, extraction_infos, pd_read_csv_kwargs),
        ".dat": lambda path: _extract_data_from_ascii(path, extraction_infos, pd_read_csv_kwargs),
        ".h5": lambda path: _extract_data_from_h5(path, extraction_infos),
        ".nc": lambda path: _extract_data_from_netcdf(path, extraction_infos),
        ".json": lambda path: _extract_data_from_json(path, extraction_infos),
    }

    unsupported_formats = {
        ".mat": "MATLAB reading is not supported yet!",
    }

    for file_path in files_list:
        suffix = file_path.suffix

        if custom_extractors is not None and suffix in custom_extractors:
            extractor = custom_extractors[suffix]
            new_data = extractor(str(file_path), extraction_infos)

        elif suffix in EXTRACTOR_MAP:
            new_data = EXTRACTOR_MAP[suffix](str(file_path))

        elif suffix in unsupported_formats:
            msg = unsupported_formats[suffix] + custom_extractor_msg.format(suffix=suffix)
            logger.error(msg)
            raise NotImplementedError(msg)

        else:
            msg = f"Unsupported file extension: {suffix}"
            logger.error(msg)
            raise ValueError(msg)

        if data_modifier is not None:
            new_data = data_modifier(new_data, extraction_infos)

        # Update the data content of variables
        for info in extraction_infos:
            key = info.name_or_column

            new_value = new_data[key]
            if info.np_dtype is not None:
                # cast each file's data before merging, so every file (including the last) gets the requested dtype
                new_value = np.asarray(new_value).astype(info.np_dtype)

            if variable_data[key].size == 0:
                variable_data[key] = new_value

            elif info.is_time_dependent:
                logger.debug(f"Concatenating data for {key} ...")
                variable_data[key] = np.concatenate((variable_data[key], new_value), axis=0)

            elif np.issubdtype(variable_data[key].dtype, np.number) and np.any(np.isnan(variable_data[key])):
                logger.debug(f"Found NaNs in non-time-dependent variable {key}. Trying to fill with next file ...")

                if variable_data[key].shape != new_value.shape:
                    logger.warning(
                        "Enountered size missmatch in non-time dependent variable: previous files: "
                        f"{variable_data[key].shape}, this file {new_value.shape}"
                    )
                    continue

                nan_idx = np.isnan(variable_data[key])
                variable_data[key][nan_idx] = new_value[nan_idx]

    return variable_data


def _fill_file_name_and_check_version(time: datetime, file_path: Path) -> Path | None:
    file_path = Path(fill_str_template_with_time(str(file_path), time))

    file_names_all_versions = _find_files_with_regex(file_path.parent, file_path.name)

    file_path_latest = get_file_by_version(file_names_all_versions, version="latest")

    if file_path_latest is None:
        logger.warning(
            (
                f"No file found under path: {file_path.parent}! Have you called download()? "
                "Check your download_path argument."
            ),
            stacklevel=2,
        )

    return file_path_latest


def _extract_data_from_ascii(
    file_path: str, extraction_infos: tuple[ExtractionInfo, ...], pd_read_csv_kwargs: dict[str, Any] | None
) -> dict[str | int, NDArray[np.generic]]:
    import pandas as pd  # noqa: PLC0415

    pd_read_csv_kwargs = pd_read_csv_kwargs if pd_read_csv_kwargs is not None else {}

    file_df = pd.read_csv(file_path, **pd_read_csv_kwargs)

    data: dict[str | int, NDArray[np.generic]] = {}

    for info in extraction_infos:
        if isinstance(info.name_or_column, int):
            data[info.name_or_column] = file_df.iloc[:, info.name_or_column].to_numpy()
        elif isinstance(info.name_or_column, str):
            data[info.name_or_column] = file_df.loc[:, info.name_or_column].to_numpy()
        else:
            msg = f"Encountered invalid name_or_column value: {info.name_or_column}! Must be int or str!"
            raise TypeError(msg)

    return data


def _extract_data_from_json(
    file_path: str, extraction_infos: tuple[ExtractionInfo, ...]
) -> dict[str | int, NDArray[np.generic]]:
    import pandas as pd  # noqa: PLC0415

    logger.info("Enountered JSON file. Please specify your dependent variables!")

    with Path(file_path).open("r") as f:
        data = json.load(f)

    json_df = pd.DataFrame(data)

    data: dict[str | int, NDArray[np.generic]] = {}

    for info in extraction_infos:
        if info.name_or_column in json_df:
            if info.dependent_variables is None:
                data[info.name_or_column] = np.array(pd.unique(json_df[info.name_or_column]))
            else:
                dependent_data = [json_df[dep_var_name] for dep_var_name in info.dependent_variables]

                unique_values: list[NDArray[np.generic]] = [pd.unique(dep) for dep in dependent_data]
                shape = tuple(len(uq) for uq in unique_values)

                # Determine the correct dtype for the data_array based on the column data type
                dtype = object if json_df[info.name_or_column].dtype == object else np.float64

                data_array = np.full(shape, np.nan, dtype=dtype)

                for indices in np.ndindex(*shape):
                    mask = np.ones(len(json_df), dtype=bool)
                    for i, idx in enumerate(indices):
                        mask &= dependent_data[i] == unique_values[i][idx]
                    if mask.any():
                        data_array[indices] = json_df[info.name_or_column][mask].to_numpy()[0]

                data[info.name_or_column] = data_array
        else:
            logger.warning(
                f"Variable with name_or_column_in_file: {info.name_or_column} was not found in file {file_path}!",
            )

    return data


def _extract_data_from_cdf(
    file_path: str, extraction_infos: tuple[ExtractionInfo, ...]
) -> dict[str | int, NDArray[np.generic]]:
    import cdflib  # noqa: PLC0415

    cdf_file = cdflib.CDF(file_path)
    cdfinfo = cdf_file.cdf_info()
    variable_data: dict[str | int, NDArray[np.generic]] = {}

    # Extract data for each variable in self.variables
    for info in extraction_infos:
        if info.name_or_column in cdfinfo.zVariables:
            # Retrieve data corresponding to the variable name from the CDF file
            var_content = cdf_file.varget(info.name_or_column)
            var_content = cast("NDArray[Any]", var_content)

            if isinstance(var_content, str):
                var_content = np.array([var_content])

            if np.issubdtype(var_content.dtype, np.floating) and "FILLVAL" in cdf_file.varattsget(info.name_or_column):
                fill_value = cdf_file.attget("FILLVAL", info.name_or_column).Data
                var_content[var_content == fill_value] = np.nan

            variable_data[info.name_or_column] = var_content
        else:
            logger.warning(f"Data with name {info.name_or_column} was not found in file {file_path}!", stacklevel=2)

    return variable_data


def _extract_data_from_h5(
    file_path: str, extraction_infos: tuple[ExtractionInfo, ...]
) -> dict[str | int, NDArray[np.generic]]:
    import h5py  # noqa: PLC0415

    variable_data: dict[str | int, NDArray[np.generic]] = {}

    with h5py.File(file_path) as file:
        entries: list[str] = list(file.keys())

        # Extract data for each variable in self.variables
        for info in extraction_infos:
            if info.name_or_column in entries:
                entry_data = file[info.name_or_column]
                if isinstance(entry_data, h5py.Datatype):
                    msg = f"Encountered invalid DataType while extracting variables for entry: {info.name_or_column}"
                    logger.error(msg)
                    raise TypeError(msg)

                if isinstance(entry_data, h5py.Group):
                    msg = "Groups for h5 files has not been implemented! You can implement it as a custom extractor and"
                    " pass it via the `custom_extractors` argument."
                    logger.error(msg)
                    raise NotImplementedError(msg)

                var_content = cast("NDArray[np.generic]|str", entry_data[...])
                if isinstance(var_content, str):
                    # If the content is a string, convert it to a numpy array
                    var_content = np.array([var_content])
                variable_data[info.name_or_column] = var_content
            else:
                logger.warning(
                    (
                        f"Data with name {info.name_or_column} was not found in file {file_path}!"
                        f"Available entries: {entries}"
                    ),
                    stacklevel=2,
                )

        return variable_data


def _extract_data_from_netcdf(
    file_path: str, extraction_infos: tuple[ExtractionInfo, ...]
) -> dict[str | int, NDArray[np.generic]]:
    import netCDF4  # noqa: PLC0415

    variable_data: dict[str | int, NDArray[np.generic]] = {}

    with netCDF4.Dataset(file_path) as file:
        if file.groups:
            msg = "Groups for nc files has not been implemented! You can implement it as a custom extractor and"
            " pass it via the `custom_extractors` argument."
            logger.error(msg)
            raise NotImplementedError(msg)

        entries: list[str] = list(file.variables.keys())

        for info in extraction_infos:
            if info.name_or_column in entries:
                var_content = file[info.name_or_column][...]
                # netCDF4 masks _FillValue and values outside of valid_min/valid_max
                if isinstance(var_content, np.ma.MaskedArray):
                    if np.issubdtype(var_content.dtype, np.floating):
                        var_content = var_content.filled(np.nan)
                    else:
                        var_content = var_content.data
                var_content = np.asarray([var_content]).squeeze()
                variable_data[info.name_or_column] = var_content
            else:
                logger.warning(
                    (
                        f"Data with name {info.name_or_column} was not found in file {file_path}!"
                        "Available entries: {entries}"
                    ),
                    stacklevel=2,
                )

    return variable_data


def _find_files_with_regex(directory: Path, regex_pattern: str) -> list[Path]:
    """Find files in a directory that match a given regex pattern."""
    compiled_regex = re.compile(regex_pattern)  # Compile for efficiency

    return [file for file in directory.glob("*") if compiled_regex.fullmatch(str(file.name))]
