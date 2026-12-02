# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import typing
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, overload

import numpy as np
from astropy import units as u

import el_paso as ep
from el_paso.utils import enforce_utc_timezone

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from el_paso.typing import StandardName


@dataclass(frozen=True)
class SourceFileInfo:
    """Provenance of one source file a variable holds data from.

    Attributes:
        start (float | None): Start of the time interval the file covers, as posix time.
            None if unknown.
        end (float | None): End of the time interval the file covers, as posix time.
            None if unknown.
        attributes (Mapping[str, Any]): Requested global attributes of the file.
    """

    start: float | None = None
    end: float | None = None
    attributes: Mapping[str, typing.Any] = field(default_factory=dict)

    def overlaps(self, start_time: float, end_time: float) -> bool:
        """Returns whether the file's time interval overlaps the given one.

        A file with an unknown interval always overlaps.
        """
        if self.start is None or self.end is None:
            return True
        return self.start <= end_time and self.end >= start_time


@dataclass
class VariableMetadata:
    """A class holding the metadata of a variable.

    Attributes:
        unit (u.UnitBase): The unit of the variable. Defaults to
            `u.dimensionless_unscaled`.
        original_cadence_seconds (float): The original cadence of the data in seconds.
            Defaults to 0.
        source_files (list[str]): The list of SourceFiles, which variable contains
            data from. Defaults to an empty list.
        source_file_info (Mapping[str, SourceFileInfo]): Time interval and requested global
            attributes per source file name. Defaults to an empty dict.
        description (str): The description of the variable explaining what kind of data
            this variable contains. Defaults to "".
        processing_notes (str): The processing notes of the variable explaining all
            steps done to achieve the final result. Defaults to "".
        standard_name (str): The name of the standard variable this variable complies
            to. Defaults to "".
    """

    unit: u.UnitBase = u.dimensionless_unscaled
    original_cadence_seconds: float = 0
    source_files: list[str] = field(default_factory=list[str])
    description: str = ""
    processing_notes: str = ""
    standard_name: str = ""
    source_file_info: Mapping[str, SourceFileInfo] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Initializes the processing_steps_counter attribute to 1 after the dataclass has been instantiated.

        This method is automatically called by the dataclass after the __init__ method.
        """
        self.processing_steps_counter = 1

        if ep.is_in_release_mode():
            self.processing_notes += ep.get_release_msg() + "\n"

    def add_processing_note(self, processing_note: str) -> None:
        """Adds a processing note to the metadata.

        The note is prefixed with the current processing steps counter and a newline
        character is appended. The processing steps counter is then incremented.

        Args:
            processing_note (str): The note to be added to the processing notes.
        """
        processing_note = f"{self.processing_steps_counter}) {processing_note}\n"

        self.processing_notes += processing_note
        self.processing_steps_counter += 1


class Variable:
    """Variable class holding data and metadata.

    Attributes:
        _data (NDArray[np.generic]): The numerical data of the variable.
        metadata (VariableMetadata): An instance of `VariableMetadata` holding
            information about the variable.
    """

    __slots__ = "_data", "metadata"

    _data: NDArray[np.generic]
    metadata: VariableMetadata

    def __init__(
        self,
        original_unit: u.UnitBase,
        data: NDArray[np.generic] | None = None,
        description: str = "",
        processing_notes: str = "",
        standard_name: StandardName = "",  # ty:ignore[invalid-parameter-default]
        source_files: list[str] | None = None,
        source_file_info: Mapping[str, SourceFileInfo] | None = None,
    ) -> None:
        """Initializes a Variable instance.

        Args:
            original_unit (u.UnitBase): The original unit of the data.
            data (NDArray[np.generic] | None): The numerical data. Defaults to an empty
                numpy array if None.
            description (str): A description of the variable. Defaults to "".
            processing_notes (str): Notes on how the data was processed. Defaults to "".
            standard_name (StandardName): The standard name of the variable. Defaults to "".
            source_files (list[str] | None): Files the data was read from. Defaults to an
                empty list if None.
            source_file_info (Mapping[str, SourceFileInfo] | None): Time interval and global
                attributes per source file name. Defaults to an empty dict if None.
        """
        self._data = np.array([]) if data is None else data

        if source_files is None:
            source_files = []

        self.metadata = VariableMetadata(
            unit=original_unit,
            description=description,
            processing_notes=processing_notes,
            standard_name=standard_name,
            source_files=source_files,
            source_file_info=dict(source_file_info or {}),
        )

    def __repr__(self) -> str:
        """Returns a string representation of the Variable object."""
        return f"Variable holding {self._data.shape} data points with metadata: {self.metadata}"

    def convert_to_unit(self, target_unit: u.UnitBase | str) -> None:
        """Converts the data to a given unit.

        Args:
            target_unit (u.UnitBase | str): The unit the data should be converted to.
        """
        if isinstance(target_unit, str):
            target_unit = u.Unit(target_unit)

        if self.metadata.unit != target_unit:
            data_with_unit = u.Quantity(self._data, self.metadata.unit)
            self._data = typing.cast("NDArray[np.generic]", data_with_unit.to_value(target_unit))

            self.metadata.unit = target_unit

    @overload
    def get_data(self, target_unit: u.UnitBase | str) -> NDArray[np.floating | np.integer]: ...

    @overload
    def get_data(self, target_unit: None = None) -> NDArray[np.generic]: ...

    def get_data(self, target_unit: u.UnitBase | str | None = None) -> NDArray[np.generic]:
        """Gets the data of the variable.

        Args:
            target_unit (u.UnitBase | str | None): The unit to convert the data to
                before returning. If None, the data is returned in its current unit.
                Defaults to None.

        Returns:
            NDArray[np.generic]: The data of the variable.

        Raises:
            TypeError: If `target_unit` is provided and the data is not numeric.
        """
        if target_unit is None:
            return self._data

        if isinstance(target_unit, str):
            target_unit = u.Unit(target_unit)

        if not np.issubdtype(self._data.dtype, np.number):
            msg = f"Unit conversion is only supported for numeric types! Encountered for variable {self}."
            raise TypeError(msg)

        return typing.cast("NDArray[np.generic]", u.Quantity(self._data, self.metadata.unit).to_value(target_unit))

    def set_data(self, data: NDArray[np.generic], unit: Literal["same"] | str | u.UnitBase) -> None:  # noqa: PYI051
        """Sets the data and optionally updates the unit of the variable.

        Args:
            data (NDArray[np.generic]): The new data array.
            unit (Literal["same"] | str | u.UnitBase): The unit of the new data.
                If "same", the existing unit is kept. Can be a string representation
                of a unit or an `astropy.units.UnitBase` object.

        Raises:
            TypeError: If `unit` is not "same", a string, or an `astropy.units.UnitBase` object.
        """
        self._data = data

        if isinstance(unit, str):
            if unit != "same":
                self.metadata.unit = u.Unit(unit)
        elif isinstance(unit, u.UnitBase):
            self.metadata.unit = unit
        else:
            msg = "unit must be either a str or a astropy unit!"
            raise TypeError(msg)

    def transpose_data(self, seq: list[int] | tuple[int, ...]) -> None:
        """Transposes the internal data array.

        Args:
            seq (list[int] | tuple[int, ...]): The axes to transpose to. See
                `numpy.transpose` for details.
        """
        self._data = np.transpose(self._data, axes=seq)

    def apply_mask(self, mask: NDArray[np.bool_]) -> None:
        """Applies a boolean mask to the data.

        Elements where the mask is False are invalidated by setting them to NaN.

        Args:
            mask (NDArray[np.bool_]): Boolean array of the same shape as the data.
                False indicates values to be masked.

        Raises:
            TypeError: If the data is not a floating-point numeric type.
        """
        if not np.issubdtype(self._data.dtype, np.floating):
            msg = f"Masking is only supported for floating-point types! Encountered for variable {self}."
            raise TypeError(msg)

        self._data[~mask] = np.nan

    def apply_thresholds_on_data(self, lower_threshold: float = -np.inf, upper_threshold: float = np.inf) -> None:
        """Applies lower and upper thresholds to the data.

        Values outside the thresholds (exclusive) are set to NaN.

        Args:
            lower_threshold (float): The lower bound for the data. Defaults to
                negative infinity.
            upper_threshold (float): The upper bound for the data. Defaults to
                positive infinity.

        Raises:
            TypeError: If the data is not a floating-point numeric type.
        """
        if not np.issubdtype(self._data.dtype, np.floating):
            msg = f"Thresholds are only supported for floating-point types! Encountered for variable {self}."
            raise TypeError(msg)
        self._data = typing.cast("NDArray[np.floating]", self._data)

        self._data = np.where((self._data > lower_threshold) & (self._data < upper_threshold), self._data, np.nan)

    def truncate(self, time_variable: Variable, start_time: float | datetime, end_time: float | datetime) -> None:
        """Truncates the variable's data based on a time variable and a time range.

        Args:
            time_variable (Variable): A `Variable` object containing the time data.
            start_time (float | datetime): The start time for truncation. Can be a
                Unix timestamp (float) or a `datetime` object.
            end_time (float | datetime): The end time for truncation. Can be a
                Unix timestamp (float) or a `datetime` object.

        Raises:
            ValueError: If the length of the variable's data does not match the
                length of the `time_variable`'s data.
        """
        if isinstance(start_time, datetime):
            start_time = enforce_utc_timezone(start_time).timestamp()
        if isinstance(end_time, datetime):
            end_time = enforce_utc_timezone(end_time).timestamp()

        if self._data.shape[0] != time_variable.get_data().shape[0]:
            msg = f"Encountered length missmatch between variable and time variable! Variable: {self}"
            raise ValueError(msg)

        time_var_data = time_variable.get_data(ep.units.posixtime)

        self._data = self._data[(time_var_data >= start_time) & (time_var_data <= end_time)]
        self.restrict_source_files(start_time, end_time)

    def restrict_source_files(self, start_time: float | datetime, end_time: float | datetime) -> None:
        """Keeps only the source files whose time interval overlaps the given one.

        Files without a known time interval (see `VariableMetadata.source_file_info`) are kept.

        Args:
            start_time (float | datetime): Start of the interval, as posix time or `datetime`.
            end_time (float | datetime): End of the interval, as posix time or `datetime`.
        """
        if isinstance(start_time, datetime):
            start_time = enforce_utc_timezone(start_time).timestamp()
        if isinstance(end_time, datetime):
            end_time = enforce_utc_timezone(end_time).timestamp()

        info = self.metadata.source_file_info
        kept = [
            name for name in self.metadata.source_files if name not in info or info[name].overlaps(start_time, end_time)
        ]

        self.metadata.source_files = kept
        self.metadata.source_file_info = {name: info[name] for name in kept if name in info}

    def merge(
        self,
        time_variable: Variable,
        other_variable: Variable,
        other_time_variable: Variable,
    ) -> Variable:
        """Merges this variable with another one along the time axis.

        The data of `other_variable` is converted to this variable's unit, appended to
        this variable's data and both are sorted chronologically. This variable is
        modified in place; the merged time variable is returned.

        Args:
            time_variable (Variable): The time variable belonging to this variable.
            other_variable (Variable): The variable to merge into this one.
            other_time_variable (Variable): The time variable belonging to
                `other_variable`.

        Returns:
            Variable: A new `Variable` holding the merged, sorted timestamps in
                posixtime.

        Raises:
            ValueError: If a variable and its time variable differ in length, or if
                the trailing dimensions of the two variables do not match.
        """
        if self._data.shape[0] != time_variable.get_data().shape[0]:
            msg = f"Encountered length missmatch between variable and time variable! Variable: {self}"
            raise ValueError(msg)

        if other_variable._data.shape[0] != other_time_variable.get_data().shape[0]:
            msg = (
                "Encountered length missmatch between other variable and other time variable! "
                f"Variable: {other_variable}"
            )
            raise ValueError(msg)

        if self._data.shape[1:] != other_variable._data.shape[1:]:
            msg = (
                "Can only merge variables which agree in all but the first dimension! "
                f"Encountered {self._data.shape} and {other_variable._data.shape}."
            )
            raise ValueError(msg)

        if other_variable.metadata.unit == self.metadata.unit:
            other_data = other_variable.get_data()
        else:
            other_data = other_variable.get_data(self.metadata.unit)

        own_times = time_variable.get_data(ep.units.posixtime)
        other_times = other_time_variable.get_data(ep.units.posixtime)

        merged_times = np.concatenate((own_times, other_times))
        merged_data = np.concatenate((self._data, other_data), axis=0)

        # stable sort keeps this variable's samples first on identical timestamps
        sort_idx = np.argsort(merged_times, kind="stable")

        self._data = merged_data[sort_idx]
        self.metadata.source_files = list(
            dict.fromkeys(self.metadata.source_files + other_variable.metadata.source_files)
        )
        self.metadata.source_file_info = {
            **self.metadata.source_file_info,
            **other_variable.metadata.source_file_info,
        }

        merged_time_variable = Variable(
            original_unit=ep.units.posixtime,
            data=merged_times[sort_idx],
            description=time_variable.metadata.description,
            standard_name=typing.cast("StandardName", time_variable.metadata.standard_name),
        )
        merged_time_variable.metadata.original_cadence_seconds = time_variable.metadata.original_cadence_seconds
        merged_time_variable.metadata.source_files = list(
            dict.fromkeys(time_variable.metadata.source_files + other_time_variable.metadata.source_files)
        )
        merged_time_variable.metadata.source_file_info = {
            **time_variable.metadata.source_file_info,
            **other_time_variable.metadata.source_file_info,
        }

        return merged_time_variable

    def __hash__(self) -> int:
        """Computes a hash value for the variable based on its holding data.

        Returns:
            int: The integer hash value.
        """
        return hash(self._data.tobytes())
