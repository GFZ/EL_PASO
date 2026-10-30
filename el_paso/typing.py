# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

"""Import-safe typing helpers for data standards and saving strategies.

The aliases in this module are safe to import from inside EL-PASO
modules. Concrete EL-PASO classes are exposed lazily so user code can also import
them from here for annotations without creating import cycles during package
initialization.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias

from el_paso.variable import Variable

if TYPE_CHECKING:
    from el_paso import ExtractionInfo
    from el_paso.data_standard import ConsistencyCheck, DataStandard, VariableInfo
    from el_paso.data_standards import GFZStandard, PRBEMStandard
    from el_paso.dataset.metadata import GFZMetaData, PRBEMMetaData
    from el_paso.one_of import OneOf
    from el_paso.processing.compute_magnetic_field_variables import VariableRequest
    from el_paso.saving_strategies.daily_leo_rb_strategy import DailyLEORBStrategy
    from el_paso.saving_strategies.daily_wave_strategy import DailyWaveStrategy
    from el_paso.saving_strategies.gfz_strategy import GFZStrategy
    from el_paso.saving_strategies.monthly_density_strategy import MonthlyDensityStrategy
    from el_paso.saving_strategies.monthly_rb_strategy import MonthlyRBStrategy
    from el_paso.saving_strategies.rbsp_density_strategy import RBSPDensityStrategy
    from el_paso.saving_strategies.single_file_strategy import SingleFileStrategy
    from el_paso.saving_strategy import OutputFile, SavingStrategy
    from el_paso.variable import VariableMetadata

MagFieldVarTypes: TypeAlias = Literal[
    "Alpha_LC_Eq",
    "Alpha_LC",
    "Alpha_DLC_Eq",
    "Alpha_DLC",
    "B_Calc",
    "B_fofl",
    "B_Eq",
    "B_mirr",
    "xGEO_Eq",
    "MLT",
    "R_Eq",
    "MLT_Eq",
    "L_star",
    "L_m",
    "Alpha_Eq",
    "InvMu",
    "InvK",
    "I",
    "f_ce",
    "f_ce_Eq",
]

FixedDimensionName = Literal["Position_components", "min_max", "north_south", "W_components"]

InternalName: TypeAlias = (
    Literal[
        "FEDU",
        "FEDU_SA",
        "FEDO",
        "FEIU",
        "FEIU_SA",
        "FPDU",
        "FPDU_SA",
        "FIDU",
        "FIDU_SA",
        "Energy_FEDU",
        "Energy_FEDO",
        "Energy_FEIU",
        "Energy_FPDU",
        "Energy_FIDU",
        "Epoch",
        "Alpha",
        "Alpha_range",
        "Alpha_Eq_range",
        "Position",
        "MLat",
        "PSD",
        "Position_geo_alt",
        "Position_geo_lat",
        "Position_geo_lon",
        "Number_density_scpot",
        "Number_density_scpot_Eq",
        "Number_density_spectrogram",
        "Number_density_spectrogram_Eq",
        "Number_density_other",
        "Number_density_other_Eq",
        "Wave_normal_angle",
        "Wave_ellipticity",
        "Wave_planarity",
        "Wave_frequency",
        "Magnetic_Power_Spectral_Density",
        "Wave_frequency_bandwidth",
        "B_total_obs",
        "Kp",
        "Dst",
        "Pdyn",
        "ByIMF",
        "BzIMF",
        "Vsw",
        "Nsw",
        "G1",
        "G2",
        "G3",
        "W_params",
        "InvMu_obs",
        "LCDS",
    ]
    | MagFieldVarTypes
)

PRBEMName: TypeAlias = InternalName
"""PRBEM-standard variable names, which match EL-PASO internal names."""

GFZVarNames: TypeAlias = Literal[
    # BEGIN GENERATED GFZ_VAR_NAMES
    "BB",
    "B_eq",
    "B_sat",
    "B_total",
    "ByIMF",
    "BzIMF",
    "Dst",
    "FEDO",
    "FEDU_SA",
    "FEIU",
    "FEIU_SA",
    "FIDU",
    "FIDU_SA",
    "FPDU",
    "FPDU_SA",
    "Flux",
    "G1",
    "G2",
    "G3",
    "InvK",
    "InvMu",
    "InvMu_obs",
    "Kp",
    "LCDS",
    "Lm",
    "Lstar",
    "MLT",
    "MLT0",
    "MLat",
    "Nsw",
    "PSD",
    "Pdyn",
    "R0",
    "Vsw",
    "W_params",
    "alpha_dlc",
    "alpha_dlc_eq",
    "alpha_eq_model",
    "alpha_eq_range",
    "alpha_lc",
    "alpha_lc_eq",
    "alpha_local",
    "alpha_local_range",
    "density_other",
    "density_other_eq",
    "density_scpot",
    "density_scpot_eq",
    "density_spectrogram",
    "density_spectrogram_eq",
    "ellipticity",
    "energy_FEDO",
    "energy_FEIU",
    "energy_FIDU",
    "energy_FPDU",
    "energy_channels",
    "fce",
    "fce_eq",
    "freq",
    "freq_bw",
    "geo_alt",
    "geo_lat",
    "geo_lon",
    "planarity",
    "time",
    "wave_wna",
    "xGEO",
    # END GENERATED GFZ_VAR_NAMES
]
"""Variable names used by the GFZ output standard.

Generated from `GFZStandard().variable_infos` by `hooks/generate_metadata_stubs.py`. Do not edit the
generated block by hand; edit `el_paso/data_standards/gfz_standard.py` and regenerate instead.
"""

StandardName: TypeAlias = PRBEMName | GFZVarNames | Literal["metadata", "global_metadata"]
"""Any standard-facing variable name accepted by EL-PASO data standards."""

MagneticFieldLiteral: TypeAlias = Literal[
    "Dip",
    "T89",
    "T01",
    "T01s",
    "TS04",
    "TS05",
    "T04s",
    "T96",
    "OP77Q",
    "OP77",
]
"""Supported magnetic-field model identifiers."""

MagInputKeys: TypeAlias = Literal[
    "Kp", "Dst", "Nsw", "Vsw", "Pdyn", "ByIMF", "BzIMF", "G1", "G2", "G3", "W1", "W2", "W3", "W4", "W5", "W6", "AL"
]
MFSFormats: TypeAlias = Literal["nc", "cdf", "h5", "mat", ".nc", ".cdf", ".h5", ".mat"]
"""File formats supported by MonthlyRBStrategy."""

TimeInterval: TypeAlias = tuple[datetime, datetime]
"""Inclusive start and end datetimes for a processing or saving interval."""

FileCadence: TypeAlias = Literal["daily", "monthly", "single_file"] | Callable[[datetime], datetime]
"""Frequency at which files are organized.

Either one of the built-in literals, or a custom callable (e.g. a generator function)
that takes the current time and returns the next file boundary time. Use a callable
for cadences that don't fit a fixed interval, such as irregular weekly files.
"""

VariablesDict: TypeAlias = dict[InternalName, Variable]
"""Dictionary of `Variable` objects to save, keyed by internal variable name. The type of
`save()`'s `variables_dict` parameter."""

SavedDataDict: TypeAlias = dict[InternalName | Literal["metadata", "global_metadata"], Any]
"""Dictionary passed to saving backends, keyed by internal variable name, ``"metadata"`` (per-variable
metadata) or ``"global_metadata"`` (file-level metadata)."""

FileLoader: TypeAlias = Callable[[Path], dict[StandardName, Any]]
"""Callable that loads a data file into a dictionary keyed by standard variable names."""


class FileWriter(Protocol):
    """Callable interface for writing standardized EL-PASO data to disk."""

    def __call__(
        self,
        file_path: Path,
        data_dict: SavedDataDict,
        data_standard: DataStandard,
    ) -> None:
        """Write `data_dict` to `file_path` using `data_standard`."""
        ...


class Recipe(Protocol):
    """Callable interface for a mission recipe under `el_paso.recipes`.

    A recipe downloads, processes, and saves one mission's data for a time range.
    `start_time` and `end_time` are its only required parameters; every recipe
    also accepts the rest of this shared surface, each with its own default so
    :func:`el_paso.cli.recipe_cli.build_recipe_command` can expose it as an
    optional command line option.

    `satellite`, `mag_field`, and `save_strategy` are typed as `Any` here rather
    than as a concrete `Literal` or `str`: each recipe narrows them to its own
    mission-specific `Literal` of valid values, and parameter types are checked
    contravariantly, so a protocol member typed any narrower than `Any` (e.g.
    `str`) would reject every recipe's narrower `Literal` annotation.
    """

    def __call__(
        self,
        start_time: datetime,
        end_time: datetime,
        *,
        satellite: Any = ...,  # noqa: ANN401 (must be Any: see class docstring on contravariance)
        mag_field: Any = ...,  # noqa: ANN401 (must be Any: see class docstring on contravariance)
        raw_data_path: str | Path = ...,
        processed_data_path: str | Path = ...,
        bin_cadence: timedelta = ...,
        num_cores: int = ...,
        skip_existing: bool = ...,
        save_strategy: Any = ...,  # noqa: ANN401 (must be Any: see class docstring on contravariance)
        save_indices_sw: bool = ...,
    ) -> None:
        """Process and save data for the interval from `start_time` to `end_time`."""
        ...


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ConsistencyCheck": ("el_paso.data_standard", "ConsistencyCheck"),
    "DailyWaveStrategy": ("el_paso.saving_strategies.daily_wave_strategy", "DailyWaveStrategy"),
    "GFZStandard": ("el_paso.data_standards.gfz_standard", "GFZStandard"),
    "GFZStrategy": ("el_paso.saving_strategies.gfz_strategy", "GFZStrategy"),
    "DataStandard": ("el_paso.data_standard", "DataStandard"),
    "MonthlyDensityStrategy": ("el_paso.saving_strategies.monthly_density_strategy", "MonthlyDensityStrategy"),
    "RBSPDensityStrategy": ("el_paso.saving_strategies.rbsp_density_strategy", "RBSPDensityStrategy"),
    "MonthlyRBStrategy": ("el_paso.saving_strategies.monthly_rb_strategy", "MonthlyRBStrategy"),
    "DailyLEORBStrategy": ("el_paso.saving_strategies.daily_leo_rb_strategy", "DailyLEORBStrategy"),
    "OneOf": ("el_paso.one_of", "OneOf"),
    "OutputFile": ("el_paso.saving_strategy", "OutputFile"),
    "PRBEMStandard": ("el_paso.data_standards.prbem_standard", "PRBEMStandard"),
    "VariableRequest": ("el_paso.processing.compute_magnetic_field_variables", "VariableRequest"),
    "SavingStrategy": ("el_paso.saving_strategy", "SavingStrategy"),
    "SingleFileStrategy": ("el_paso.saving_strategies.single_file_strategy", "SingleFileStrategy"),
    "Variable": ("el_paso.variable", "Variable"),
    "VariableInfo": ("el_paso.data_standard", "VariableInfo"),
    "VariableMetadata": ("el_paso.variable", "VariableMetadata"),
    "GFZMetaData": ("el_paso.dataset.metadata", "GFZMetaData"),
    "PRBEMMetaData": ("el_paso.dataset.metadata", "PRBEMMetaData"),
    "ExtractionInfo": ("el_paso", "ExtractionInfo"),
}


def __getattr__(name: str) -> object:
    """Lazily resolve concrete EL-PASO classes exported for user annotations."""
    if name not in _LAZY_EXPORTS:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)

    module_name, attribute_name = _LAZY_EXPORTS[name]
    attribute = getattr(import_module(module_name), attribute_name)
    globals()[name] = attribute
    return attribute


def __dir__() -> list[str]:
    """Return public names exposed by this import-safe typing module."""
    return __all__ + [k for k in globals() if k.startswith("__") and k.endswith("__")]


__all__ = [
    "ConsistencyCheck",
    "DailyLEORBStrategy",
    "DailyWaveStrategy",
    "DataStandard",
    "ExtractionInfo",
    "FileCadence",
    "FileLoader",
    "FileWriter",
    "GFZMetaData",
    "GFZStandard",
    "GFZStrategy",
    "GFZVarNames",
    "InternalName",
    "MFSFormats",
    "MagFieldVarTypes",
    "MagInputKeys",
    "MagneticFieldLiteral",
    "MonthlyDensityStrategy",
    "MonthlyRBStrategy",
    "OneOf",
    "OutputFile",
    "PRBEMMetaData",
    "PRBEMName",
    "PRBEMStandard",
    "RBSPDensityStrategy",
    "Recipe",
    "SavedDataDict",
    "SavingStrategy",
    "SingleFileStrategy",
    "StandardName",
    "TimeInterval",
    "Variable",
    "VariableInfo",
    "VariableMetadata",
    "VariableRequest",
    "VariablesDict",
]
