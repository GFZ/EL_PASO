# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

import lazy_loader as lazy

# useful custom IRBEM aliases
IRBEM_SYSAXIS_GDZ = 0
IRBEM_SYSAXIS_GEO = 1
IRBEM_SYSAXIS_GSM = 2
IRBEM_SYSAXIS_GSE = 3
IRBEM_SYSAXIS_SM = 4
IRBEM_SYSAXIS_GEI = 5
IRBEM_SYSAXIS_MAG = 6
IRBEM_SYSAXIS_SPH = 7  # (geo in spherical)

# package wide variables
_release_mode: bool = False
_release_msg: str = ""
_release_commit: str = ""
_processed_data: dict[str, str | list[str]] | None = None  # None: not loaded yet
exit_after_download: bool = False
skip_download: bool = False

_CONSTANTS = [
    "IRBEM_SYSAXIS_GDZ",
    "IRBEM_SYSAXIS_GEI",
    "IRBEM_SYSAXIS_GEO",
    "IRBEM_SYSAXIS_GSE",
    "IRBEM_SYSAXIS_GSM",
    "IRBEM_SYSAXIS_MAG",
    "IRBEM_SYSAXIS_SM",
    "IRBEM_SYSAXIS_SPH",
]

# Submodules and their attributes are resolved on first access (SPEC 1), so that
# `import el_paso` does not pay for astropy, scipy, swvo and friends up front.
# Set EAGER_IMPORT=1 to turn this off and surface broken imports immediately.
__getattr__, _lazy_dir, _lazy_all = lazy.attach(
    __name__,
    submodules=[
        "cli",
        "data_standards",
        "dataset",
        "logger",
        "physics",
        "processing",
        "recipes",
        "saving_strategies",
        "typing",
        "units",
        "utils",
    ],
    submod_attrs={
        "cli.availability": ["satellite_availability"],
        "cli.recipe_cli": ["build_recipe_command", "run_recipe_cli"],
        "dataset": [
            "DataSet",
            "DatasetMetadata",
            "GFZDataSet",
            "GFZMetaData",
            "PRBEMDataSet",
            "PRBEMMetaData",
        ],
        "download": ["download", "exit_if_download_only"],
        "download_omm": ["download_omm"],
        "extract_variables_from_files": ["ExtractionInfo", "GlobalAttributeInfo", "extract_variables_from_files"],
        "load_indices_solar_wind_parameters": ["load_indices_solar_wind_parameters"],
        "logger": ["setup_logging"],
        "processed_data": ["get_processed_data", "load_author_file", "set_processed_data"],
        "processing": ["TimeBinMethod"],
        "release_mode": ["activate_release_mode", "get_release_msg", "is_in_release_mode"],
        "save": ["save"],
        "saving_strategy": ["SavingStrategy"],
        "variable": ["Variable"],
    },
)

__all__ = [*_CONSTANTS, *_lazy_all]  # noqa: PLE0604  (lazy_loader supplies the names)


def __dir__() -> list[str]:
    return sorted(__all__)


# Kept eager: this runs on import by design, and pulls in nothing heavy.
from el_paso.cache import cleanup_stale_cache as _cleanup_stale_cache  # noqa: E402

_cleanup_stale_cache()

__version__ = "2.3.0"


if TYPE_CHECKING:
    from el_paso import (
        cli,
        data_standards,
        dataset,
        logger,
        physics,
        processing,
        recipes,
        saving_strategies,
        typing,
        units,
        utils,
    )
    from el_paso.cli.availability import satellite_availability
    from el_paso.cli.recipe_cli import build_recipe_command, run_recipe_cli
    from el_paso.dataset import (
        DataSet,
        DatasetMetadata,
        GFZDataSet,
        GFZMetaData,
        PRBEMDataSet,
        PRBEMMetaData,
    )
    from el_paso.download import download, exit_if_download_only
    from el_paso.download_omm import download_omm
    from el_paso.extract_variables_from_files import ExtractionInfo, GlobalAttributeInfo, extract_variables_from_files
    from el_paso.load_indices_solar_wind_parameters import load_indices_solar_wind_parameters
    from el_paso.logger import setup_logging
    from el_paso.processed_data import get_processed_data, load_author_file, set_processed_data
    from el_paso.processing import TimeBinMethod
    from el_paso.release_mode import activate_release_mode, get_release_msg, is_in_release_mode
    from el_paso.save import save
    from el_paso.saving_strategy import SavingStrategy
    from el_paso.variable import Variable

    __all__ = [
        # Public constants
        "DataSet",
        "DatasetMetadata",
        "ExtractionInfo",
        "GFZDataSet",
        "GFZMetaData",
        "GlobalAttributeInfo",
        "PRBEMDataSet",
        "PRBEMMetaData",
        "SavingStrategy",
        "TimeBinMethod",
        "Variable",
        "activate_release_mode",
        "build_recipe_command",
        "cli",
        "data_standards",
        "dataset",
        "download",
        "download_omm",
        "exit_if_download_only",
        "extract_variables_from_files",
        "get_processed_data",
        "get_release_msg",
        "is_in_release_mode",
        "load_author_file",
        "load_indices_solar_wind_parameters",
        "logger",
        "physics",
        "processing",
        "recipes",
        "run_recipe_cli",
        "satellite_availability",
        "save",
        "saving_strategies",
        "set_processed_data",
        "setup_logging",
        "typing",
        "units",
        "utils",
    ]
