# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: LGPL-3.0-only

"""Re-exports the IRBEM Python wrapper from the external ``irbem`` package (``irbem-elpaso``).

The wrapper and the compiled ``libirbem.so`` used to live in EL-PASO. They now ship with
``irbem-elpaso``, and this module keeps ``el_paso.processing.magnetic_field_utils.irbem``
importable for existing code.
"""

from irbem import (
    DEFAULT_LIBIRBEM_PATH,
    EXT_MODELS,
    Coords,
    DriftLossConeOutput,
    DriftLossConeStatus,
    DriftShellOutput,
    FindFootPointOutput,
    FindMagEquatorOutput,
    FindMirrorPointOutput,
    GetFieldMultiOutput,
    InternalFieldModel,
    IrbemOptions,
    LCDSResult,
    LCDSSearchParams,
    LstarQuantity,
    MagFields,
    MakeLstarOutput,
    MakeLstarShellSplittingOutput,
    TraceFieldLineOutput,
)
from irbem.irbem import FORTRAN_BAD_VALUE

__all__ = [
    "DEFAULT_LIBIRBEM_PATH",
    "EXT_MODELS",
    "FORTRAN_BAD_VALUE",
    "Coords",
    "DriftLossConeOutput",
    "DriftLossConeStatus",
    "DriftShellOutput",
    "FindFootPointOutput",
    "FindMagEquatorOutput",
    "FindMirrorPointOutput",
    "GetFieldMultiOutput",
    "InternalFieldModel",
    "IrbemOptions",
    "LCDSResult",
    "LCDSSearchParams",
    "LstarQuantity",
    "MagFields",
    "MakeLstarOutput",
    "MakeLstarShellSplittingOutput",
    "TraceFieldLineOutput",
]
