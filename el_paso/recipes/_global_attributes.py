# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

"""Global attributes of source files that recipes carry into the processed files.

Each list was chosen by running ``el-paso inspect <file> --metadata`` on a sample raw file of the product
family. Only attributes found in that family are listed, because requesting a missing one logs a warning
for every source file. The lists are passed as ``global_attribute_infos`` to ``ep.extract_variables_from_files``.
"""

from pathlib import Path

import el_paso as ep

# ISTP/SPDF CDF files (RBSP, DMSP, THEMIS, ELFIN, Galileo EMU) that hold license, PI and version information.
ISTP_WITH_RULES_OF_USE = [
    ep.GlobalAttributeInfo("Rules_of_use"),
    ep.GlobalAttributeInfo("PI_name"),
    ep.GlobalAttributeInfo("PI_affiliation"),
    ep.GlobalAttributeInfo("Data_version", result_key="source_data_version"),
    ep.GlobalAttributeInfo("Logical_source"),
]

# ISTP CDF files of the NOAA NGDC archive (GOES-8 to 15, POES) which have no Rules_of_use attribute.
NOAA_NGDC_CDF = [
    ep.GlobalAttributeInfo("PI_name"),
    ep.GlobalAttributeInfo("PI_affiliation"),
    ep.GlobalAttributeInfo("Logical_source"),
    ep.GlobalAttributeInfo("institution"),
]

# ERG Science Center files whose attribute names are capitalized like in the ISTP guidelines.
ERG_MIXED_CASE = [
    ep.GlobalAttributeInfo("Rules_of_use"),
    ep.GlobalAttributeInfo("PI_name"),
    ep.GlobalAttributeInfo("PI_affiliation"),
    ep.GlobalAttributeInfo("Data_version", result_key="source_data_version"),
    ep.GlobalAttributeInfo("Logical_source"),
    ep.GlobalAttributeInfo("Generated_by"),
]

# ERG Science Center files whose attribute names are all upper case (e.g. XEP).
ERG_UPPER_CASE = [
    ep.GlobalAttributeInfo("RULES_OF_USE", result_key="Rules_of_use"),
    ep.GlobalAttributeInfo("PI_NAME", result_key="PI_name"),
    ep.GlobalAttributeInfo("PI_AFFILIATION", result_key="PI_affiliation"),
    ep.GlobalAttributeInfo("DATA_VERSION", result_key="source_data_version"),
    ep.GlobalAttributeInfo("LOGICAL_SOURCE", result_key="Logical_source"),
    ep.GlobalAttributeInfo("GENERATED_BY", result_key="Generated_by"),
]

# GOES-R series netCDF files (ACDD conventions).
GOES_R_NETCDF = [
    ep.GlobalAttributeInfo("license"),
    ep.GlobalAttributeInfo("acknowledgment"),
    ep.GlobalAttributeInfo("creator_name"),
    ep.GlobalAttributeInfo("publisher_name"),
    ep.GlobalAttributeInfo("institution"),
    ep.GlobalAttributeInfo("metadata_link"),
]

# POES SEM-1 CDF files (NOAA-14 and earlier) of SPDF, which have no institution attribute but an Acknowledgement.
NOAA_SEM1_CDF = [
    ep.GlobalAttributeInfo("PI_name"),
    ep.GlobalAttributeInfo("PI_affiliation"),
    ep.GlobalAttributeInfo("Logical_source"),
    ep.GlobalAttributeInfo("Acknowledgement"),
]

# GOES-R series orbit (ephemeris) netCDF files, which have no acknowledgment and metadata_link attributes.
GOES_R_EPHEMERIS_NETCDF = [
    ep.GlobalAttributeInfo("license"),
    ep.GlobalAttributeInfo("creator_name"),
    ep.GlobalAttributeInfo("publisher_name"),
    ep.GlobalAttributeInfo("institution"),
]

# ERG Science Center predicted orbit files. Their RULES_OF_USE is "TBD" and PI_NAME is blank, so both are left out.
ERG_PREDICTED_ORBIT = [
    ep.GlobalAttributeInfo("PI_AFFILIATION", result_key="PI_affiliation"),
    ep.GlobalAttributeInfo("DATA_VERSION", result_key="source_data_version"),
    ep.GlobalAttributeInfo("LOGICAL_SOURCE", result_key="Logical_source"),
    ep.GlobalAttributeInfo("GENERATED_BY", result_key="Generated_by"),
]


def _terms(mission: str) -> list[ep.GlobalAttributeInfo]:
    """Gives the texts stored in ``<mission>/terms/`` as attributes.

    These are the terms of use and credits that a data product states in its own files or on the web page it is
    served from. To update one, replace its file.
    """
    folder = Path(__file__).parent / mission / "terms"
    return [ep.GlobalAttributeInfo(file.stem, value=file.read_text().strip()) for file in sorted(folder.glob("*.txt"))]


ERG_SWX_XEP_TEXT = _terms("arase")
LANL_GPS_ASCII = _terms("gps")
LANL_GEOGRID_ASCII = _terms("lanl_geogrid")
ESA_NGRM_CSV = _terms("esa")
PROBAV_EPT_ASCII = _terms("probav")
