# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

from el_paso.recipes.poes import POESSatellite

FIRST_SEM2_NOAA_SATELLITE = 15


def has_sem1_only(satellite: POESSatellite) -> bool:
    """Whether a satellite predates SEM-2, so it has no ``sem2_fluxes-2sec`` files.

    Args:
        satellite (POESSatellite): The satellite, e.g. ``"noaa14"`` or ``"metop1"``.

    Returns:
        bool: True for NOAA-14 and earlier.
    """
    return satellite.startswith("noaa") and int(satellite[4:]) < FIRST_SEM2_NOAA_SATELLITE
