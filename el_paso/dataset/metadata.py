# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

"""Metadata module for DataSet metadata management."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

from astropy import units as u

from el_paso.source_metadata import Header
from el_paso.variable import VariableMetadata

if TYPE_CHECKING:
    from el_paso.dataset.dataset import DataSet

logger = logging.getLogger(__name__)


class DatasetMetadata:
    """Attribute-accessible metadata container for a DataSet."""

    def __init__(self, dataset: DataSet | None = None) -> None:
        """Create a metadata namespace bound to a dataset."""
        self._dataset = dataset

    @property
    def header(self) -> Header:
        """The file-level metadata (source files and attributes, data usage, EL-PASO provenance).

        It is read from the files together with the first variable that gets loaded, so it is
        empty until a variable has been accessed.
        """
        flat = self._dataset._header_flat if self._dataset is not None else {}  # noqa: SLF001
        return Header.from_flat(flat)

    def _coerce_metadata(self, value: object) -> VariableMetadata | object:
        if isinstance(value, VariableMetadata):
            return value

        if isinstance(value, dict):
            metadata_dict = cast("dict[str, Any]", value)

            unit_value = metadata_dict.get("unit", u.dimensionless_unscaled)
            if isinstance(unit_value, str) and unit_value not in {"", "unknown"}:
                try:
                    unit_value = u.Unit(unit_value)
                except Exception:  # noqa: BLE001
                    unit_value = u.dimensionless_unscaled

            metadata = VariableMetadata(
                unit=unit_value if isinstance(unit_value, u.UnitBase) else u.dimensionless_unscaled,
                original_cadence_seconds=metadata_dict.get("original_cadence_seconds", 0),
                source_files=metadata_dict.get("source_files", []),
                description=metadata_dict.get("description", ""),
                processing_notes=metadata_dict.get("processing_notes", ""),
                standard_name=metadata_dict.get("standard_name", ""),
            )

            for key, attr_value in metadata_dict.items():
                if hasattr(metadata, key):
                    continue
                setattr(metadata, key, attr_value)

            return metadata

        return value

    def __getattr__(self, name: str) -> VariableMetadata | object:
        if name.startswith("_"):
            msg = f"'{self.__class__.__name__}' object has no attribute '{name}'"
            raise AttributeError(msg)

        if name in self.__dict__:
            return self.__dict__[name]

        dataset = self._dataset

        if dataset is not None:
            # Valid variable name
            if name in dataset.possible_variables:
                currently_loading = dataset.__dict__.get("_currently_loading", set())

                if name not in currently_loading:
                    dataset._load_variable(name)  # noqa: SLF001

                    if name in self.__dict__:
                        return self.__dict__[name]
                if name == "datetime":
                    epoch_standard = dataset.saving_strategy.data_standard.get_standard_name("Epoch")
                    epoch_meta = cast("VariableMetadata", self.__dict__.get(epoch_standard))
                    # Create a separate metadata object for `datetime` so we do not modify the original Epoch metadata
                    if epoch_meta is not None:
                        datetime_meta = VariableMetadata(
                            unit=epoch_meta.unit,
                            original_cadence_seconds=epoch_meta.original_cadence_seconds,
                            source_files=list(epoch_meta.source_files),
                            description=(
                                "Python datetime objects converted from Epoch variable. "
                                "This variable is not saved to disk but computed on the fly when requested."
                            ),
                            processing_notes=epoch_meta.processing_notes,
                            standard_name=epoch_meta.standard_name,
                        )

                        datetime_meta.add_processing_note("Computed datetime from Epoch.")

                        object.__setattr__(self, "datetime", datetime_meta)
                        return datetime_meta

                # Valid variable but no metadata found
                return {}

            # Invalid variable name
            _, levenstein_info = dataset.find_similar_variable(name)
            if levenstein_info["min_distance"] <= 2:
                msg = f"Cannot set attribute '{name}'. Maybe you meant '{levenstein_info['var_name']}'?"
            else:
                msg = f"Cannot set attribute '{name}'. It is not part of {dataset.saving_strategy.data_standard}."
        raise AttributeError(msg)

    def as_dict(self) -> dict[str, Any]:
        """Return metadata for all loaded variables as a dict."""
        return {name: value for name, value in self.__dict__.items() if not name.startswith("_")}

    def to_dict(self) -> dict[str, Any]:
        """Alias for `as_dict()` to provide a more intuitive method name for users."""
        return self.as_dict()

    def __repr__(self) -> str:
        return repr(self.to_dict())

    def __str__(self) -> str:
        return self.__repr__()

    def __setattr__(self, name: str, value: object) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return

        object.__setattr__(self, name, self._coerce_metadata(value))


class GFZMetaData(DatasetMetadata):
    """Metadata container for GFZStandard.

    Attribute names and descriptions are generated from `GFZStandard().variable_infos` by
    `hooks/generate_metadata_stubs.py`; `datetime` is a computed extra added by `DataSet`.

    Attributes:
        datetime (VariableMetadata): Metadata for the computed `datetime` variable.
            <!-- BEGIN GENERATED GFZ_METADATA_ATTRS DOCS -->
        BB (VariableMetadata): Magnetic power spectral density of the observed waves.
        B_eq (VariableMetadata): Calculated magnetic field at the equator.
        B_sat (VariableMetadata): Observered magnetic field at the satellite location.
        B_total (VariableMetadata): Calculated magnetic field at the satellite location.
        ByIMF (VariableMetadata): GSM y-component of the interplanetary magnetic field.
        BzIMF (VariableMetadata): GSM z-component of the interplanetary magnetic field.
        Dst (VariableMetadata): Disturbance storm time index.
        FEDO (VariableMetadata): Electron differential omnidirectional flux.
        FEDU_SA (VariableMetadata): Electron differential flux, spin-averaged over the look directions (no pitch
            angle resolution).
        FEIU (VariableMetadata): Electron integral unidirectional flux.
        FEIU_SA (VariableMetadata): Electron integral flux, spin-averaged over the look directions (no pitch angle
            resolution).
        FIDU (VariableMetadata): Ion (total, all species) differential unidirectional flux.
        FIDU_SA (VariableMetadata): Ion (total, all species) differential flux, spin-averaged over the look
            directions (no pitch angle resolution).
        FPDU (VariableMetadata): Proton differential unidirectional flux.
        FPDU_SA (VariableMetadata): Proton differential flux, spin-averaged over the look directions (no pitch angle
            resolution).
        Flux (VariableMetadata): Electron differential unidirectional flux.
        G1 (VariableMetadata): Tsyganenko G1 parameter.
        G2 (VariableMetadata): Tsyganenko G2 parameter.
        G3 (VariableMetadata): Tsyganenko G3 parameter.
        InvK (VariableMetadata): Calculated modified second adiabatic invariant.
        InvMu (VariableMetadata): Calculated first adiabatic invariant from modelled magnetic field.
        InvMu_obs (VariableMetadata): Calculated first adiabatic invariant from magnetic field observations.
        Kp (VariableMetadata): Planetary Kp geomagnetic index.
        LCDS (VariableMetadata): Last Closed Drift Shell.
        Lm (VariableMetadata): Calculated Lm of the particles.
        Lstar (VariableMetadata): Calculated Lstar of the particles.
        MLT (VariableMetadata): Magnetic local time at the satellite location.
        MLT0 (VariableMetadata): Magnetic local time at the mapped magnetic equator.
        MLat (VariableMetadata): Magnetic latitude of the satellite location.
        Nsw (VariableMetadata): Solar wind proton density.
        PSD (VariableMetadata): Calculated phase space density of particles.
        Pdyn (VariableMetadata): Solar wind dynamic pressure.
        R0 (VariableMetadata): Radial distance of the satellite location mapped to the equator.
        Vsw (VariableMetadata): Solar wind bulk speed.
        W_params (VariableMetadata): Tsyganenko-Sitnov W1-W6 parameters.
        alpha_dlc (VariableMetadata): Drift loss cone size at the satellite location, calculated in the IGRF field
            without external magnetic field model, i.e. independent of the magnetic field model of the file.
        alpha_dlc_eq (VariableMetadata): Drift loss cone size at the satellite location mapped to the equator with
            the magnetic field model of the file.
        alpha_eq_model (VariableMetadata): Calculated equatorial pitch angles of the particles.
        alpha_eq_range (VariableMetadata): Equatorial pitch angle ranges of the particles.
        alpha_lc (VariableMetadata): Bounce loss cone size at the satellite location, separately for the foot points
            in the northern (north_south index 0) and southern (index 1) magnetic hemisphere.
        alpha_lc_eq (VariableMetadata): Bounce loss cone size at the satellite location mapped to the equator,
            separately for the foot points in the northern (north_south index 0) and southern (index 1) magnetic
            hemisphere.
        alpha_local (VariableMetadata): Local pitch angles of the particles.
        alpha_local_range (VariableMetadata): Local pitch angle ranges of the particles.
        density_other (VariableMetadata): Electron number density at the satellite location, derived by other methods.
        density_other_eq (VariableMetadata): Electron number density derived by other methods, mapped to the
            magnetic equator.
        density_scpot (VariableMetadata): Electron number density at the satellite location, derived from the
            spacecraft potential.
        density_scpot_eq (VariableMetadata): Electron number density derived from the spacecraft potential, mapped
            to the magnetic equator.
        density_spectrogram (VariableMetadata): Electron number density at the satellite location, derived from wave
            spectrograms.
        density_spectrogram_eq (VariableMetadata): Electron number density derived from wave spectrograms, mapped to
            the magnetic equator.
        ellipticity (VariableMetadata): Frequency of the power spectral density.
        energy_FEDO (VariableMetadata): Central energy of measured omnidirecitonal flux.
        energy_FEIU (VariableMetadata): Central energy of measured integral flux.
        energy_FIDU (VariableMetadata): Central energy of measured ion differential flux.
        energy_FPDU (VariableMetadata): Central energy of measured proton differential flux.
        energy_channels (VariableMetadata): Central energy of measured differential flux.
        fce (VariableMetadata): Electron gyrofrequency at the satellite location.
        fce_eq (VariableMetadata): Electron gyrofrequency mapped to the magnetic equator.
        freq (VariableMetadata): Frequency of the power spectral density.
        freq_bw (VariableMetadata): Frequency of the power spectral density.
        geo_alt (VariableMetadata): Altitude in geographic cartesian coordinates.
        geo_lat (VariableMetadata): Latitude in geographic cartesian coordinates.
        geo_lon (VariableMetadata): Longitude in geographic cartesian coordinates.
        planarity (VariableMetadata): Frequency of the power spectral density.
        time (VariableMetadata): Time in MATLAB datenum format.
        wave_wna (VariableMetadata): Frequency of the power spectral density.
        xGEO (VariableMetadata): Position in geographic cartesian coordinates.
            <!-- END GENERATED GFZ_METADATA_ATTRS DOCS -->
    """

    datetime: VariableMetadata
    # BEGIN GENERATED GFZ_METADATA_ATTRS
    BB: VariableMetadata
    B_eq: VariableMetadata
    B_sat: VariableMetadata
    B_total: VariableMetadata
    ByIMF: VariableMetadata
    BzIMF: VariableMetadata
    Dst: VariableMetadata
    FEDO: VariableMetadata
    FEDU_SA: VariableMetadata
    FEIU: VariableMetadata
    FEIU_SA: VariableMetadata
    FIDU: VariableMetadata
    FIDU_SA: VariableMetadata
    FPDU: VariableMetadata
    FPDU_SA: VariableMetadata
    Flux: VariableMetadata
    G1: VariableMetadata
    G2: VariableMetadata
    G3: VariableMetadata
    InvK: VariableMetadata
    InvMu: VariableMetadata
    InvMu_obs: VariableMetadata
    Kp: VariableMetadata
    LCDS: VariableMetadata
    Lm: VariableMetadata
    Lstar: VariableMetadata
    MLT: VariableMetadata
    MLT0: VariableMetadata
    MLat: VariableMetadata
    Nsw: VariableMetadata
    PSD: VariableMetadata
    Pdyn: VariableMetadata
    R0: VariableMetadata
    Vsw: VariableMetadata
    W_params: VariableMetadata
    alpha_dlc: VariableMetadata
    alpha_dlc_eq: VariableMetadata
    alpha_eq_model: VariableMetadata
    alpha_eq_range: VariableMetadata
    alpha_lc: VariableMetadata
    alpha_lc_eq: VariableMetadata
    alpha_local: VariableMetadata
    alpha_local_range: VariableMetadata
    density_other: VariableMetadata
    density_other_eq: VariableMetadata
    density_scpot: VariableMetadata
    density_scpot_eq: VariableMetadata
    density_spectrogram: VariableMetadata
    density_spectrogram_eq: VariableMetadata
    ellipticity: VariableMetadata
    energy_FEDO: VariableMetadata  # noqa: N815
    energy_FEIU: VariableMetadata  # noqa: N815
    energy_FIDU: VariableMetadata  # noqa: N815
    energy_FPDU: VariableMetadata  # noqa: N815
    energy_channels: VariableMetadata
    fce: VariableMetadata
    fce_eq: VariableMetadata
    freq: VariableMetadata
    freq_bw: VariableMetadata
    geo_alt: VariableMetadata
    geo_lat: VariableMetadata
    geo_lon: VariableMetadata
    planarity: VariableMetadata
    time: VariableMetadata
    wave_wna: VariableMetadata
    xGEO: VariableMetadata  # noqa: N815
    # END GENERATED GFZ_METADATA_ATTRS


class PRBEMMetaData(DatasetMetadata):
    """Metadata container for PRBEMStandard.

    Attribute names and descriptions are generated from `PRBEMStandard().variable_infos` by
    `hooks/generate_metadata_stubs.py`; `datetime` is a computed extra added by `DataSet`.

    Attributes:
        datetime (VariableMetadata): Metadata for the computed `datetime` variable.
            <!-- BEGIN GENERATED PRBEM_METADATA_ATTRS DOCS -->
        Alpha (VariableMetadata): Local pitch angle the instrument is looking at
        Alpha_Eq (VariableMetadata): Computed equatorial pitch angle the instrument is looking from Alpha, B_Calc
            and B_Eq
        B_Calc (VariableMetadata): Calculated magnetic field strength at the spacecraft position
        B_Eq (VariableMetadata): Calculated magnetic field strength at magnetic equator
        B_total_obs (VariableMetadata): Observed magnetic field strength at the spacecraft position
        ByIMF (VariableMetadata): GSM y-component of the interplanetary magnetic field.
        BzIMF (VariableMetadata): GSM z-component of the interplanetary magnetic field.
        Dst (VariableMetadata): Disturbance storm time index.
        Energy_FEDU (VariableMetadata): Central energy of unidirectional differential electron flux
        Energy_FPDU (VariableMetadata): Central energy of unidirectional differential proton flux
        Epoch (VariableMetadata): Posix Time
        FEDU (VariableMetadata): Processed unidirectional differential electron flux
        FPDU (VariableMetadata): Processed unidirectional differential proton flux
        G1 (VariableMetadata): Tsyganenko G1 parameter.
        G2 (VariableMetadata): Tsyganenko G2 parameter.
        G3 (VariableMetadata): Tsyganenko G3 parameter.
        InvK (VariableMetadata): Calculated modified second adiabatic invariant.
        InvMu (VariableMetadata): Calculated first adiabatic invariant from modelled magnetic field.
        InvMu_obs (VariableMetadata): Calculated first adiabatic invariant from magnetic field observations.
        Kp (VariableMetadata): Planetary Kp geomagnetic index.
        L_m (VariableMetadata): Calculated L McIlwain's L parameter
        L_star (VariableMetadata): Calculated Roederer's L* parameter
        MLT (VariableMetadata): Magnetic local time at the satellite location.
        Nsw (VariableMetadata): Solar wind proton density.
        Number_density_other (VariableMetadata): Electron number density at the satellite location, derived by other
            methods.
        Number_density_other_Eq (VariableMetadata): Electron number density derived by other methods, mapped to the
            magnetic equator.
        Number_density_scpot (VariableMetadata): Electron number density at the satellite location, derived from the
            spacecraft potential.
        Number_density_scpot_Eq (VariableMetadata): Electron number density derived from the spacecraft potential,
            mapped to the magnetic equator.
        Number_density_spectrogram (VariableMetadata): Electron number density at the satellite location, derived
            from wave spectrograms.
        Number_density_spectrogram_Eq (VariableMetadata): Electron number density derived from wave spectrograms,
            mapped to the magnetic equator.
        PSD (VariableMetadata): Calculated phase space density of particles.
        Pdyn (VariableMetadata): Solar wind dynamic pressure.
        Position (VariableMetadata): Spacecraft position in geographic cartesian coordinates
        R_Eq (VariableMetadata): Radial distance of the satellite location mapped to the equator.
        Vsw (VariableMetadata): Solar wind bulk speed.
        W_params (VariableMetadata): Tsyganenko-Sitnov W1-W6 parameters.
        xGEO_Eq (VariableMetadata): Satellite position mapped to the magnetic equator, in geographic cartesian
            coordinates.
            <!-- END GENERATED PRBEM_METADATA_ATTRS DOCS -->
    """

    datetime: VariableMetadata
    # BEGIN GENERATED PRBEM_METADATA_ATTRS
    Alpha: VariableMetadata
    Alpha_Eq: VariableMetadata
    B_Calc: VariableMetadata
    B_Eq: VariableMetadata
    B_total_obs: VariableMetadata
    ByIMF: VariableMetadata
    BzIMF: VariableMetadata
    Dst: VariableMetadata
    Energy_FEDU: VariableMetadata
    Energy_FPDU: VariableMetadata
    Epoch: VariableMetadata
    FEDU: VariableMetadata
    FPDU: VariableMetadata
    G1: VariableMetadata
    G2: VariableMetadata
    G3: VariableMetadata
    InvK: VariableMetadata
    InvMu: VariableMetadata
    InvMu_obs: VariableMetadata
    Kp: VariableMetadata
    L_m: VariableMetadata
    L_star: VariableMetadata
    MLT: VariableMetadata
    Nsw: VariableMetadata
    Number_density_other: VariableMetadata
    Number_density_other_Eq: VariableMetadata
    Number_density_scpot: VariableMetadata
    Number_density_scpot_Eq: VariableMetadata
    Number_density_spectrogram: VariableMetadata
    Number_density_spectrogram_Eq: VariableMetadata
    PSD: VariableMetadata
    Pdyn: VariableMetadata
    Position: VariableMetadata
    R_Eq: VariableMetadata
    Vsw: VariableMetadata
    W_params: VariableMetadata
    xGEO_Eq: VariableMetadata  # noqa: N815
    # END GENERATED PRBEM_METADATA_ATTRS
