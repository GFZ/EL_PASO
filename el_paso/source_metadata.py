# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

"""File-level (global) metadata of source files and of the processed files written from them."""

from __future__ import annotations

import functools
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    import git

logger = logging.getLogger(__name__)

SOFTWARE_LICENSE = "Apache-2.0"

_SECTIONS = ("source_attributes", "processed_data", "el_paso")


def normalize_attribute_value(value: Any) -> Any:  # noqa: ANN401
    """Converts an attribute value as read by cdflib, netCDF4 or h5py to plain Python types.

    Args:
        value (Any): The attribute value.

    Returns:
        Any: The normalized value.
    """
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        return normalize_attribute_value(value.item())
    if isinstance(value, (list, tuple)):
        items = [normalize_attribute_value(item) for item in value]
        return items[0] if len(items) == 1 else items
    return value


def read_all_global_attributes(path: Path | str) -> dict[str, Any] | None:
    """Reads every global attribute of a CDF, netCDF or HDF5 file, as stored in the file.

    This is what `el-paso inspect` shows, and what `read_global_attributes` picks from.

    Args:
        path (Path | str): The file.

    Returns:
        dict[str, Any] | None: The attributes with their raw values, or None for other formats.
    """
    path = Path(path)
    match path.suffix.lower():
        case ".cdf":
            import cdflib  # noqa: PLC0415

            return dict(cdflib.CDF(str(path)).globalattsget())
        case ".nc":
            import netCDF4  # noqa: PLC0415

            with netCDF4.Dataset(path) as file:
                return {key: file.getncattr(key) for key in file.ncattrs()}
        case ".h5":
            import h5py  # noqa: PLC0415

            with h5py.File(path, "r") as file:
                return dict(file.attrs)
        case _:
            return None


def read_global_attributes(path: Path | str, names: Iterable[str]) -> dict[str, Any]:
    """Reads the requested global attributes of a source file.

    Supported formats are CDF, netCDF and HDF5. Requested attributes that the file does not
    hold are skipped with a warning.

    Args:
        path (Path | str): The source file.
        names (Iterable[str]): The names of the global attributes to read.

    Returns:
        dict[str, Any]: The found attributes, keyed by name, with normalized values.
    """
    names = list(names)
    if not names:
        return {}

    path = Path(path)
    all_attributes = read_all_global_attributes(path)

    if all_attributes is None:
        logger.warning(
            f"Reading global attributes is not supported for {path.suffix} files! Skipping {path.name}. "
            "Set `value` on the GlobalAttributeInfo to give the attribute by hand."
        )
        return {}

    missing = [name for name in names if name not in all_attributes]
    if missing:
        logger.warning(
            f"Global attribute(s) {', '.join(missing)} not found in {path.name}. "
            f"Available: {', '.join(sorted(all_attributes))}. Run `el-paso inspect` on the file to see them."
        )

    return {name: normalize_attribute_value(all_attributes[name]) for name in names if name in all_attributes}


def collapse_attributes(per_file: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Merges the attributes of several source files into one dictionary.

    Args:
        per_file (Mapping[str, Mapping[str, Any]]): Attributes keyed by source file name.

    Returns:
        dict[str, Any]: The merged attributes.
    """
    keys = list(dict.fromkeys(key for attributes in per_file.values() for key in attributes))

    collapsed: dict[str, Any] = {}
    for key in keys:
        values = {file_name: attributes[key] for file_name, attributes in per_file.items() if key in attributes}
        distinct = list(dict.fromkeys(json.dumps(v, sort_keys=True, default=str) for v in values.values()))
        if len(values) == len(per_file) and len(distinct) == 1:
            collapsed[key] = next(iter(values.values()))
        else:
            collapsed[key] = values

    return collapsed


def get_git_repo() -> git.Repo | None:
    """Opens the git checkout this ``el_paso`` package is imported from.

    Only a source checkout (e.g. an editable install) has one: a repository merely enclosing an
    installed copy (e.g. a virtual environment inside a project folder) does not count.

    Returns:
        git.Repo | None: The repository, or None if there is none (or git is not available).
    """
    import git  # noqa: PLC0415

    try:
        package_dir = Path(__file__).resolve().parent
        repo = git.Repo(package_dir, search_parent_directories=True)
    except (git.InvalidGitRepositoryError, git.NoSuchPathError, git.GitCommandNotFound):
        return None

    if repo.working_tree_dir is None or Path(repo.working_tree_dir).resolve() / "el_paso" != package_dir:
        return None

    return repo


@functools.cache
def get_git_commit() -> str | None:
    """Returns the git commit of the EL-PASO code that is running, looked up once.

    Returns:
        str | None: The commit hash, or None if EL-PASO is not run from a git checkout.
    """
    repo = get_git_repo()
    if repo is None:
        return None

    try:
        return repo.head.commit.hexsha
    except ValueError:  # a repository without any commit
        return None


def el_paso_provenance() -> dict[str, Any]:
    """Describes this EL-PASO run, for the global metadata of processed files.

    Returns:
        dict[str, Any]: The EL-PASO version, the git commit of the EL-PASO code (if it runs from
            a git checkout), the UTC processing date and the software license.
    """
    import el_paso as ep  # noqa: PLC0415

    provenance: dict[str, Any] = {"version": ep.__version__}

    if commit := get_git_commit():
        provenance["git_commit"] = commit

    provenance["processing_date"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    provenance["software_license"] = SOFTWARE_LICENSE

    return provenance


def _decode_flat_value(value: Any) -> Any:  # noqa: ANN401
    """Reads back a per-file dictionary that was stored as a JSON string."""
    if isinstance(value, str) and value.startswith("{"):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


@dataclass(frozen=True)
class Header:
    """File-level metadata of a processed file, as found in `DataSet.metadata.header`.

    Attributes:
        source_file_names (list[str]): The source files the data was made from.
        source_attributes (dict[str, Any]): The global attributes requested from the source files
            (see `GlobalAttributeInfo`). An attribute that differs between files is a
            ``{file name: value}`` dictionary.
        processed_data (dict[str, Any]): Information about the processed data set with
            `set_processed_data` (author, license, ...). Empty if it was not set.
        el_paso (dict[str, Any]): The EL-PASO provenance (version, git commit if available,
            processing date and software license).
        other (dict[str, Any]): Any further file-level attributes in the file.
    """

    source_file_names: list[str] = field(default_factory=list)
    source_attributes: dict[str, Any] = field(default_factory=dict)
    processed_data: dict[str, Any] = field(default_factory=dict)
    el_paso: dict[str, Any] = field(default_factory=dict)
    other: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_flat(cls, flat: Mapping[str, Any]) -> Header:
        """Builds the header from file-level attributes as read from a file (``section__name`` keys).

        Args:
            flat (Mapping[str, Any]): The attributes as returned by the file loaders.

        Returns:
            Header: The structured header.
        """
        sections: dict[str, dict[str, Any]] = {section: {} for section in _SECTIONS}
        other: dict[str, Any] = {}

        for key, value in flat.items():
            section, separator, name = key.partition("__")
            if key == "source_file_names":
                continue
            if separator and section in sections:
                sections[section][name] = _decode_flat_value(value)
            else:
                other[key] = value

        return cls(source_file_names=as_str_list(flat.get("source_file_names")), **sections, other=other)

    def as_dict(self) -> dict[str, Any]:
        """The non-empty parts of the header as a nested dictionary."""
        parts = {
            "source_file_names": self.source_file_names,
            "source_attributes": self.source_attributes,
            "processed_data": self.processed_data,
            "el_paso": self.el_paso,
            "other": self.other,
        }
        return {key: value for key, value in parts.items() if value}

    def to_dict(self) -> dict[str, Any]:
        """Alias for `as_dict()` to provide a more intuitive method name for users."""
        return self.as_dict()


def _sanitize_key(key: str, max_length: int | None = None) -> str:
    key = re.sub(r"\W", "_", str(key))
    if not key or not key[0].isalpha():
        key = "a" + key
    return key[:max_length]


def _flat_value(value: Any) -> Any:  # noqa: ANN401
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)) and value and all(isinstance(item, str) for item in value):
        return list(value)
    return json.dumps(value, default=str)


def flatten_global_metadata(global_metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Flattens nested global metadata into attributes a file format can hold.

    Args:
        global_metadata (Mapping[str, Any]): The nested global metadata.

    Returns:
        dict[str, Any]: The flat attributes.
    """
    flat: dict[str, Any] = {}

    for key, value in global_metadata.items():
        if key in _SECTIONS and isinstance(value, dict):
            for sub_key, item in value.items():
                if item is not None:
                    flat[f"{key}{'__'}{_sanitize_key(sub_key)}"] = _flat_value(item)
        elif value is not None:
            flat[_sanitize_key(key)] = _flat_value(value)

    return flat


def global_metadata_to_mat_struct(global_metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Converts global metadata into nested dictionaries that ``scipy.io.savemat`` writes as structs.

    Args:
        global_metadata (Mapping[str, Any]): The nested global metadata.

    Returns:
        dict[str, Any]: The struct contents.
    """
    struct: dict[str, Any] = {}
    for key, value in global_metadata.items():
        if key in _SECTIONS and isinstance(value, dict):
            struct[key] = {
                _sanitize_key(sub_key, 31): _flat_value(item)  #  limit for struct field names in MATLAB v5 files
                for sub_key, item in value.items()
                if item is not None
            }
        elif value is not None:
            struct[_sanitize_key(key, 31)] = _flat_value(value)

    return struct


def mat_struct_to_flat_global_metadata(struct: Mapping[str, Any]) -> dict[str, Any]:
    """Reads a ``global_metadata`` struct loaded from a .mat file into the flat form of the other formats.

    Args:
        struct (Mapping[str, Any]): The loaded struct.

    Returns:
        dict[str, Any]: The flat global metadata, keyed like `flatten_global_metadata` output.
    """
    flat: dict[str, Any] = {}
    for key, value in struct.items():
        if key in _SECTIONS and isinstance(value, dict):
            for sub_key, item in value.items():
                flat[f"{key}{'__'}{sub_key}"] = normalize_attribute_value(item)
        else:
            flat[key] = normalize_attribute_value(value)

    return flat


def as_str_list(value: Any) -> list[str]:  # noqa: ANN401
    """Reads a list of file names back as written by any file format.

    Args:
        value (Any): The stored value.

    Returns:
        list[str]: The file names, without empty entries.
    """
    if value is None:
        return []
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("["):
            try:
                return as_str_list(json.loads(value))
            except json.JSONDecodeError:
                pass
        # cdflib joins a list of str attribute entries with a literal "\\N"
        return [item.strip() for item in value.replace("\\N", ",").split(",") if item.strip()]
    items = np.atleast_1d(np.asarray(value, dtype=object)).ravel().tolist()
    return [name for item in items for name in as_str_list(item)]


def merge_global_metadata(existing: Mapping[str, Any] | None, new: Mapping[str, Any]) -> dict[str, Any]:
    """Merges global metadata of an existing file with the metadata of newly appended data.

    The ``source_file_names`` of both are combined, and every other key takes the new value.

    Args:
        existing (Mapping[str, Any] | None): The global metadata already in the file.
        new (Mapping[str, Any]): The global metadata of the appended data.

    Returns:
        dict[str, Any]: The merged global metadata.
    """
    merged = {**(existing or {}), **new}

    key = "source_file_names"
    source_files = as_str_list((existing or {}).get(key)) + as_str_list(new.get(key))
    if source_files:
        merged[key] = sorted(dict.fromkeys(source_files))

    return merged
