# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

"""Optional information about the processed data product.

```yaml
author:
  - Jane Doe
  - John Roe
institution: Example Institute
license: CC-BY-4.0
```

Every key is optional. Keys like `author` take a list of strings (a single string counts as a list of
one), the others take a single string, see `PROCESSED_DATA_KEYS`. Unknown keys and values of another
type are rejected.
"""

import difflib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, cast

import el_paso as ep


@dataclass(frozen=True)
class ProcessedDataKey:
    """The schema of one key of the processed data information.

    Attributes:
        description (str): What the key is for.
        multiple (bool): If True, the value is a list of strings (a single string is read as a list
            of one). If False, the value is a single string.
    """

    description: str
    multiple: bool = False


PROCESSED_DATA_KEYS: dict[str, ProcessedDataKey] = {
    "author": ProcessedDataKey("Who processed the data.", multiple=True),
    "contact": ProcessedDataKey("How to reach the authors, e.g. email addresses.", multiple=True),
    "institution": ProcessedDataKey("The institutions the authors work at.", multiple=True),
    "license": ProcessedDataKey("The license the processed data is shared under, e.g. CC-BY-4.0."),
    "citation": ProcessedDataKey("How to cite the processed data.", multiple=True),
    "acknowledgement": ProcessedDataKey("Acknowledgement text to include when the data is used."),
    "comment": ProcessedDataKey("Any further remark about the processed data."),
}
"""The allowed keys of the processed data information, with their schema."""


def _validate(attributes: Mapping[str, object], source: str) -> dict[str, str | list[str]]:
    """Checks the keys and values against `PROCESSED_DATA_KEYS`, collecting every problem."""
    problems: list[str] = []
    normalized: dict[str, str | list[str]] = {}

    for key, value in attributes.items():
        schema = PROCESSED_DATA_KEYS.get(key)

        if schema is None:
            suggestion = difflib.get_close_matches(str(key), PROCESSED_DATA_KEYS, n=1)
            hint = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
            problems.append(f"unknown key '{key}'.{hint}")
        elif schema.multiple:
            items = [value] if isinstance(value, str) else value
            if isinstance(items, (list, tuple)) and all(isinstance(item, str) for item in items):
                normalized[key] = list(cast("Iterable[str]", items))
            else:
                problems.append(f"'{key}' must be a string or a list of strings, got {type(value).__name__}.")
        elif isinstance(value, str):
            normalized[key] = value
        else:
            problems.append(f"'{key}' must be a single string, got {type(value).__name__}.")

    if problems:
        msg = (
            f"Invalid processed data information in {source}: {' '.join(problems)}"
            f" Allowed keys: {', '.join(PROCESSED_DATA_KEYS)}."
        )
        raise ValueError(msg)

    return normalized


def set_processed_data(**attributes: str | list[str]) -> None:
    """Sets information about the processed data, which is written into every file saved afterwards.

    Every call replaces what was set before, and an author file is not looked for afterwards. Calling it
    without arguments clears it.

    Args:
        **attributes (str | list[str]): The attribute names and their values, each a string or a
            list of strings.

    Raises:
        ValueError: If a key is not allowed or a value is neither a string nor a list of strings.
    """
    ep._processed_data = _validate(attributes, "set_processed_data")  # noqa: SLF001


def ensure_author_file_loaded() -> None:
    """Loads the default author file, unless processed data information was already set or loaded.

    Calling `set_processed_data` or `load_author_file` beforehand takes precedence.

    Raises:
        ValueError: If both default files exist, or the file is not valid.
    """
    if ep._processed_data is None:  # noqa: SLF001
        load_author_file()


def get_processed_data() -> dict[str, str | list[str]]:
    """Returns the processed data information that is written into saved files.

    If nothing was set or loaded yet, the default author file is loaded first.

    Returns:
        dict[str, str | list[str]]: A copy of the attributes, empty if there are none.
    """
    ensure_author_file_loaded()
    return dict(ep._processed_data or {})  # noqa: SLF001


def load_author_file(path: Optional[str | Path] = None) -> dict[str, str | list[str]]:
    """Reads the processed data information from an author YAML file and sets it.

    The file is checked completely before anything is set. Without ``path``, ``author.yml`` or
    ``author.yaml`` in the current directory is used.

    Args:
        path (Optional[str | Path], optional): The YAML file. Defaults to None.

    Returns:
        dict[str, str | list[str]]: The attributes that were set, empty if there was no file.

    Raises:
        FileNotFoundError: If an explicitly given file does not exist.
        ValueError: If both default files exist, if the file is not a YAML mapping, or if it has a
            key that is not allowed or a value of the wrong type.
    """
    import yaml  # noqa: PLC0415

    if path is not None:
        file = Path(path).expanduser()
        if not file.is_file():
            msg = f"Author file not found: {file}"
            raise FileNotFoundError(msg)
    else:
        found = [Path(name) for name in ("author.yml", "author.yaml") if Path(name).is_file()]
        if len(found) > 1:
            msg = f"Found both {found[0]} and {found[1]} in the current directory. Remove one of them."
            raise ValueError(msg)
        if not found:
            set_processed_data()
            return {}
        file = found[0]

    try:
        content = yaml.safe_load(file.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        msg = f"Could not parse the author file {file}: {error}"
        raise ValueError(msg) from error

    if content is None:
        content = {}
    if not isinstance(content, dict):
        msg = f"The author file {file} must hold key: value pairs, got {type(content).__name__}."
        raise ValueError(msg)  # noqa: TRY004

    # validate empty key
    attributes = _validate({str(key): value for key, value in content.items() if value is not None}, str(file))
    ep._processed_data = attributes  # noqa: SLF001

    return dict(attributes)
