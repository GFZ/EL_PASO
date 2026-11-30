# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

r"""The ``el-paso inspect`` command: show what a data file contains, without writing code.

It prints the file-level attributes of a CDF, HDF5, netCDF or ASCII file, and its variables with
their dtype, shape, units, fill value, time dependence, dependencies and description.

    el-paso inspect rbspa_rel04_ect-mageis-L3_20170101_v9.1.0.cdf
    el-paso inspect omni.txt --sep '\s+' --skiprows 3 --no-header
    el-paso inspect https://data.elfin.ucla.edu/ela/l2/epd/fast/electron/2022/ela_l2_epdef_20220101_v01.cdf
"""

from __future__ import annotations

import json
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated, Any

import typer

from el_paso.cli._download import authentication_from_env, download_file, is_url

_ASCII_SUFFIXES = (".txt", ".asc", ".ascii", ".csv", ".tab", ".dat")
_TIME_NAME = re.compile(r"time|epoch", re.IGNORECASE)
_HEADER_LINES_SHOWN = 12
_VALUE_CHARS = 160


@dataclass
class FileVariable:
    """One variable (or column) of a file, as shown in a row of the ``el-paso inspect`` table.

    Attributes:
        name: The name, or the column index for an ASCII file read without header.
        dtype: The data type, as the file's own library spells it.
        shape: The shape, including the record (time) axis; ``-1`` for an unknown length.
        units: The units attribute.
        fill: The fill value.
        depends: The variables or dimensions it depends on.
        time_dep: ``yes`` or ``no``, with `` (guess)`` if not stated by the file, or ``?``.
        description: A one-line description, or why the built-in extractor cannot read it.
    """

    name: str | int
    dtype: str
    shape: tuple[int, ...]
    units: str = ""
    fill: str = ""
    depends: str = ""
    time_dep: str = "?"
    description: str = ""


def _text(value: Any) -> str:  # noqa: ANN401
    """Spell an attribute value on one line: arrays and multi-entry values joined, floats at float32 precision."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return " ".join(_text(item) for item in value)
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    if isinstance(value, float):
        return f"{value:.7g}"
    return " ".join(str(value).split())


def _first(attrs: dict[str, Any], *keys: str) -> str:
    """The first of `keys` present in `attrs`, as text."""
    return next((_text(attrs[key]) for key in keys if key in attrs), "")


def _read_cdf(path: Path) -> tuple[dict[str, Any], list[FileVariable]]:
    import cdflib  # noqa: PLC0415

    cdf = cdflib.CDF(str(path))
    variables = []
    for name in cdf.cdf_info().zVariables:
        inq, attrs = cdf.varinq(name), cdf.varattsget(name)
        dims = tuple(int(n) for n in inq.Dim_Sizes)
        variables.append(
            FileVariable(
                name,
                inq.Data_Type_Description,
                (int(inq.Last_Rec) + 1, *dims) if inq.Rec_Vary else dims,
                units=_first(attrs, "UNITS"),
                fill=_first(attrs, "FILLVAL"),
                depends=", ".join(_text(attrs[key]) for key in sorted(attrs) if key.startswith("DEPEND_")),
                time_dep="yes" if inq.Rec_Vary else "no",
                description=_first(attrs, "CATDESC", "FIELDNAM"),
            )
        )
    return cdf.globalattsget(), variables


def _read_netcdf(path: Path) -> tuple[dict[str, Any], list[FileVariable]]:
    import netCDF4  # noqa: PLC0415

    with netCDF4.Dataset(path) as file:
        record = next((name for name, dim in file.dimensions.items() if dim.isunlimited()), None)
        variables = []
        for name, var in file.variables.items():
            attrs = {key: var.getncattr(key) for key in var.ncattrs()}
            dims = var.dimensions
            if record is not None:  # the file states its time axis
                time_dep = "yes" if dims[:1] == (record,) else "no"
            else:
                time_dep = "yes (guess)" if dims and _TIME_NAME.fullmatch(dims[0]) else "no (guess)"
            variables.append(
                FileVariable(
                    name,
                    str(var.dtype),
                    var.shape,
                    units=_first(attrs, "units"),
                    fill=_first(attrs, "_FillValue"),
                    depends=", ".join(dims),
                    time_dep=time_dep,
                    description=_first(attrs, "long_name", "description", "standard_name"),
                )
            )
        variables += [FileVariable(g, "group", (), description="group: needs a custom extractor") for g in file.groups]
        return {key: file.getncattr(key) for key in file.ncattrs()}, variables


def _read_h5(path: Path) -> tuple[dict[str, Any], list[FileVariable]]:
    import h5py  # noqa: PLC0415

    with h5py.File(path, "r") as file:
        # HDF5 has no record axis: a dataset is guessed time dependent if it is as long as the time variable
        times = [
            e.shape[0] for n, e in file.items() if isinstance(e, h5py.Dataset) and e.ndim == 1 and _TIME_NAME.search(n)
        ]
        variables = []
        for name, entry in file.items():
            if isinstance(entry, h5py.Group):
                variables.append(FileVariable(name, "group", (), description="group: needs a custom extractor"))
            elif isinstance(entry, h5py.Dataset):
                attrs = dict(entry.attrs)
                guess = "?" if not times or not entry.shape else ("yes" if entry.shape[0] == times[0] else "no")
                variables.append(
                    FileVariable(
                        name,
                        str(entry.dtype),
                        entry.shape,
                        units=_first(attrs, "units", "Units", "UNITS", "unit"),
                        fill=_first(attrs, "_FillValue", "FILLVAL", "fill_value"),
                        time_dep=guess if guess == "?" else f"{guess} (guess)",
                        description=_first(attrs, "long_name", "description", "Description", "CATDESC"),
                    )
                )
        return dict(file.attrs), variables


def _read_lanl(path: Path, header: dict[str, Any]) -> list[FileVariable]:
    """Variables of a LANL-style ASCII file, from its ``#`` JSON header (``START_COLUMN``, ``DIMENSION``)."""
    with path.open(encoding="utf-8", errors="replace") as file:
        rows = [line.split() for line in file if line.strip() and not line.startswith("#")]
    first = rows[0] if rows else []
    variables = []
    for name, entry in header.items():
        if not isinstance(entry, dict):
            continue
        if "START_COLUMN" in entry:
            start, dimension = int(entry["START_COLUMN"]), int(entry.get("DIMENSION", [1])[0])
            token = first[start] if start < len(first) else ""
            try:
                float(token)
                dtype = "float64"
            except ValueError:
                dtype = "str"
            shape, time_dep = ((len(rows),) if dimension == 1 else (len(rows), dimension)), "yes"
        elif "VALUES" in entry:  # a fixed grid, e.g. energies
            dtype, shape, time_dep = "float64", (len(entry["VALUES"]),), "no"
        else:
            continue
        variables.append(
            FileVariable(
                name,
                dtype,
                shape,
                units=_first(entry, "UNITS"),
                fill=_first(entry, "FILL_VALUE"),
                depends=_first(entry, "DEPEND_1"),
                time_dep=time_dep,
                description=_first(entry, "DESCRIPTION", "TITLE"),
            )
        )
    return variables


def _skiprows_hint(path: Path, sep: str | None) -> str:
    """Suggest the ``--sep``/``--skiprows`` that would read the table after a free-text preamble."""
    with path.open(encoding="utf-8", errors="replace") as file:
        lines = [line.strip() for _, line in zip(range(200), file, strict=False)]
    for candidate in [sep] if sep else [",", "\t", ";", r"\s+"]:
        pattern = candidate if len(candidate) > 1 else re.escape(candidate)
        counts = [len(re.split(pattern, line)) if line else 0 for line in lines]
        for start in range(len(counts)):
            run = counts[start : start + 10]
            # the table starts where a run of lines all split into the same number of fields
            if len(run) >= 3 and run[0] >= 2 and len(set(run)) == 1:
                flags = ([] if candidate == "," else [f"--sep '{candidate}'"]) + (
                    [f"--skiprows {start}"] if start else []
                )
                return f" The table seems to start at line {start + 1}; try {' '.join(flags)}."
    return (
        " If it starts with lines of free text, skip them with --skiprows N;"
        " for columns separated by spaces pass --sep '\\s+'."
    )


def _read_ascii(
    path: Path, sep: str | None, skiprows: int, *, header: bool
) -> tuple[dict[str | None, Any], list[FileVariable]]:
    import pandas as pd  # noqa: PLC0415

    # the header is the lines skipped with --skiprows, or else the "#" comment block at the top
    with path.open(encoding="utf-8", errors="replace") as file:
        top = [line.rstrip("\n") for _, line in zip(range(skiprows or 5000), file, strict=False)]
    commented = not skiprows
    if commented:  # the "#" block is skipped when reading the table too
        skiprows = next((i for i, line in enumerate(top) if not line.startswith("#")), len(top))
        top = [line[1:] for line in top[:skiprows]]
    lines = top[:skiprows]

    attributes: dict[str | None, Any] = {}
    text = "\n".join(lines).strip()
    if commented and text.startswith("{"):  # a LANL-style JSON header, ended by "} end JSON"
        try:
            json_header, _ = json.JSONDecoder().raw_decode(text)
        except ValueError:
            json_header = None
        if isinstance(json_header, dict):
            attributes = {key: value for key, value in json_header.items() if not isinstance(value, dict)}
            variables = _read_lanl(path, json_header)
            if variables:
                return attributes, variables
    if not attributes and (shown := [line.strip() for line in lines if line.strip()]):
        more = len(shown) - _HEADER_LINES_SHOWN
        attributes[None] = "\n".join(shown[:_HEADER_LINES_SHOWN] + ([f"... ({more} more lines)"] if more > 0 else []))

    try:
        preview = pd.read_csv(path, nrows=50, sep=sep or ",", skiprows=skiprows, header=0 if header else None)
    except pd.errors.ParserError as exc:
        msg = f"Could not read '{path.name}' as a table ({str(exc).strip()})." + _skiprows_hint(path, sep)
        raise ValueError(msg) from exc
    columns = enumerate(preview.columns)
    return attributes, [
        FileVariable(str(c) if header else i, str(preview[c].dtype), (-1,), time_dep="yes") for i, c in columns
    ]


def inspect_file(
    path: Path, sep: str | None = None, skiprows: int = 0, *, header: bool = True
) -> tuple[dict[str | None, str], list[FileVariable]]:
    """Read a file's attributes and variables, choosing the reader by its suffix.

    Args:
        path (Path): The file.
        sep (str | None): ASCII only: the column separator, as `pandas.read_csv`'s ``sep``. Defaults to ``,``.
        skiprows (int): ASCII only: the lines to skip at the top.
        header (bool): ASCII only: whether the table has a header row.

    Returns:
        tuple[dict[str | None, str], list[FileVariable]]: The non-empty file-level attributes as text, in
            file order (a plain-text ASCII header under the key ``None``), and the variables.

    Raises:
        ValueError: If the suffix has no reader, or an ASCII file cannot be parsed.
    """
    suffix = path.suffix.lower()
    if suffix in _ASCII_SUFFIXES:
        attributes, variables = _read_ascii(path, sep, skiprows, header=header)
    elif reader := {".cdf": _read_cdf, ".nc": _read_netcdf, ".h5": _read_h5}.get(suffix):
        attributes, variables = reader(path)
    else:
        msg = f"Cannot inspect '{path.suffix}' files. Supported suffixes: .cdf, .h5, .nc, {', '.join(_ASCII_SUFFIXES)}."
        raise ValueError(msg)
    texts = {name: value if name is None else _text(value) for name, value in attributes.items()}
    return {name: value for name, value in texts.items() if value}, variables


def default_download_dir(url: str) -> Path:
    """Where a URL's file is kept: ``~/.elpaso/inspect/<host>/<URL directory>``, so equal names never collide."""
    parsed = urllib.parse.urlparse(url)
    # "." and ".." are dropped so the directory cannot end up outside ~/.elpaso/inspect
    parts = [part for part in PurePosixPath(parsed.path).parent.parts if part not in ("/", ".", "..")]
    return Path.home() / ".elpaso" / "inspect" / (parsed.hostname or "unknown-host") / Path(*parts)


def _print(path: Path, attributes: dict[str | None, str], metadata: bool, variables: list[FileVariable]) -> None:  # noqa: FBT001
    """Print the attributes as a panel, then the variables as a table."""
    from rich.console import Console  # noqa: PLC0415
    from rich.panel import Panel  # noqa: PLC0415
    from rich.table import Table  # noqa: PLC0415

    console = Console()
    if attributes and metadata:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan", no_wrap=True)
        grid.add_column(overflow="fold")
        for name, text in attributes.items():
            short = text if name is None or len(text) <= _VALUE_CHARS else text[: _VALUE_CHARS - 1].rstrip() + "…"
            grid.add_row(name or "Header", short)
        console.print(Panel(grid, title="File metadata", title_align="left", expand=False))

    table = Table(title=path.name)
    table.add_column("Name", style="bold cyan", no_wrap=True)
    for column in ("Dtype", "Shape", "Units", "Fill", "Time dep.", "Depends on", "Description"):
        table.add_column(column)
    for v in variables:
        shape = str(v.shape).replace("-1", "?")
        table.add_row(str(v.name), v.dtype, shape, v.units, v.fill, v.time_dep, v.depends, v.description)
    console.print(table)


def inspect(
    path: Annotated[
        str,
        typer.Argument(
            help="The local file to inspect, or an http(s):// or ftp:// URL of one, which is downloaded first.",
            metavar="FILE_OR_URL",
        ),
    ],
    sep: Annotated[
        str | None, typer.Option("--sep", help="ASCII files only: the column separator, as pandas.read_csv's 'sep'.")
    ] = None,
    skiprows: Annotated[int, typer.Option("--skiprows", help="ASCII files only: lines to skip at the top.")] = 0,
    no_header: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--no-header", help="ASCII files only: the file has no header row, address columns by index."),
    ] = False,
    auth_env: Annotated[
        str | None,
        typer.Option(
            "--auth-env",
            help="URLs only: the names of the environment variables holding the username and password, "
            "as USER_VARIABLE:PASSWORD_VARIABLE (e.g. ERG_USER:ERG_PASSWORD, or CLIENT_ID:CLIENT_SECRET for ESA).",
        ),
    ] = None,
    download_dir: Annotated[
        Path | None,
        typer.Option(
            "--download-dir",
            file_okay=False,
            help="URLs only: the directory to download the file into. Defaults to "
            "~/.elpaso/inspect/<host>/<path of the URL>. A file already there is reused, not downloaded again.",
        ),
    ] = None,
    metadata: Annotated[bool, typer.Option("--metadata", help="Show the file's metadata.")] = False,  # noqa: FBT002
) -> None:
    """Show the variables of a data file with their units, shapes and metadata."""
    local_path = Path(path)
    if not is_url(path) and not local_path.is_file():
        msg = f"File '{path}' does not exist."
        raise typer.BadParameter(msg, param_hint="'FILE_OR_URL'")
    try:
        if is_url(path):
            target_dir = download_dir or default_download_dir(path)
            local_path = download_file(path, target_dir, authentication_info=authentication_from_env(auth_env))
        attributes, variables = inspect_file(local_path, sep, skiprows, header=not no_header)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="'FILE_OR_URL'") from exc
    _print(local_path, attributes, metadata, variables)
