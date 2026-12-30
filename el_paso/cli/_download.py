# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

"""Fetch one remote file onto disk for the command line, using the download methods of :func:`el_paso.download`."""

from __future__ import annotations

import os
import re
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Literal

_ESA_SWE_CONTENT_HOST = "sso-csr-ucl-ac-be.content.swe.s2p.esa.int"
_ESA_SWE_HAPI_HOST = "swe.ssa.esa.int"


class DownloadFileError(ValueError):
    """Raised when a remote file could not be fetched."""


def is_url(text: str) -> bool:
    """Whether `text` is a URL that :func:`download_file` can fetch (``http``, ``https``, ``ftp`` or ``ftps``)."""
    return urllib.parse.urlparse(text).scheme in ("http", "https", "ftp", "ftps")


def detect_download_method(url: str) -> Literal["request", "ftp", "ftps", "esa_swe"]:
    """Choose the :func:`el_paso.download` method for a URL: ``ftp(s)://``, ESA SWE hosts, or other ``http(s)://``.

    Raises:
        DownloadFileError: If the URL scheme is not ``http``, ``https``, ``ftp`` or ``ftps``.
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme in ("ftp", "ftps"):
        return parsed.scheme
    if parsed.scheme in ("http", "https"):
        return "esa_swe" if parsed.hostname in (_ESA_SWE_CONTENT_HOST, _ESA_SWE_HAPI_HOST) else "request"
    msg = f"Cannot download '{url}': only http, https, ftp and ftps URLs are supported."
    raise DownloadFileError(msg)


def authentication_from_env(spec: str | None) -> tuple[str, str]:
    """Read a username and password from the environment variables named in ``"USER_VARIABLE:PASSWORD_VARIABLE"``.

    Only the names travel on the command line, so the credentials never end up in the shell history.

    Raises:
        DownloadFileError: If `spec` is malformed or a named variable is not set.
    """
    if spec is None:
        return ("", "")
    user_variable, _, password_variable = spec.partition(":")
    if not user_variable or not password_variable:
        msg = f"Expected 'USER_VARIABLE:PASSWORD_VARIABLE', got '{spec}'."
        raise DownloadFileError(msg)
    if missing := [name for name in (user_variable, password_variable) if not os.environ.get(name)]:
        msg = f"Environment variable(s) not set: {', '.join(missing)}."
        raise DownloadFileError(msg)
    return (os.environ[user_variable], os.environ[password_variable])


def download_file(url: str, target_dir: str | Path, *, authentication_info: tuple[str, str] = ("", "")) -> Path:
    """Download the single file at `url` into `target_dir` with :func:`el_paso.download`, or reuse it if already there.

    For ``request`` the parent directory's listing page must mention the file name, since that is how
    :func:`el_paso.download` finds files. For ``ftp`` and ``esa_swe`` a ``.gz`` file is decompressed.

    Returns:
        Path: The downloaded file.

    Raises:
        DownloadFileError: If the URL cannot be handled, downloads are disabled, or no file arrived.
    """
    from el_paso.download import download  # noqa: PLC0415
    from el_paso.utils import env_flag_enabled, fill_str_template_with_time  # noqa: PLC0415

    method = detect_download_method(url)
    parsed = urllib.parse.urlparse(url)
    name = "" if parsed.path.endswith("/") else PurePosixPath(parsed.path).name
    if not name:
        msg = f"Cannot download '{url}': the URL does not end in a file name."
        raise DownloadFileError(msg)

    target_dir = Path(target_dir)
    now = datetime.now(timezone.utc)
    # ep.download fills time placeholders (YYYY, MM, DD, ...) in the URL and save path
    if any(fill_str_template_with_time(text, now) != text for text in (url, str(target_dir))):
        msg = f"Cannot download into '{target_dir}' from '{url}': it contains a time placeholder (YYYY, MM, ...)."
        raise DownloadFileError(msg)

    directory_url = urllib.parse.urlunparse(
        parsed._replace(path=PurePosixPath(parsed.path).parent.as_posix(), query="", fragment="")
    )
    saved_name, rename = name.removesuffix(".gz"), None
    match method:
        case "request":
            if parsed.query:
                msg = f"Cannot download '{url}': a URL with a query string needs the file's directory listing page."
                raise DownloadFileError(msg)
            download_url, file_name_stem, saved_name = directory_url, re.escape(name), name
        case "ftps":
            download_url, file_name_stem, saved_name = directory_url, re.escape(name), name
        case "ftp":
            download_url, file_name_stem = directory_url, name
        case "esa_swe":
            if parsed.hostname == _ESA_SWE_HAPI_HOST:
                msg = f"Cannot download '{url}': the ESA HAPI server serves time ranges, not files. Use ep.download."
                raise DownloadFileError(msg)
            if not all(authentication_info):
                msg = f"Cannot download '{url}': the ESA Space Weather Service needs a client ID and secret."
                raise DownloadFileError(msg)
            download_url, file_name_stem, rename = url, name, saved_name

    target = target_dir / saved_name
    if target.is_file():
        return target
    if env_flag_enabled("EL_PASO_SKIP_DOWNLOAD"):
        msg = f"Cannot download '{url}': downloads are disabled (EL_PASO_SKIP_DOWNLOAD)."
        raise DownloadFileError(msg)

    download(
        now,
        now,
        target_dir,
        "single_file",
        download_url,
        file_name_stem,
        method=method,
        authentication_info=authentication_info,
        rename_file_name_stem=rename,
        max_threads=1,
        retries=2,
    )

    if not target.is_file():  # ep.download logs failures instead of raising them
        msg = f"Could not download '{url}' (method '{method}'), see the warnings above."
        raise DownloadFileError(msg)
    return target
