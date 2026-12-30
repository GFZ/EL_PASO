# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import ftplib
import gzip
import io
import json
import logging
import os
import re
import shutil
import ssl
import sys
import time
import typing
import urllib.parse
from datetime import datetime, timedelta
from functools import cache, partial
from pathlib import Path, PurePosixPath
from typing import Literal, TypeVar

import requests
import requests.certs
from requests.auth import HTTPDigestAuth
from richpool import JoblibPool

import el_paso as ep
from el_paso.processed_data import ensure_author_file_loaded
from el_paso.utils import (
    enforce_utc_timezone,
    env_flag_enabled,
    fill_str_template_with_time,
    get_file_by_version,
    timed_function,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from el_paso.typing import FileCadence

ERROR_NOT_FOUND = 404
ERROR_TOO_MANY_REQUESTS = 429
TRANSIENT_HTTP_STATUS_CODES = frozenset({ERROR_TOO_MANY_REQUESTS, 500, 502, 503, 504})

# A server that does not even accept a connection within the connect timeout is treated as unresponsive and fails fast
# while a server that connected but streams slowly gets the longer read timeout.
CONNECT_TIMEOUT, READ_TIMEOUT = 30.0, 30.0
REQUEST_TIMEOUT = (CONNECT_TIMEOUT, READ_TIMEOUT)
MAX_RETRY_AFTER_SECONDS = 30.0

logger = logging.getLogger(__name__)

T = TypeVar("T")


class TransientDownloadError(Exception):
    """A download failed for a reason that may go away on its own (network hiccup, rate limit, server overload)."""


def _is_transient_request_error(exc: requests.exceptions.RequestException) -> bool:
    if isinstance(exc, requests.exceptions.HTTPError):
        return exc.response is not None and exc.response.status_code in TRANSIENT_HTTP_STATUS_CODES

    return isinstance(
        exc,
        (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ),
    )


def _retry_after_seconds(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    if response is None or response.status_code != ERROR_TOO_MANY_REQUESTS:
        return None
    try:
        return min(float(response.headers.get("Retry-After", "")), MAX_RETRY_AFTER_SECONDS)
    except (TypeError, ValueError):
        return None


def _with_retry(func: Callable[[], T], *, retries: int, delay: float) -> T:
    """Call `func`, retrying up to `retries` times, waiting `delay` seconds, if it raises `TransientDownloadError`.

    The last `TransientDownloadError` is re-raised if all attempts fail. A `Retry-After` header of a 429
    response (set on the `__cause__` of the error) lengthens the wait.
    """
    attempt = 0
    while True:
        try:
            return func()
        except TransientDownloadError as exc:
            if attempt >= retries:
                raise
            attempt += 1
            wait = max(delay, _retry_after_seconds(exc.__cause__) or 0.0) if exc.__cause__ else delay
            logger.info(f"Transient download error ({exc}), retrying in {wait:.1f}s (attempt {attempt}/{retries}).")
            time.sleep(wait)


def _download_single_step(
    curr_time: datetime,
    next_time: datetime,
    save_path: Path,
    method: str,
    download_url: str,
    file_name_stem: str,
    authentication_info: tuple[str, str],
    rename_file_name_stem: str | None,
    *,
    skip_existing: bool,
    sort_raw_files_by_time: bool,
    retries: int,
    retry_delay: float,
    ftps_connection: _FtpsConnection | None = None,
) -> None:
    """Worker function to handle a single time chunk download.

    Raises:
        TransientDownloadError: If the download failed for a transient reason even after retrying.
    """
    match method:
        case "request":
            _requests_download(
                curr_time,
                save_path,
                download_url,
                file_name_stem,
                authentication_info,
                rename_file_name_stem,
                skip_existing=skip_existing,
                sort_raw_files_by_time=sort_raw_files_by_time,
                retries=retries,
                retry_delay=retry_delay,
            )
        case "ftp":
            _ftp_download(
                curr_time,
                save_path,
                download_url,
                file_name_stem,
                authentication_info,
                rename_file_name_stem,
                skip_existing=skip_existing,
                sort_raw_files_by_time=sort_raw_files_by_time,
                retries=retries,
                retry_delay=retry_delay,
            )
        case "ftps":
            if ftps_connection is None:
                msg = "Method 'ftps' needs an FTPS connection"
                raise ValueError(msg)
            _ftps_download(
                ftps_connection,
                curr_time,
                save_path,
                download_url,
                file_name_stem,
                rename_file_name_stem,
                skip_existing=skip_existing,
                sort_raw_files_by_time=sort_raw_files_by_time,
                retries=retries,
                retry_delay=retry_delay,
            )
        case "esa_swe":
            _esa_swe_download(
                authentication_info,
                download_url,
                start_time=curr_time,
                end_time=next_time,
                save_path=save_path,
                rename_file_name_stem=rename_file_name_stem,
                skip_existing=skip_existing,
                retries=retries,
                retry_delay=retry_delay,
            )


def _download_single_step_safe(task: tuple[datetime, datetime], **kwargs: object) -> tuple[datetime, datetime] | None:
    """Wraps `_download_single_step` so one failed task logs and doesn't abort the rest of the batch.

    Returns:
        The task if it failed for a transient reason (so it can be tried again later), otherwise None.
    """
    curr_time, next_time = task
    try:
        _download_single_step(curr_time=curr_time, next_time=next_time, **kwargs)  # ty:ignore[invalid-argument-type]
    except TransientDownloadError as exc:
        logger.warning(f"Download for date {curr_time} failed, will try again later: {exc}")
        return task
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Download for date {curr_time} generated an exception: {exc}")
    return None


@timed_function()
def download(
    start_time: datetime,
    end_time: datetime,
    save_path: str | Path,
    file_cadence: FileCadence,
    download_url: str,
    file_name_stem: str,
    method: Literal["request", "ftp", "ftps", "esa_swe"] = "request",
    authentication_info: tuple[str, str] = ("", ""),
    rename_file_name_stem: str | None = None,
    *,
    sort_raw_files_by_time: bool = False,
    skip_existing: bool = True,
    max_threads: int = 4,
    retries: int = 1,
    retry_delay: float = 1.0,
) -> None:
    """Download satellite data files within a specified time range and cadence.

    Examples can be found in the 'examples' and 'tutorials' folder.

    If a server drops HTTPS connections but also serves the same directories over FTPS, add its host name to
    `ep.ftps_hosts` or the comma-separated environment variable `EL_PASO_FTPS_HOSTS` to download its "request"
    URLs with the "ftps" method instead.

    Args:
        start_time (datetime): The start of the time range for downloading files. Must be timezone-aware (UTC).
        end_time (datetime): The end of the time range for downloading files. Must be timezone-aware (UTC).
        save_path (str | Path): Directory path where downloaded files will be saved.
        file_cadence (FileCadence): Frequency of file downloads.
            - "daily": Download files for each day in the range.
            - "monthly": Download files for each month in the range.
            - "single_file": Download a single file.
            - A callable taking the current time and returning the next file boundary
              time, for cadences that don't fit a fixed interval (e.g. irregular
              weekly files).
        download_url (str): Base URL for downloading files.
        file_name_stem (str): Stem for the file name to be downloaded.
        method (Literal["request", "ftp", "ftps", "esa_swe"], optional): Download method to use. "request" uses the
                                                       Python requests library,
                                                       "ftp" uses Python's ftplib against an FTP server (the host is
                                                       parsed out of `download_url`, and `file_name_stem` is the
                                                       exact remote file name to download),
                                                       "ftps" uses FTP over TLS
                                                       (`download_url` starts with "ftps://", and
                                                       `file_name_stem` is a regular expression as for
                                                       "request"; files are downloaded one at a time over a
                                                       single connection), and
                                                       "esa_swe" uses the ESA Space Weather Service API (requires
                                                       `authentication_info` and `rename_file_name_stem`).
                                                       Defaults to "request".
        authentication_info (tuple[str, str], optional): Tuple of (username, password) for authentication.
                                                           For "ftp" and "ftps", an empty username falls back to
                                                           anonymous login. Defaults to ("", "").
        rename_file_name_stem (str | None, optional): If provided, rename the downloaded file to this stem.
                                                      Defaults to None.
        skip_existing (bool, optional): If True, skip downloading files that already exist. Defaults to True.
        sort_raw_files_by_time (bool, optional):
                If True, creates subdirectories for each year and month (e.g., 'YYYY/MM/').
                This helps organize a large number of downloaded files. Defaults to False.
        max_threads (int, optional): Maximum number of threads used for downloading. Ignored for "ftps", which
                always downloads one file at a time. Defaults to 4.
        retries (int, optional): How many times a single file is retried right away after a transient error
                (connection error, timeout, HTTP 429 or 5xx). Files that still fail are tried once more after all
                other files are done. Defaults to 1.
        retry_delay (float, optional): Seconds to wait before a retry. A `Retry-After` header of the server
                (capped at 30 s) takes precedence if longer. Defaults to 1.0.

    Raises:
        NotImplementedError: If "monthly" cadence or an unsupported cadence is specified.
        ValueError: If `method` is not supported.
    """
    ensure_author_file_loaded()

    if ep.skip_download or env_flag_enabled("EL_PASO_SKIP_DOWNLOAD"):
        logger.info("Skipping ep.download!")
        return

    if method not in ("request", "ftp", "ftps", "esa_swe"):
        msg = f"Unsupported download method '{method}'. Must be one of 'request', 'ftp', 'ftps', 'esa_swe'."
        raise ValueError(msg)

    parsed_url = urllib.parse.urlparse(download_url)
    if method == "request" and parsed_url.hostname in _get_ftps_hosts():
        method = "ftps"
        download_url = f"ftps://{parsed_url.hostname}{parsed_url.path}"
        logger.info(f"Using FTPS instead of HTTPS for {parsed_url.hostname}")

    start_time = enforce_utc_timezone(start_time)
    end_time = enforce_utc_timezone(end_time)

    save_path = Path(save_path)

    curr_time = start_time

    # start at midnight, so the end day or month is not skipped when start_time lies later in its day than end_time
    if file_cadence == "daily":
        curr_time = curr_time.replace(hour=0, minute=0, second=0, microsecond=0)
    elif file_cadence == "monthly":
        curr_time = curr_time.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    tasks = []

    while curr_time <= end_time:
        next_time = _get_next_time(curr_time, file_cadence)

        if next_time is None:
            # single file covering the whole range
            tasks.append((curr_time, end_time))
            break

        tasks.append((curr_time, next_time))
        curr_time = next_time

    ftps_connection = None
    if method == "ftps":
        ftps_connection = _FtpsConnection(download_url, authentication_info)
        max_threads = 1  # all tasks share one connection, which transfers one file at a time

    if len(tasks) > 1:
        logger.info(f"Starting parallel download with {max_threads} threads for {len(tasks)} files...")

    def make_worker(task_retries: int) -> Callable[[tuple[datetime, datetime]], tuple[datetime, datetime] | None]:
        return partial(
            _download_single_step_safe,
            save_path=save_path,
            method=method,
            download_url=download_url,
            file_name_stem=file_name_stem,
            authentication_info=authentication_info,
            rename_file_name_stem=rename_file_name_stem,
            skip_existing=skip_existing,
            sort_raw_files_by_time=sort_raw_files_by_time,
            retries=task_retries,
            retry_delay=retry_delay,
            ftps_connection=ftps_connection,
        )

    with (
        ftps_connection or contextlib.nullcontext(),
        JoblibPool(processes=max_threads, backend="threading") as pool,
    ):
        results = pool.map(make_worker(retries), tasks, desc="Downloading")
        failed_tasks = [task for task in results if task is not None]

        if failed_tasks:
            logger.info(f"{len(failed_tasks)} of {len(tasks)} files failed, trying them again once...")
            time.sleep(retry_delay)
            results = pool.map(make_worker(0), failed_tasks, desc="Retrying failed downloads")
            failed_tasks = [task for task in results if task is not None]

    if failed_tasks:
        failed_dates = ", ".join(task[0].strftime("%Y-%m-%d %H:%M") for task in failed_tasks)
        logger.warning(f"{len(failed_tasks)} of {len(tasks)} files could not be downloaded: {failed_dates}")


def _get_ftps_hosts() -> set[str]:
    """Return the hosts from `ep.ftps_hosts` and `EL_PASO_FTPS_HOSTS`, in lower case like `ParseResult.hostname`."""
    hosts = [*ep.ftps_hosts, *os.environ.get("EL_PASO_FTPS_HOSTS", "").split(",")]
    return {host.strip().lower() for host in hosts if host.strip()}


def exit_if_download_only() -> None:
    """Exit the program if requested to stop once all downloads are completed.

    Recipes usually call `ep.download` several times (e.g. once per data product), so
    `ep.download` itself never exits. It does nothing unless `ep.exit_after_download` or the environment
    variable `EL_PASO_EXIT_AFTER_DOWNLOAD` is set, and never exits if downloading is skipped.

    Raises:
        SystemExit: With exit code 0, if exiting after the download has been requested.
    """
    if ep.skip_download or env_flag_enabled("EL_PASO_SKIP_DOWNLOAD"):
        logger.info("Skipping download!")
        return

    if ep.exit_after_download or env_flag_enabled("EL_PASO_EXIT_AFTER_DOWNLOAD"):
        logger.info("Exiting after ep.download is completed!")
        sys.exit(0)


def _get_next_time(curr_time: datetime, file_cadence: FileCadence) -> datetime | None:
    if callable(file_cadence):
        return file_cadence(curr_time)

    match file_cadence:
        case "daily":
            curr_time += timedelta(days=1)
            return curr_time

        case "monthly":
            if curr_time.month == 12:
                return curr_time.replace(year=curr_time.year + 1, month=1, day=1)
            return curr_time.replace(month=curr_time.month + 1, day=1)

        case "single_file":
            return None

        case _:
            msg = "File cadence must be 'single_file', 'daily', 'monthly', or a callable"
            raise NotImplementedError(msg)


def _requests_download(
    current_time: datetime,
    save_path: Path,
    download_url: str,
    file_name_stem: str,
    authentication_info: tuple[str, str],
    rename_file_name_stem: str | None,
    *,
    skip_existing: bool,
    sort_raw_files_by_time: bool,
    retries: int,
    retry_delay: float,
) -> None:
    """Download a file using the requests library, retrying on transient errors."""
    if sort_raw_files_by_time:
        parent_folders = fill_str_template_with_time("YYYY/MM/", current_time)
        save_path = save_path / parent_folders

    save_path = Path(fill_str_template_with_time(str(save_path), current_time))
    save_path.mkdir(exist_ok=True, parents=True)

    url = fill_str_template_with_time(download_url, current_time)
    file_name_stem = fill_str_template_with_time(file_name_stem, current_time)

    _with_retry(
        partial(
            _requests_download_attempt,
            current_time,
            save_path,
            url,
            file_name_stem,
            authentication_info,
            rename_file_name_stem,
            skip_existing=skip_existing,
        ),
        retries=retries,
        delay=retry_delay,
    )


def _requests_download_attempt(
    current_time: datetime,
    save_path: Path,
    url: str,
    file_name_stem: str,
    authentication_info: tuple[str, str],
    rename_file_name_stem: str | None,
    *,
    skip_existing: bool,
) -> None:
    """Single attempt of a requests download. Raises `TransientDownloadError` if worth retrying."""
    try:
        response_of_content = _get_page_content(url, authentication_info)

        if response_of_content is None:
            return

        found_files = typing.cast(
            "list[str]", re.findall(rf"{file_name_stem}", response_of_content.text, flags=re.IGNORECASE)
        )
        latest_file_name = get_file_by_version(found_files, version="latest")

        if latest_file_name is None:
            msg = f"No file found matching the pattern {file_name_stem} in the response from {url}"
            logger.warning(msg)
            return

        if rename_file_name_stem is None:
            save_file_name = latest_file_name
        else:
            save_file_name = fill_str_template_with_time(rename_file_name_stem, current_time)

        if skip_existing and (save_path / save_file_name).exists():
            logger.info(f"File already exists, skipping download: {save_path / save_file_name}")
            return

        response = requests.get(
            f"{url}/{latest_file_name}",
            stream=True,
            timeout=REQUEST_TIMEOUT,
            auth=HTTPDigestAuth(*authentication_info),
        )

        if response.status_code == ERROR_NOT_FOUND:
            msg = f"File not found on server: {url}"
            logger.warning(msg)
            return

        response.raise_for_status()

        _write_response_atomically(response, save_path / save_file_name)

        logger.info(f"Downloaded successfully: {save_path / save_file_name}")

    except requests.exceptions.RequestException as e:
        if _is_transient_request_error(e):
            msg = f"Error downloading file from {url}: {e}"
            raise TransientDownloadError(msg) from e
        logger.warning(f"Error downloading file from {url}: {e}")


def _write_response_atomically(response: requests.Response, target: Path) -> None:
    """Stream `response` to a temporary file next to `target`, so an interrupted download leaves no partial file."""
    tmp_target = target.with_name(target.name + ".part")
    try:
        with tmp_target.open("wb") as file:
            for chunk in response.iter_content(chunk_size=8192):
                file.write(chunk)
        tmp_target.replace(target)
    finally:
        tmp_target.unlink(missing_ok=True)


@cache
def _get_page_content(url: str, authentication_info: tuple[str, str]) -> requests.Response | None:
    response_of_content = requests.get(
        url, stream=True, timeout=REQUEST_TIMEOUT, auth=HTTPDigestAuth(*authentication_info)
    )

    if response_of_content.status_code == ERROR_NOT_FOUND:
        msg = f"File not found on server: {url}"
        logger.warning(msg)
        return None

    response_of_content.raise_for_status()

    return response_of_content


def _ftp_connect(
    host: str,
    authentication_info: tuple[str, str],
    *,
    port: int = 21,
    timeout: float = 30.0,
) -> ftplib.FTP:
    if not host:
        msg = "FTP download URL is missing a host"
        raise ValueError(msg)

    user, password = authentication_info
    ftp = ftplib.FTP(timeout=timeout)  # noqa: S321
    ftp.connect(host, port=port)
    if user:
        ftp.login(user, password)
    else:
        ftp.login()
    ftp.set_pasv(True)
    return ftp


def _ftp_download(
    current_time: datetime,
    save_path: Path,
    download_url: str,
    file_name_stem: str,
    authentication_info: tuple[str, str],
    rename_file_name_stem: str | None,
    *,
    skip_existing: bool,
    sort_raw_files_by_time: bool,
    retries: int,
    retry_delay: float,
) -> None:
    """Download a file from an FTP server using ftplib, retrying on transient errors.

    `download_url` must be of the form "ftp://host/remote/dir" (may contain time placeholders).
    `file_name_stem` is the exact remote file name (may contain time placeholders).
    """
    if sort_raw_files_by_time:
        parent_folders = fill_str_template_with_time("YYYY/MM/", current_time)
        save_path = save_path / parent_folders

    save_path = Path(fill_str_template_with_time(str(save_path), current_time))
    save_path.mkdir(exist_ok=True, parents=True)

    url = fill_str_template_with_time(download_url, current_time)
    remote_file_name = fill_str_template_with_time(file_name_stem, current_time)

    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "ftp":
        msg = f"FTP download URL must start with 'ftp://', got: {url}"
        raise ValueError(msg)

    remote_dir = parsed.path or "/"

    is_gzipped = remote_file_name.endswith(".gz")

    if rename_file_name_stem is None:
        save_file_name = remote_file_name[: -len(".gz")] if is_gzipped else remote_file_name
    else:
        save_file_name = fill_str_template_with_time(rename_file_name_stem, current_time)

    if skip_existing and (save_path / save_file_name).exists():
        logger.info(f"File already exists, skipping download: {save_path / save_file_name}")
        return

    _with_retry(
        partial(
            _ftp_download_attempt,
            parsed.hostname or "",
            authentication_info,
            f"{remote_dir.rstrip('/')}/{remote_file_name}",
            save_path / save_file_name,
            is_gzipped=is_gzipped,
        ),
        retries=retries,
        delay=retry_delay,
    )


def _ftp_download_attempt(
    host: str,
    authentication_info: tuple[str, str],
    remote_file_path: str,
    target: Path,
    *,
    is_gzipped: bool,
) -> None:
    """Single attempt of an FTP download. Raises `TransientDownloadError` if worth retrying."""
    try:
        ftp = _ftp_connect(host, authentication_info)
    except OSError as e:
        msg = f"Error connecting to FTP server {host}: {e}"
        raise TransientDownloadError(msg) from e

    tmp_target = target.with_name(target.name + ".part")
    try:
        if is_gzipped:
            buffer = io.BytesIO()
            ftp.retrbinary(f"RETR {remote_file_path}", buffer.write)
            buffer.seek(0)
            with gzip.GzipFile(fileobj=buffer) as decompressed_stream, tmp_target.open("wb") as file:
                shutil.copyfileobj(decompressed_stream, file)
        else:
            with tmp_target.open("wb") as file:
                ftp.retrbinary(f"RETR {remote_file_path}", file.write)

        tmp_target.replace(target)
        logger.info(f"Downloaded successfully: {target}")

    except ftplib.error_perm as e:
        # permanent failure (e.g. 550 file not found), retrying will not help
        logger.warning(f"Error downloading file {remote_file_path} from {host}: {e}")
    except ftplib.all_errors as e:
        msg = f"Error downloading file {remote_file_path} from {host}: {e}"
        raise TransientDownloadError(msg) from e
    finally:
        tmp_target.unlink(missing_ok=True)
        try:
            ftp.quit()
        except ftplib.all_errors:
            ftp.close()


# Listings of the remote directories, by (host, user, directory), so repeated `download` calls list each one only once.
_FTPS_LISTINGS: dict[tuple[str, str, str], list[str]] = {}


class _FtpsConnection:
    """One explicit-TLS FTP connection, opened on first use and reused for all files of a `download` call.

    Not thread-safe: an FTP connection transfers one file at a time.
    """

    def __init__(self, download_url: str, authentication_info: tuple[str, str]) -> None:
        parsed = urllib.parse.urlparse(download_url)
        if parsed.scheme != "ftps" or not parsed.hostname:
            msg = f"FTPS download URL must be of the form 'ftps://host/dir', got: {download_url}"
            raise ValueError(msg)
        self.host = parsed.hostname
        self._port = parsed.port or ftplib.FTP_PORT
        self._authentication_info = authentication_info
        self._ftp: ftplib.FTP_TLS | None = None

    def __enter__(self) -> typing.Self:
        return self

    def __exit__(self, *_args: object) -> None:
        if self._ftp is None:
            return
        try:
            self._ftp.quit()
        except ftplib.all_errors:
            self._ftp.close()
        self._ftp = None

    def reset(self) -> None:
        """Drop the connection after an error, so that the next use opens a new one."""
        if self._ftp is not None:
            self._ftp.close()
            self._ftp = None

    def _connected(self) -> ftplib.FTP_TLS:
        if self._ftp is None:
            # the CA certificates of requests, since Python's default ones are missing on some systems (e.g. macOS)
            context = ssl.create_default_context(cafile=requests.certs.where())
            self._ftp = ftplib.FTP_TLS(timeout=READ_TIMEOUT, context=context)  # noqa: S321
            self._ftp.connect(self.host, port=self._port)
            self._ftp.login(*self._authentication_info)  # an empty user name logs in anonymously
            self._ftp.prot_p()
        return self._ftp

    def list_dir(self, remote_dir: str) -> list[str]:
        """Return the file names in `remote_dir`, which are empty if it does not exist."""
        key = (self.host, self._authentication_info[0], remote_dir)
        if key not in _FTPS_LISTINGS:
            try:
                paths = self._connected().nlst(remote_dir)
            except (ftplib.error_temp, ftplib.error_perm) as e:
                # some servers report a missing directory as a temporary error (450)
                if "no such file" not in str(e).lower():
                    raise
                logger.warning(f"Directory not found on {self.host}: {remote_dir}")
                paths = []
            _FTPS_LISTINGS[key] = [PurePosixPath(path).name for path in paths]
        return _FTPS_LISTINGS[key]

    def retrieve(self, remote_file_path: str, target: Path) -> None:
        """Download to a temporary file next to `target`, so an interrupted download leaves no partial file."""
        tmp_target = target.with_name(target.name + ".part")
        try:
            with tmp_target.open("wb") as file:
                self._connected().retrbinary(f"RETR {remote_file_path}", file.write)
            tmp_target.replace(target)
        finally:
            tmp_target.unlink(missing_ok=True)


def _ftps_download(
    connection: _FtpsConnection,
    current_time: datetime,
    save_path: Path,
    download_url: str,
    file_name_stem: str,
    rename_file_name_stem: str | None,
    *,
    skip_existing: bool,
    sort_raw_files_by_time: bool,
    retries: int,
    retry_delay: float,
) -> None:
    """Download the latest version of a file from an FTPS server, retrying on transient errors."""
    if sort_raw_files_by_time:
        save_path = save_path / fill_str_template_with_time("YYYY/MM/", current_time)

    save_path = Path(fill_str_template_with_time(str(save_path), current_time))
    save_path.mkdir(exist_ok=True, parents=True)

    remote_dir = urllib.parse.urlparse(fill_str_template_with_time(download_url, current_time)).path.rstrip("/") or "/"

    _with_retry(
        partial(
            _ftps_download_attempt,
            connection,
            save_path,
            remote_dir,
            fill_str_template_with_time(file_name_stem, current_time),
            None if rename_file_name_stem is None else fill_str_template_with_time(rename_file_name_stem, current_time),
            skip_existing=skip_existing,
        ),
        retries=retries,
        delay=retry_delay,
    )


def _ftps_download_attempt(
    connection: _FtpsConnection,
    save_path: Path,
    remote_dir: str,
    file_name_stem: str,
    save_file_name: str | None,
    *,
    skip_existing: bool,
) -> None:
    """Single attempt of an FTPS download. Raises `TransientDownloadError` if worth retrying."""
    try:
        found_files = [
            name for name in connection.list_dir(remote_dir) if re.fullmatch(file_name_stem, name, flags=re.IGNORECASE)
        ]
        latest_file_name = get_file_by_version(found_files, version="latest")

        if latest_file_name is None:
            logger.warning(f"No file found matching the pattern {file_name_stem} in {remote_dir} on {connection.host}")
            return

        target = save_path / (save_file_name or latest_file_name)

        if skip_existing and target.exists():
            logger.info(f"File already exists, skipping download: {target}")
            return

        connection.retrieve(f"{remote_dir.rstrip('/')}/{latest_file_name}", target)
        logger.info(f"Downloaded successfully: {target}")

    except (ftplib.error_perm, ssl.SSLCertVerificationError) as e:
        # permanent failure (e.g. 550 file not found), retrying will not help
        connection.reset()
        logger.warning(f"Error downloading {file_name_stem} from {connection.host}: {e}")
    except ftplib.all_errors as e:
        connection.reset()
        msg = f"Error downloading {file_name_stem} from {connection.host}: {e}"
        raise TransientDownloadError(msg) from e


def _esa_swe_download(
    authentication_info: tuple[str, str],
    download_url: str,
    start_time: datetime,
    end_time: datetime,
    save_path: Path,
    rename_file_name_stem: str | None,
    *,
    skip_existing: bool,
    retries: int,
    retry_delay: float,
) -> None:
    if rename_file_name_stem is None:
        msg = "'rename_file_name_stem' is required for method 'esa_swe'!"
        raise ValueError(msg)

    if authentication_info[0] == "" or authentication_info[1] == "":
        msg = "'authentication_info' must be provided for method 'esa_swe'!"
        raise ValueError(msg)

    if "https://swe.ssa.esa.int/hapi/" in download_url:
        start_time_str = start_time.isoformat(timespec="seconds").split("+")[0] + "Z"
        end_time_str = end_time.isoformat(timespec="seconds").split("+")[0] + "Z"

        download_url = f"{download_url}&start={start_time_str}&stop={end_time_str}&format=csv"
        token_scope = "swe_hapiserver"  # noqa: S105

    elif "https://sso-csr-ucl-ac-be.content.swe.s2p.esa.int/" in download_url:
        download_url = fill_str_template_with_time(download_url, start_time)
        token_scope = "swe_contentproxy"  # noqa: S105

    else:
        msg = f"Encountered unknown url type for ESA download: {download_url}"
        raise ValueError(msg)

    save_path = Path(fill_str_template_with_time(str(save_path), start_time))
    save_path.mkdir(exist_ok=True, parents=True)

    save_file_name = fill_str_template_with_time(rename_file_name_stem, start_time)

    if skip_existing and (save_path / save_file_name).exists():
        logger.info(f"File already exists, skipping download: {save_path / save_file_name}")
        return

    _with_retry(
        partial(
            _esa_swe_download_attempt,
            authentication_info,
            download_url,
            token_scope,
            save_path / save_file_name,
        ),
        retries=retries,
        delay=retry_delay,
    )


def _esa_swe_download_attempt(
    authentication_info: tuple[str, str],
    download_url: str,
    token_scope: Literal["swe_hapiserver", "swe_contentproxy"],
    target: Path,
) -> None:
    """Single attempt of an ESA SWE download. Raises `TransientDownloadError` if worth retrying."""
    save_path, save_file_name = target.parent, target.name
    try:
        access_token = _get_esa_swe_access_token(authentication_info[0], authentication_info[1], token_scope)
        data_response = requests.get(
            download_url,
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=REQUEST_TIMEOUT,
            stream=True,
        )
        if token_scope == "swe_hapiserver" and '"code":1201' in data_response.text:  # noqa: S105
            logger.error(f"HAPI server error 1201: {json.loads(data_response.text)['status']['message']}")
            return
        data_response.raw.decode_content = False

        if data_response.status_code == ERROR_NOT_FOUND:
            msg = f"File not found on server: {download_url}"
            logger.warning(msg)
            return

        data_response.raise_for_status()

        if download_url.endswith(".gz"):
            tmp_target = target.with_name(target.name + ".part")
            try:
                with (
                    gzip.GzipFile(fileobj=data_response.raw) as decompressed_stream,
                    tmp_target.open("wb") as file,
                ):
                    shutil.copyfileobj(decompressed_stream, file)
                tmp_target.replace(target)
            finally:
                tmp_target.unlink(missing_ok=True)
        else:
            _write_response_atomically(data_response, target)

        logger.info(f"Downloaded successfully: {save_path / save_file_name}")

    except requests.exceptions.RequestException as e:
        if _is_transient_request_error(e):
            msg = f"Error downloading file from {download_url}: {e}"
            raise TransientDownloadError(msg) from e
        logger.exception(f"Error downloading file from {download_url}")


@cache
def _get_esa_swe_access_token(
    client_id: str, client_secret: str, token_scope: Literal["swe_hapiserver", "swe_contentproxy"]
) -> str:
    response = requests.post(
        "https://sso.s2p.esa.int/realms/swe/protocol/openid-connect/token",
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "grant_type": "client_credentials",
            "scope": token_scope,
        },
        timeout=REQUEST_TIMEOUT,
    )

    token_data = response.json()
    access_token = token_data["access_token"]

    return access_token
