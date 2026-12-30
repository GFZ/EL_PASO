# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for fetching one remote file for the command line."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest
from el_paso.cli._download import (
    DownloadFileError,
    authentication_from_env,
    detect_download_method,
    download_file,
    is_url,
)

if TYPE_CHECKING:
    from pathlib import Path

download_mod = importlib.import_module("el_paso.download")

_ESA_CONTENT_URL = "https://sso-csr-ucl-ac-be.content.swe.s2p.esa.int/data/ngrm_l1.cdf.gz"


@pytest.mark.minimal
@pytest.mark.parametrize(
    ("url", "method"),
    [
        ("https://data.elfin.ucla.edu/ela/l2/ela_l2_epdef_20220101_v01.cdf", "request"),
        ("http://example.org/a.nc", "request"),
        ("ftp://ftp.example.org/pub/a.txt.gz", "ftp"),
        ("ftps://ftp.example.org/pub/a.cdf", "ftps"),
        (_ESA_CONTENT_URL, "esa_swe"),
        ("https://swe.ssa.esa.int/hapi/data?id=x", "esa_swe"),
    ],
)
def test_detect_download_method(url: str, method: str) -> None:
    assert is_url(url)
    assert detect_download_method(url) == method


@pytest.mark.minimal
def test_local_paths_are_not_urls() -> None:
    assert not is_url("data/file.cdf")
    assert not is_url("/abs/file.cdf")
    with pytest.raises(DownloadFileError, match="only http, https, ftp and ftps"):
        detect_download_method("s3://bucket/file.cdf")


@pytest.mark.minimal
def test_authentication_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_USER", "alice")
    monkeypatch.setenv("TEST_PASS", "secret")
    monkeypatch.delenv("TEST_MISSING", raising=False)

    assert authentication_from_env(None) == ("", "")
    assert authentication_from_env("TEST_USER:TEST_PASS") == ("alice", "secret")
    with pytest.raises(DownloadFileError, match="USER_VARIABLE:PASSWORD_VARIABLE"):
        authentication_from_env("TEST_USER")
    with pytest.raises(DownloadFileError, match="not set: TEST_MISSING") as exc_info:
        authentication_from_env("TEST_USER:TEST_MISSING")
    assert "alice" not in str(exc_info.value)


@pytest.mark.usefixtures("enable_downloads")
@pytest.mark.minimal
def test_request_downloads_from_the_parent_listing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    listing = MagicMock()
    listing.text = '<a href="ela_l2_epdef_20220101_v01.cdf">ela_l2_epdef_20220101_v01.cdf</a>'
    listing_urls: list[str] = []
    file_urls: list[str] = []

    def fake_listing(url: str, _auth: tuple[str, str]) -> MagicMock:
        listing_urls.append(url)
        return listing

    def fake_get(url: str, **_kwargs: object) -> MagicMock:
        file_urls.append(url)
        response = MagicMock(status_code=200)
        response.iter_content.return_value = [b"cdf bytes"]
        return response

    monkeypatch.setattr(download_mod, "_get_page_content", fake_listing)
    monkeypatch.setattr(download_mod.requests, "get", fake_get)

    url = "https://data.example.org/ela/l2/2022/ela_l2_epdef_20220101_v01.cdf"
    path = download_file(url, tmp_path)

    assert path == tmp_path / "ela_l2_epdef_20220101_v01.cdf"
    assert path.read_bytes() == b"cdf bytes"
    assert listing_urls == ["https://data.example.org/ela/l2/2022"]
    assert file_urls == [url]


@pytest.mark.usefixtures("enable_downloads")
@pytest.mark.minimal
def test_ftp_downloads_the_exact_remote_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, tuple[str, str], str, bool]] = []

    def fake_attempt(
        host: str, auth: tuple[str, str], remote_file_path: str, target: Path, *, is_gzipped: bool
    ) -> None:
        calls.append((host, auth, remote_file_path, is_gzipped))
        target.write_text("ascii")

    monkeypatch.setattr(download_mod, "_ftp_download_attempt", fake_attempt)

    path = download_file("ftp://ftp.example.org/pub/sw/kp.txt.gz", tmp_path, authentication_info=("u", "p"))

    assert path == tmp_path / "kp.txt"
    assert calls == [("ftp.example.org", ("u", "p"), "/pub/sw/kp.txt.gz", True)]


@pytest.mark.usefixtures("enable_downloads")
@pytest.mark.minimal
def test_esa_swe_saves_under_the_unzipped_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []

    def fake_attempt(_auth: tuple[str, str], download_url: str, token_scope: str, target: Path) -> None:
        calls.append((download_url, token_scope))
        target.write_text("cdf")

    monkeypatch.setattr(download_mod, "_esa_swe_download_attempt", fake_attempt)

    path = download_file(_ESA_CONTENT_URL, tmp_path, authentication_info=("id", "secret"))

    assert path == tmp_path / "ngrm_l1.cdf"
    assert calls == [(_ESA_CONTENT_URL, "swe_contentproxy")]


@pytest.mark.usefixtures("enable_downloads")
@pytest.mark.minimal
@pytest.mark.parametrize(
    ("url", "auth", "match"),
    [
        (_ESA_CONTENT_URL, ("", ""), "client ID and secret"),
        ("https://swe.ssa.esa.int/hapi/data?id=x", ("id", "secret"), "time ranges"),
        ("https://example.org/data/", ("", ""), "does not end in a file name"),
        ("https://example.org/YYYY/file.cdf", ("", ""), "time placeholder"),
        ("https://example.org/get/file.cdf?token=1", ("", ""), "query string"),
    ],
)
def test_unsupported_urls_raise(tmp_path: Path, url: str, auth: tuple[str, str], match: str) -> None:
    with pytest.raises(DownloadFileError, match=match):
        download_file(url, tmp_path, authentication_info=auth)


@pytest.mark.usefixtures("enable_downloads")
@pytest.mark.minimal
def test_missing_remote_file_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    listing = MagicMock()
    listing.text = "nothing here"
    monkeypatch.setattr(download_mod, "_get_page_content", lambda _url, _auth: listing)

    with pytest.raises(DownloadFileError, match="Could not download"):
        download_file("https://example.org/data/file.cdf", tmp_path)


@pytest.mark.minimal
def test_existing_file_is_reused_and_skip_download_is_honoured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EL_PASO_SKIP_DOWNLOAD", "1")
    url = "https://example.org/data/file.cdf"

    with pytest.raises(DownloadFileError, match="downloads are disabled"):
        download_file(url, tmp_path)

    (tmp_path / "file.cdf").write_text("cached")
    assert download_file(url, tmp_path) == tmp_path / "file.cdf"
