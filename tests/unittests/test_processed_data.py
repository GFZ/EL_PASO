# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import el_paso as ep
import pytest
from el_paso.processed_data import PROCESSED_DATA_KEYS


@pytest.fixture(autouse=True)
def isolated_processed_data(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Starts without information set, in an empty current directory."""
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    monkeypatch.setattr(ep, "_processed_data", {})
    monkeypatch.chdir(work_dir)


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_set_and_clear() -> None:
    ep.set_processed_data(author="Jane Doe", license="CC-BY-4.0")
    assert ep.get_processed_data() == {"author": ["Jane Doe"], "license": "CC-BY-4.0"}

    ep.set_processed_data()
    assert ep.get_processed_data() == {}


def test_set_rejects_unknown_key_with_suggestion() -> None:
    with pytest.raises(ValueError, match=r"unknown key 'licence'. Did you mean 'license'\?") as error:
        ep.set_processed_data(licence="CC-BY-4.0")

    assert "Allowed keys: author" in str(error.value)
    assert ep.get_processed_data() == {}


def test_set_rejects_non_string() -> None:
    with pytest.raises(ValueError, match="'author' must be a string or a list of strings, got int"):
        ep.set_processed_data(author=123)  # type: ignore[arg-type]


def test_load_yaml_file(tmp_path: Path) -> None:
    file = _write(tmp_path / "info.yaml", "author: Jane Doe\ninstitution: Example Institute\ncontact:\n")

    assert ep.load_author_file(file) == {"author": ["Jane Doe"], "institution": ["Example Institute"]}
    assert ep.get_processed_data() == {"author": ["Jane Doe"], "institution": ["Example Institute"]}


def test_load_reports_every_problem_and_sets_nothing(tmp_path: Path) -> None:
    ep.set_processed_data(author="Before")
    file = _write(tmp_path / "info.yaml", "autor: Jane\nlicense: 2026\nciation: x\n")

    with pytest.raises(ValueError, match="unknown key 'autor'") as error:
        ep.load_author_file(file)

    message = str(error.value)
    assert "Did you mean 'author'?" in message
    assert "'license' must be a single string, got int" in message
    assert "unknown key 'ciation'. Did you mean 'citation'?" in message
    assert ep.get_processed_data() == {"author": ["Before"]}


@pytest.mark.parametrize("text", ["- a\n- b\n", "just text\n"])
def test_load_rejects_non_mapping(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError, match="must hold key: value pairs"):
        ep.load_author_file(_write(tmp_path / "info.yaml", text))


def test_load_rejects_invalid_yaml(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Could not parse"):
        ep.load_author_file(_write(tmp_path / "info.yaml", "author: [unclosed\n"))


def test_empty_file_is_allowed(tmp_path: Path) -> None:
    assert ep.load_author_file(_write(tmp_path / "info.yaml", "")) == {}


def test_explicit_file_must_exist(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        ep.load_author_file(tmp_path / "missing.yaml")


def test_missing_default_file_is_skipped() -> None:
    ep.set_processed_data(author="Before")

    assert ep.load_author_file() == {}
    assert ep.get_processed_data() == {}


@pytest.mark.parametrize("name", ["author.yml", "author.yaml"])
def test_default_file_in_current_directory_is_used(name: str) -> None:
    _write(Path(name), "license: CC0-1.0\n")

    assert ep.load_author_file() == {"license": "CC0-1.0"}


def test_both_default_files_is_an_error() -> None:
    _write(Path("author.yml"), "license: A\n")
    _write(Path("author.yaml"), "license: B\n")

    with pytest.raises(ValueError, match="Found both author.yml and author.yaml"):
        ep.load_author_file()


def test_default_file_is_not_looked_for_when_a_file_is_given(tmp_path: Path) -> None:
    _write(Path("author.yml"), "license: A\n")

    assert ep.load_author_file(_write(tmp_path / "other.yaml", "license: B\n")) == {"license": "B"}


def test_values_can_be_lists_of_strings(tmp_path: Path) -> None:
    file = _write(tmp_path / "info.yaml", "author:\n  - Jane Doe\n  - John Roe\nlicense: CC-BY-4.0\n")

    assert ep.load_author_file(file) == {"author": ["Jane Doe", "John Roe"], "license": "CC-BY-4.0"}

    ep.set_processed_data(author=["A", "B"])
    assert ep.get_processed_data() == {"author": ["A", "B"]}


@pytest.mark.parametrize("value", [[1, 2], ["a", 2], {"name": "x"}])
def test_lists_must_hold_only_strings(tmp_path: Path, value: object) -> None:
    with pytest.raises(ValueError, match="must be a string or a list of strings"):
        ep.set_processed_data(author=value)  # type: ignore[arg-type]


def test_only_multiple_keys_take_lists() -> None:
    assert PROCESSED_DATA_KEYS["author"].multiple
    assert not PROCESSED_DATA_KEYS["license"].multiple

    with pytest.raises(ValueError, match="'license' must be a single string, got list"):
        ep.set_processed_data(license=["CC-BY-4.0", "CC0-1.0"])


def test_single_string_of_a_multiple_key_becomes_a_list() -> None:
    ep.set_processed_data(author="Jane Doe", comment="Test run.")

    assert ep.get_processed_data() == {"author": ["Jane Doe"], "comment": "Test run."}


@pytest.fixture
def not_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The state of a fresh process: no information set, default file not looked up yet."""
    monkeypatch.setattr(ep, "_processed_data", None)


@pytest.mark.usefixtures("not_loaded")
def test_api_use_reads_the_default_author_file() -> None:
    _write(Path("author.yml"), "author: Jane Doe\n")

    assert ep.get_processed_data() == {"author": ["Jane Doe"]}

    # looked up once, a later change is not picked up
    _write(Path("author.yml"), "author: Someone Else\n")
    assert ep.get_processed_data() == {"author": ["Jane Doe"]}


@pytest.mark.usefixtures("not_loaded")
def test_api_use_without_author_file_gives_nothing() -> None:
    assert ep.get_processed_data() == {}


@pytest.mark.usefixtures("not_loaded")
def test_set_processed_data_takes_precedence_over_the_default_file() -> None:
    _write(Path("author.yml"), "author: Jane Doe\n")
    ep.set_processed_data(license="CC0-1.0")

    assert ep.get_processed_data() == {"license": "CC0-1.0"}


@pytest.mark.usefixtures("not_loaded")
def test_invalid_default_file_fails_at_the_first_api_call() -> None:
    from datetime import datetime, timezone  # noqa: PLC0415

    _write(Path("author.yml"), "autor: Jane Doe\n")
    start = datetime(2017, 9, 8, tzinfo=timezone.utc)

    with pytest.raises(ValueError, match="Did you mean 'author'"):
        ep.download(start, start, "raw", "daily", "https://example.org/", "file_YYYYMMDD.cdf")

    with pytest.raises(ValueError, match="Did you mean 'author'"):
        ep.extract_variables_from_files(start, start, "daily", "raw", "file_YYYYMMDD.cdf", [])
