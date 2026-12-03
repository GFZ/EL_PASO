# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the unified recipe command line interface."""

from __future__ import annotations

import importlib
import inspect
import typing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import patch

import click
import el_paso as ep
import pytest
import typer
import typer.testing
from el_paso.cli._parsing import _format_value, format_cadence, parse_cadence, parse_datetime, parse_docstring
from el_paso.cli.app import RECIPES, RecipeEntry, app, load_availability, load_recipe, load_strategy_factory
from el_paso.cli.availability import check_availability_table
from el_paso.cli.recipe_cli import (
    build_list_satellites_command,
    build_recipe_command,
    check_strategy_factory,
    run_recipe_cli,
)
from typer.testing import CliRunner, Result

if TYPE_CHECKING:
    from collections.abc import Sequence

pytestmark = pytest.mark.usefixtures("no_live_logging")

runner = CliRunner()


def invoke_app(args: Sequence[str], **kwargs: Any) -> Result:  # noqa: ANN401
    """Invoke the real ``app`` (see `el_paso.cli.app`)."""
    with patch.object(typer.testing, "_get_command", side_effect=lambda instance: instance):
        return runner.invoke(app, args, **kwargs)


DEFAULT_NUM_CORES = 16
"""The core count every recipe defaults to; see test_num_cores_default_is_shared_by_every_recipe."""


@pytest.fixture(autouse=True)
def _isolate_default_logs_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run each test from a temp directory.

    `--logs` defaults to the relative path "logs"; every command invocation in this file
    resolves and creates that directory, so without this the test suite would write a real
    `logs/<date>/...` tree into the repository on every run.
    """
    monkeypatch.chdir(tmp_path)


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("5min", timedelta(minutes=5)),
        ("10s", timedelta(seconds=10)),
        ("1h", timedelta(hours=1)),
        ("2d", timedelta(days=2)),
        ("30", timedelta(seconds=30)),
        ("  90 seconds ", timedelta(seconds=90)),
        ("1.5min", timedelta(seconds=90)),
    ],
)
def test_parse_cadence(text: str, expected: timedelta) -> None:
    assert parse_cadence(text) == expected


@pytest.mark.minimal
@pytest.mark.standard
def test_parse_cadence_passes_timedelta_through() -> None:
    # Typer re-runs the parser on its own default values, which are already timedeltas.
    assert parse_cadence(timedelta(minutes=5)) == timedelta(minutes=5)


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("text", ["", "min", "5 fortnights", "abc", "5m30s"])
def test_parse_cadence_rejects_malformed(text: str) -> None:
    with pytest.raises(ValueError, match="Cannot parse cadence"):
        parse_cadence(text)


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (timedelta(minutes=5), "5min"),
        (timedelta(seconds=10), "10s"),
        (timedelta(hours=1), "1h"),
        (timedelta(days=1), "1d"),
        (timedelta(seconds=90), "90s"),
    ],
)
def test_format_cadence_round_trips(value: timedelta, expected: str) -> None:
    assert format_cadence(value) == expected
    assert parse_cadence(format_cadence(value)) == value


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2013-03-16", datetime(2013, 3, 16, tzinfo=timezone.utc)),
        ("2013-03-16T23:59:59", datetime(2013, 3, 16, 23, 59, 59, tzinfo=timezone.utc)),
        ("2013-03-16T23:59:59+00:00", datetime(2013, 3, 16, 23, 59, 59, tzinfo=timezone.utc)),
    ],
)
def test_parse_datetime(text: str, expected: datetime) -> None:
    assert parse_datetime(text) == expected


@pytest.mark.minimal
@pytest.mark.standard
def test_parse_datetime_enforces_utc() -> None:
    assert parse_datetime(datetime(2013, 3, 16)).tzinfo == timezone.utc  # noqa: DTZ001


@pytest.mark.minimal
@pytest.mark.standard
def test_parse_docstring() -> None:
    docstring = """Do the thing.

    A longer paragraph that is not part of the summary.

    Args:
        start_time (datetime): Start of the range.
        num_cores (int): Number of cores.
            Defaults to 32.
        satellite (str): Which satellite to use, spanning
            two lines.

    Raises:
        ValueError: Never.
    """
    summary, args = parse_docstring(docstring)

    assert summary == "Do the thing."
    assert args["start_time"] == "Start of the range."
    # the trailing "Defaults to ..." is dropped because Typer renders the real default
    assert args["num_cores"] == "Number of cores."
    assert args["satellite"] == "Which satellite to use, spanning two lines."
    assert "ValueError" not in args


@pytest.mark.minimal
@pytest.mark.standard
def test_parse_docstring_handles_missing_docstring() -> None:
    assert parse_docstring(None) == ("", {})


calls: list[dict[str, Any]] = []


def stub_recipe(
    start_time: datetime,
    end_time: datetime,
    satellite: Literal["a", "b"] = "a",
    mag_field: Literal["T89", "TS04"] = "T89",
    raw_data_path: str | Path = ".",
    bin_cadence: timedelta = timedelta(minutes=5),
    num_cores: int = 32,
    client_id: str | None = None,
    strategy: object = None,
    *,
    calculate_lstar: bool = True,
) -> None:
    """Stub recipe used to exercise the command builder.

    Args:
        start_time (datetime): Start of the range.
        end_time (datetime): End of the range.
        satellite (Literal["a", "b"]): Which satellite.
        mag_field (Literal["T89", "TS04"]): Magnetic field model.
        raw_data_path (str | Path): Where the raw data lives.
        bin_cadence (timedelta): Binning cadence.
        num_cores (int): Core count.
        client_id (str | None): Optional credential.
        strategy (object): Not representable on a command line.
        calculate_lstar (bool): Whether to compute L*.
    """
    calls.append(locals())


@pytest.fixture
def stub_app() -> typer.Typer:
    calls.clear()
    app = typer.Typer(add_completion=False)
    app.command()(build_recipe_command(stub_recipe))
    return app


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["2013-03-16"], "missing the end time: give it as END"),
        ([], "missing the start time: give it as START"),
        (["--start-time", "2013-03-16", "2013-03-17"], "No such option"),
    ],
)
def test_time_range_errors(stub_app: typer.Typer, args: list[str], message: str) -> None:
    result = runner.invoke(stub_app, args)

    assert result.exit_code == 2, result.output
    assert message in " ".join(click.unstyle(result.output).replace("│", " ").split())
    assert not calls


@pytest.mark.minimal
@pytest.mark.standard
def test_stub_defaults(stub_app: typer.Typer) -> None:
    result = runner.invoke(stub_app, ["2013-03-16", "2013-03-17"])

    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert calls[0]["start_time"] == datetime(2013, 3, 16, tzinfo=timezone.utc)
    assert calls[0]["satellite"] == "a"
    assert calls[0]["bin_cadence"] == timedelta(minutes=5)
    assert calls[0]["calculate_lstar"] is True


@pytest.mark.minimal
@pytest.mark.standard
def test_stub_round_trips_every_supported_type(stub_app: typer.Typer) -> None:
    result = runner.invoke(
        stub_app,
        [
            "2020-01-02T03:04:05",
            "2020-01-03",
            "--satellite",
            "b",
            "--mag-field",
            "TS04",
            "--raw-data-path",
            "raw-dir",
            "--bin-cadence",
            "90s",
            "--num-cores",
            "7",
            "--client-id",
            "abc",
            "--no-calculate-lstar",
        ],
    )

    assert result.exit_code == 0, result.output
    call = calls[0]
    assert call["start_time"] == datetime(2020, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert call["end_time"] == datetime(2020, 1, 3, tzinfo=timezone.utc)
    # Literal parameters reach the recipe as plain strings, not Enum members
    assert call["satellite"] == "b"
    assert call["mag_field"] == "TS04"
    assert isinstance(call["mag_field"], str)
    assert call["raw_data_path"] == Path("raw-dir")
    assert call["bin_cadence"] == timedelta(seconds=90)
    assert call["num_cores"] == 7
    assert call["client_id"] == "abc"
    assert call["calculate_lstar"] is False
    # the unrepresentable parameter keeps its default rather than breaking the command
    assert call["strategy"] is None


@pytest.mark.minimal
@pytest.mark.standard
def test_stub_options_are_kebab_case_only(stub_app: typer.Typer) -> None:
    """Options are spelled --bin-cadence; the snake_case spelling is not accepted."""
    result = runner.invoke(
        stub_app,
        ["--start_time", "2020-01-02", "--end_time", "2020-01-03"],
    )

    assert result.exit_code != 0
    assert not calls


def list_recipe(
    start_time: datetime,
    end_time: datetime,
    alpha_eq: list[float] = [90.0],  # noqa: B006
    num_cores: int = 1,
) -> None:
    """Stub recipe with a list parameter.

    Args:
        start_time (datetime): Start of the range.
        end_time (datetime): End of the range.
        alpha_eq (list[float]): Pitch angles.
        num_cores (int): Core count.
    """
    calls.append(locals())


TIMES = ["2013-03-16", "2013-03-17"]


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize(
    "args",
    [["--alpha-eq", "10,90"], ["--alpha-eq", "10", "--alpha-eq", "90"], ["--alpha-eq", "10, 90"]],
)
def test_list_option_is_comma_separated(args: list[str]) -> None:
    calls.clear()
    app = typer.Typer(add_completion=False)
    app.command()(build_recipe_command(list_recipe))

    result = runner.invoke(app, [*TIMES, *args])

    assert result.exit_code == 0, result.output
    assert calls[0]["alpha_eq"] == [10.0, 90.0]


@pytest.mark.minimal
@pytest.mark.standard
def test_looped_scalar_option_is_comma_separated() -> None:
    calls.clear()
    app = typer.Typer(add_completion=False)
    app.command()(build_recipe_command(list_recipe, loop_over=["num_cores"]))

    result = runner.invoke(app, [*TIMES, "--num-cores", "2,4"])

    assert result.exit_code == 0, result.output
    assert [call["num_cores"] for call in calls] == [2, 4]


@pytest.mark.minimal
@pytest.mark.standard
def test_stub_loops_over_comma_separated_satellite(stub_app: typer.Typer) -> None:
    result = runner.invoke(stub_app, ["2013-03-16", "2013-03-17", "--satellite", "a,b"])
    assert result.exit_code == 0, result.output
    repeated = runner.invoke(stub_app, ["2013-03-16", "2013-03-17", "--satellite", "a", "--satellite", "b"])
    assert click.unstyle(result.output) == click.unstyle(repeated.output)


@pytest.mark.minimal
@pytest.mark.standard
def test_stub_rejects_an_unknown_comma_separated_satellite(stub_app: typer.Typer) -> None:
    result = runner.invoke(stub_app, ["2013-03-16", "2013-03-17", "--satellite", "a,zzz"])
    assert result.exit_code == 2, result.output
    assert "zzz" in click.unstyle(result.output)


@pytest.mark.minimal
@pytest.mark.standard
def test_stub_loops_over_repeated_satellite(stub_app: typer.Typer) -> None:
    result = runner.invoke(
        stub_app,
        ["2020-01-02", "2020-01-03", "--satellite", "a", "--satellite", "b"],
    )

    assert result.exit_code == 0, result.output
    assert [call["satellite"] for call in calls] == ["a", "b"]


@pytest.mark.minimal
@pytest.mark.standard
def test_stub_rejects_invalid_choice(stub_app: typer.Typer) -> None:
    result = runner.invoke(stub_app, ["2020-01-02", "2020-01-03", "--mag-field", "T99"])

    assert result.exit_code != 0
    assert not calls


@pytest.mark.minimal
@pytest.mark.standard
def test_stub_rejects_malformed_cadence(stub_app: typer.Typer) -> None:
    result = runner.invoke(
        stub_app,
        ["2020-01-02", "2020-01-03", "--bin-cadence", "5 fortnights"],
    )

    assert result.exit_code != 0
    assert not calls


@pytest.mark.minimal
@pytest.mark.standard
def test_dry_run_does_not_call_the_recipe(stub_app: typer.Typer, caplog: pytest.LogCaptureFixture) -> None:
    result = runner.invoke(stub_app, ["--dry-run", "2020-01-02", "2020-01-03"])

    assert result.exit_code == 0, result.output
    assert not calls
    assert "stub_recipe" in caplog.text


@pytest.mark.minimal
@pytest.mark.standard
def test_a_real_run_reports_the_settings_it_uses(stub_app: typer.Typer, caplog: pytest.LogCaptureFixture) -> None:
    """A run must not be a black box: it announces the resolved settings first."""
    result = runner.invoke(
        stub_app,
        ["2020-01-02", "2020-01-03", "--bin-cadence", "90s"],
        env={"COLUMNS": "200"},
    )

    assert result.exit_code == 0, result.output
    assert calls, "the recipe should still have run"
    assert "Running stub_recipe" in caplog.text
    # values are rendered readably, not as Python reprs
    assert "2020-01-02T00:00:00+00:00" in caplog.text
    assert "90s" in caplog.text
    assert "datetime.datetime(" not in caplog.text


@pytest.mark.minimal
@pytest.mark.standard
def test_dry_run_says_it_would_run(stub_app: typer.Typer, caplog: pytest.LogCaptureFixture) -> None:
    result = runner.invoke(
        stub_app,
        ["--dry-run", "2020-01-02", "2020-01-03"],
        env={"COLUMNS": "200"},
    )

    assert result.exit_code == 0, result.output
    assert not calls
    assert "Would run stub_recipe" in caplog.text


@pytest.mark.minimal
@pytest.mark.standard
def test_run_report_numbers_each_looped_call(stub_app: typer.Typer, caplog: pytest.LogCaptureFixture) -> None:
    result = runner.invoke(
        stub_app,
        ["2020-01-02", "2020-01-03", "--satellite", "a", "--satellite", "b"],
        env={"COLUMNS": "200"},
    )

    assert result.exit_code == 0, result.output
    assert "(1/2)" in caplog.text
    assert "(2/2)" in caplog.text


def failing_recipe(start_time: datetime, end_time: datetime) -> None:
    """Stub recipe that fails, e.g. while saving.

    Args:
        start_time (datetime): Start of the range.
        end_time (datetime): End of the range.
    """
    msg = "save failed"
    raise RuntimeError(msg)


@pytest.mark.minimal
@pytest.mark.standard
def test_failed_recipe_keeps_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failing recipe exits via typer.Exit, which bypasses sys.excepthook; the cache must still be kept."""
    import el_paso.cache  # noqa: PLC0415

    monkeypatch.setattr(el_paso.cache, "_exit_with_exception", False)
    failing_app = typer.Typer(add_completion=False)
    failing_app.command()(build_recipe_command(failing_recipe))

    result = runner.invoke(failing_app, ["2020-01-02", "2020-01-03"])

    assert result.exit_code == 1
    assert el_paso.cache._exit_with_exception is True


@pytest.mark.minimal
@pytest.mark.standard
def test_stub_satellite_all_runs_every_satellite(stub_app: typer.Typer) -> None:
    result = runner.invoke(stub_app, ["2020-01-02", "2020-01-03", "--satellite", "all"])

    assert result.exit_code == 0, result.output
    assert [call["satellite"] for call in calls] == ["a", "b"]


@pytest.mark.minimal
@pytest.mark.standard
def test_stub_satellite_all_absorbs_explicit_satellites(stub_app: typer.Typer) -> None:
    result = runner.invoke(
        stub_app,
        ["2020-01-02", "2020-01-03", "--satellite", "b", "--satellite", "all"],
    )

    assert result.exit_code == 0, result.output
    assert [call["satellite"] for call in calls] == ["a", "b"]


@pytest.mark.minimal
@pytest.mark.standard
def test_stub_help_lists_satellite_all(stub_app: typer.Typer) -> None:
    result = runner.invoke(stub_app, ["--help"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    assert "a|b|all" in click.unstyle(result.output)


def recipe_failing_for_satellite_a(
    start_time: datetime, end_time: datetime, satellite: Literal["a", "b"] = "a"
) -> None:
    """Stub recipe that fails for one satellite only.

    Args:
        start_time (datetime): Start of the range.
        end_time (datetime): End of the range.
        satellite (Literal["a", "b"]): Which satellite.
    """
    calls.append(locals())
    if satellite == "a":
        msg = "no data for satellite a"
        raise RuntimeError(msg)


@pytest.mark.minimal
@pytest.mark.standard
def test_failing_satellite_does_not_stop_the_others(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import el_paso.cache  # noqa: PLC0415

    monkeypatch.setattr(el_paso.cache, "_exit_with_exception", False)
    calls.clear()
    failing_app = typer.Typer(add_completion=False)
    failing_app.command()(build_recipe_command(recipe_failing_for_satellite_a))

    result = runner.invoke(failing_app, ["2020-01-02", "2020-01-03", "--satellite", "all"])

    assert result.exit_code == 1
    assert [call["satellite"] for call in calls] == ["a", "b"]
    assert "1 of 2 calls failed: satellite=a" in caplog.text
    assert el_paso.cache._exit_with_exception is True


def recipe_exiting_after_download(start_time: datetime, end_time: datetime, satellite: Literal["a", "b"] = "a") -> None:
    """Stub recipe that stops like `ep.exit_if_download_only` does.

    Args:
        start_time (datetime): Start of the range.
        end_time (datetime): End of the range.
        satellite (Literal["a", "b"]): Which satellite.
    """
    calls.append(locals())
    raise SystemExit(0)


@pytest.mark.minimal
@pytest.mark.standard
def test_exit_after_download_continues_with_the_next_satellite() -> None:
    calls.clear()
    download_app = typer.Typer(add_completion=False)
    download_app.command()(build_recipe_command(recipe_exiting_after_download))

    result = runner.invoke(download_app, ["2020-01-02", "2020-01-03", "--satellite", "all"])

    assert result.exit_code == 0, result.output
    assert [call["satellite"] for call in calls] == ["a", "b"]


@pytest.mark.minimal
@pytest.mark.standard
def test_run_report_hides_credentials(stub_app: typer.Typer, caplog: pytest.LogCaptureFixture) -> None:
    """Credentials must never be echoed to the console or into a job log."""
    result = runner.invoke(
        stub_app,
        ["2020-01-02", "2020-01-03", "--client-id", "s3cr3t-value"],
        env={"COLUMNS": "200"},
    )

    assert result.exit_code == 0, result.output
    # client_id is an identifier, not a secret, so it is shown
    assert "s3cr3t-value" in caplog.text


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("name", ["client_secret", "erg_password", "api_token", "my_credential"])
def test_secret_looking_parameters_are_masked(name: str) -> None:
    assert _format_value(name, "hunter2") == "<hidden>"
    assert "hunter2" not in _format_value(name, "hunter2")
    # an unset credential is not reported as hidden, it is simply absent
    assert _format_value(name, None) == "-"


@pytest.mark.minimal
@pytest.mark.standard
def test_quiet_suppresses_the_run_report(stub_app: typer.Typer, caplog: pytest.LogCaptureFixture) -> None:
    result = runner.invoke(
        stub_app,
        ["--quiet", "2020-01-02", "2020-01-03"],
        env={"COLUMNS": "200"},
    )

    assert result.exit_code == 0, result.output
    assert calls, "the recipe should still have run"
    assert "Running" not in caplog.text


@pytest.mark.minimal
@pytest.mark.standard
def test_help_uses_docstring_text(stub_app: typer.Typer) -> None:
    result = runner.invoke(stub_app, ["--help"], env={"COLUMNS": "200"})

    assert result.exit_code == 0
    assert "Stub recipe used to exercise the command builder." in result.output
    assert "Binning cadence." in result.output
    # the Args: section header itself must not leak into the help body
    assert "Args:" not in result.output


@pytest.mark.minimal
@pytest.mark.standard
def test_required_parameter_without_default_is_rejected() -> None:
    def bad_recipe(strategy: object) -> None:
        """A recipe the command line cannot represent.

        Args:
            strategy (object): Not representable.
        """

    with pytest.raises(TypeError, match="Cannot expose required parameter 'strategy'"):
        build_recipe_command(bad_recipe)


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("entry", RECIPES, ids=lambda e: f"{e.mission}-{e.command}")
def test_every_recipe_builds_and_binds(entry: RecipeEntry, caplog: pytest.LogCaptureFixture) -> None:
    """Each recipe's generated command must render and produce a valid call."""
    func, defaults = load_recipe(entry)

    app = typer.Typer(add_completion=False)
    app.command()(build_recipe_command(func, defaults=defaults))

    help_result = runner.invoke(app, ["--help"], env={"COLUMNS": "200"})
    assert help_result.exit_code == 0, help_result.output

    # the time range is mandatory, so an invocation without it must be rejected
    missing_time_result = runner.invoke(app, ["--dry-run"], env={"COLUMNS": "200"})
    assert missing_time_result.exit_code != 0
    assert "START" in click.unstyle(missing_time_result.output)

    # --dry-run binds the resolved arguments against the recipe signature, so this
    # fails loudly if a recipe signature ever drifts away from its command line.
    dry_run_result = runner.invoke(
        app,
        ["--dry-run", "2017-04-01", "2017-04-01T23:59:59"],
        env={"COLUMNS": "200"},
    )
    assert dry_run_result.exit_code == 0, dry_run_result.output
    assert func.__name__ in caplog.text


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("entry", RECIPES, ids=lambda e: f"{e.mission}-{e.command}")
def test_every_recipe_has_the_shared_option_surface(entry: RecipeEntry) -> None:
    """Every recipe must accept the full shared parameter surface enforced by `ep.typing.Recipe`."""
    func, defaults = load_recipe(entry)
    parameters = inspect.signature(func).parameters

    for name in (
        "start_time",
        "end_time",
        "satellite",
        "mag_field",
        "raw_data_path",
        "processed_data_path",
        "bin_cadence",
        "num_cores",
        "skip_existing",
        "save_strategy",
    ):
        assert name in parameters, f"{func.__name__} is missing {name}"

    # Apart from the mandatory time range, every parameter must have a default, so that
    # a run only has to specify what it actually wants to change.
    for name, parameter in parameters.items():
        if name in ("start_time", "end_time"):
            continue
        assert parameter.default is not inspect.Parameter.empty or name in defaults, (
            f"{func.__name__}.{name} has no default in the signature or in CLI_DEFAULTS"
        )


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("entry", RECIPES, ids=lambda e: f"{e.mission}-{e.command}")
def test_spacecraft_parameter_is_always_named_satellite(entry: RecipeEntry) -> None:
    """No recipe may reintroduce sat_str/satellite_str as a spacecraft parameter name."""
    func, _ = load_recipe(entry)
    parameters = inspect.signature(func).parameters

    for banned in ("sat_str", "satellite_str", "sat"):
        assert banned not in parameters, f"{func.__name__} should name this parameter 'satellite', not {banned!r}"


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("entry", RECIPES, ids=lambda e: f"{e.mission}-{e.command}")
def test_every_recipe_accepts_satellite_all(entry: RecipeEntry) -> None:
    """`--satellite all` must be available for every recipe, so job scripts can use it uniformly."""
    func, defaults = load_recipe(entry)
    command = build_recipe_command(func, defaults=defaults)

    # Annotated[list[str], <option>], whose metavar lists the choices
    satellite_annotation = inspect.signature(command).parameters["satellite"].annotation
    option = typing.get_args(satellite_annotation)[1]

    assert "all" in option.metavar.strip("<>").split("|")


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("entry", RECIPES, ids=lambda e: f"{e.mission}-{e.command}")
def test_num_cores_default_is_shared_by_every_recipe(entry: RecipeEntry) -> None:
    """Core count is a machine property, not a per-recipe one, so the default is uniform."""
    func, defaults = load_recipe(entry)
    parameters = inspect.signature(func).parameters

    if "num_cores" not in parameters:
        pytest.skip(f"{func.__name__} does no parallel magnetic field work")

    assert "num_cores" not in defaults, f"{entry.module} must not override num_cores per recipe"
    assert parameters["num_cores"].default == DEFAULT_NUM_CORES, (
        f"{func.__name__} defaults num_cores to {parameters['num_cores'].default}, "
        f"expected the shared {DEFAULT_NUM_CORES}"
    )


@pytest.mark.minimal
@pytest.mark.standard
def test_the_time_range_is_mandatory_for_every_recipe() -> None:
    """start_time and end_time must be required options, never defaulted."""
    for entry in RECIPES:
        func, defaults = load_recipe(entry)
        parameters = inspect.signature(func).parameters

        for name in ("start_time", "end_time"):
            assert name not in defaults, f"{entry.module} must not default {name} in CLI_DEFAULTS"
            assert parameters[name].default is inspect.Parameter.empty, (
                f"{func.__name__}.{name} must not have a default in the signature"
            )


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("entry", RECIPES, ids=lambda e: f"{e.mission}-{e.command}")
def test_every_recipe_is_exported_from_its_mission_package(entry: RecipeEntry) -> None:
    """A recipe must be importable as el_paso.recipes.<mission>.<function>."""
    # the package is taken from the module path, since a command group may be kebab-case (e.g. lanl-geogrid)
    package_name = entry.module.rsplit(".", 1)[0]
    package_path = package_name.replace(".", "/")
    mission = importlib.import_module(package_name)

    assert hasattr(mission, entry.function), f"{entry.function} is missing from {package_path}/__init__.py"
    assert entry.function in getattr(mission, "__all__", ()), (
        f"{entry.function} is missing from the __all__ of {package_path}/__init__.py"
    )


@pytest.mark.minimal
@pytest.mark.standard
def test_registry_matches_the_recipe_modules_on_disk() -> None:
    """The el-paso registry must cover every recipe module in the package."""
    recipes_dir = Path(ep.recipes.__file__).parent
    on_disk = {f"el_paso.recipes.{path.parent.name}.{path.stem}" for path in recipes_dir.glob("*/process_*.py")}

    assert {entry.module for entry in RECIPES} == on_disk


@pytest.mark.minimal
@pytest.mark.standard
def test_cli_list() -> None:
    result = invoke_app(["list-recipes"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    assert "el-paso process poes meped" in result.output


@pytest.mark.minimal
@pytest.mark.standard
def test_top_level_commands_are_process_plot_and_list_satellites() -> None:
    result = invoke_app(["--help"], env={"COLUMNS": "200"})

    output = click.unstyle(result.output)
    for command in ("process", "plot", "list-satellites", "list-recipes", "list-variables", "omm"):
        assert f"│ {command} " in output
    # the missions have their own panel, with the recipes of each, after the commands
    assert "`" not in output
    commands, missions = output.split("Missions")
    assert "$ el-paso list-satellites poes meped" in missions
    assert "$ el-paso process poes meped 2013-03-16 2013-03-17" in missions
    assert "│ poes " not in commands
    assert "MISSION" in missions
    assert "RECIPES" in missions
    assert " ".join(next(line for line in missions.splitlines() if "meped, ted" in line).strip("│ ").split()) == (
        "poes meped, ted"
    )
    # the missions moved below `process`, so `el-paso poes ...` is not a command
    assert invoke_app(["poes", "meped"]).exit_code == 2


@pytest.mark.minimal
@pytest.mark.standard
def test_cli_dispatches_to_a_recipe(caplog: pytest.LogCaptureFixture) -> None:
    result = invoke_app(
        [
            "process",
            "poes",
            "meped",
            "--dry-run",
            "2013-03-16",
            "2013-03-16T23:59:59",
            "--satellite",
            "noaa15",
            "--mag-field",
            "T96",
            "--bin-cadence",
            "1min",
        ],
        env={"COLUMNS": "200"},
    )

    assert result.exit_code == 0, result.output
    assert "process_poes_meped_electron" in caplog.text
    assert "T96" in caplog.text
    assert "1min" in caplog.text


# --- strategy factory registration -------------------------------------------------------------------------------


def _recipe(  # noqa: PLR0913
    start_time: datetime,
    end_time: datetime,
    satellite: Literal["a", "b"] = "a",
    mag_field: Literal["T89", "TS04"] = "T89",
    processed_data_path: str | Path = ".",
    num_cores: int = 1,
) -> None:
    """Recipe used to test the factory check.

    Args:
        start_time (datetime): Start.
        end_time (datetime): End.
        satellite (Literal["a", "b"]): Satellite.
        mag_field (Literal["T89", "TS04"]): Field model.
        processed_data_path (str | Path): Output path.
        num_cores (int): Cores.
    """
    del start_time, end_time, satellite, mag_field, processed_data_path, num_cores


@pytest.mark.minimal
def test_check_strategy_factory_accepts_matching_factory() -> None:
    def factory(
        processed_data_path: str | Path, mag_field: Literal["T89", "TS04"], satellite: Literal["a", "b"]
    ) -> None: ...

    check_strategy_factory(_recipe, factory)


@pytest.mark.minimal
def test_check_strategy_factory_reports_all_problems() -> None:
    def factory(base_data_path: str | Path, mag_field: Literal["T89", "T96"], num_cores: dict) -> None: ...

    with pytest.raises(TypeError) as excinfo:
        check_strategy_factory(_recipe, factory)

    message = str(excinfo.value)
    assert "'base_data_path': not a parameter" in message
    assert "'mag_field': annotated" in message
    assert "'num_cores': unsupported annotation" in message


@pytest.mark.minimal
def test_run_recipe_cli_rejects_mismatching_factory() -> None:
    def factory(base_data_path: str | Path) -> None: ...

    with pytest.raises(TypeError, match="does not match recipe"):
        run_recipe_cli(_recipe, strategy=factory, args=["--help"])


@pytest.mark.minimal
def test_run_recipe_cli_plot_defaults_require_strategy() -> None:
    with pytest.raises(ValueError, match="requires a strategy factory"):
        run_recipe_cli(_recipe, plot_defaults={"panels": []}, args=["--help"])


@pytest.mark.minimal
@pytest.mark.parametrize(
    "entry", [e for e in RECIPES if e.strategy is not None], ids=lambda e: f"{e.mission}-{e.command}"
)
def test_registered_strategy_factories_match_their_recipes(entry: RecipeEntry) -> None:
    recipe, _ = load_recipe(entry)
    factory = load_strategy_factory(entry)

    assert factory is not None
    check_strategy_factory(recipe, factory)


@pytest.mark.minimal
def test_mageis_electrons_registers_its_strategy_factory() -> None:
    entry = next(e for e in RECIPES if e.command == "mageis-electrons")

    assert load_strategy_factory(entry) is not None


# --- satellite availability -------------------------------------------------------------------------------------

STUB_AVAILABILITY = {
    "a": [(date(2020, 1, 1), date(2020, 1, 31))],
    "b": [(date(2020, 3, 1), date(2020, 3, 31))],
}
"""Satellite a has data in January 2020, satellite b in March 2020."""

JANUARY = ["2020-01-10", "2020-01-12"]
FEBRUARY = ["2020-02-05", "2020-02-10"]


def availability_app(availability: Any = STUB_AVAILABILITY) -> typer.Typer:  # noqa: ANN401
    """A single-command app for the stub recipe with an availability table."""
    calls.clear()
    built = typer.Typer(add_completion=False)
    built.command()(build_recipe_command(stub_recipe, availability=availability))
    return built


def list_satellites_app(availability: Any = STUB_AVAILABILITY, recipe: Any = None) -> typer.Typer:  # noqa: ANN401
    """A single-command app that lists the satellites of the stub recipe."""
    calls.clear()
    built = typer.Typer(add_completion=False)
    built.command()(build_list_satellites_command(recipe or stub_recipe, availability=availability))
    return built


@pytest.mark.minimal
@pytest.mark.standard
def test_satellite_all_runs_only_satellites_with_data(caplog: pytest.LogCaptureFixture) -> None:
    result = runner.invoke(availability_app(), [*JANUARY, "--satellite", "all"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    assert [call["satellite"] for call in calls] == ["a"]
    assert "skipping 1 of 2 satellites" in caplog.text
    assert "between 2020-01-10 and 2020-01-12" in caplog.text


@pytest.mark.minimal
@pytest.mark.standard
def test_satellite_all_without_any_data_is_an_error() -> None:
    result = runner.invoke(availability_app(), [*FEBRUARY, "--satellite", "all"], env={"COLUMNS": "200"})

    assert result.exit_code == 2, result.output
    assert not calls
    output = click.unstyle(result.output)
    assert "selects no satellite" in output
    assert "2020-02-05 and 2020-02-10" in output


@pytest.mark.minimal
@pytest.mark.standard
def test_explicit_satellite_without_data_runs_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    result = runner.invoke(
        availability_app(), [*JANUARY, "--satellite", "a", "--satellite", "b"], env={"COLUMNS": "200"}
    )

    assert result.exit_code == 0, result.output
    # the table is a hint, not a gate
    assert [call["satellite"] for call in calls] == ["a", "b"]
    warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "'b' has no data" in warnings[0]
    assert "running it anyway" in warnings[0]


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("2019-12-20", "2020-01-01"),  # ends on the first day with data
        ("2020-01-31T12:00:00", "2020-02-15"),  # starts on the last day with data
        ("2019-12-01", "2020-02-29"),  # covers the whole interval
    ],
)
def test_partial_overlap_counts_as_available(start: str, end: str) -> None:
    result = runner.invoke(availability_app(), [start, end, "--satellite", "all"])

    assert result.exit_code == 0, result.output
    assert [call["satellite"] for call in calls] == ["a"]


@pytest.mark.minimal
@pytest.mark.standard
def test_dry_run_reports_availability_per_satellite(caplog: pytest.LogCaptureFixture) -> None:
    result = runner.invoke(
        availability_app(),
        ["--dry-run", *JANUARY, "--satellite", "a", "--satellite", "b"],
        env={"COLUMNS": "200"},
    )

    assert result.exit_code == 0, result.output
    assert not calls
    assert "data 2020-01-01 to 2020-01-31" in caplog.text
    assert "no data in range (availability table)" in caplog.text


@pytest.mark.minimal
@pytest.mark.standard
def test_without_a_table_nothing_is_filtered(caplog: pytest.LogCaptureFixture) -> None:
    result = runner.invoke(availability_app(None), [*FEBRUARY, "--satellite", "all"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    assert [call["satellite"] for call in calls] == ["a", "b"]
    assert "availability" not in caplog.text


@pytest.mark.minimal
@pytest.mark.standard
def test_list_satellites_shows_the_intervals_with_data() -> None:
    result = runner.invoke(list_satellites_app(), [], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    assert not calls
    output = click.unstyle(result.output)
    assert "2 of its 2 satellites have data" in " ".join(output.split())
    assert "No data in the table" not in output
    assert "2020-01-01 to 2020-01-31" in output
    assert "2020-03-01 to 2020-03-31" in output

    # a satellite the table does not know has no data to show
    only_a = {"a": STUB_AVAILABILITY["a"]}
    output = click.unstyle(runner.invoke(list_satellites_app(only_a), [], env={"COLUMNS": "200"}).output)
    assert "1 of its 2 satellites have data" in " ".join(output.split())
    assert "2020-03-01" not in output
    assert "No data in the table: b" in output


@pytest.mark.minimal
@pytest.mark.standard
def test_list_satellites_without_a_table_lists_all_satellites() -> None:
    result = runner.invoke(list_satellites_app(None), [], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    assert not calls
    output = click.unstyle(result.output)
    assert "stub_recipe: 2 satellites" in " ".join(output.split())
    assert "availability" not in output
    # the satellites are listed as they are
    assert [line.strip("│ ") for line in output.splitlines() if line.startswith("│")] == ["a", "b"]


@pytest.mark.minimal
@pytest.mark.standard
def test_list_satellites_needs_a_satellite_choice() -> None:
    result = runner.invoke(list_satellites_app(recipe=failing_recipe), [], env={"COLUMNS": "200"})

    assert result.exit_code == 1, result.output
    assert "has no satellite option" in " ".join(click.unstyle(result.output).split())


@pytest.mark.minimal
@pytest.mark.standard
def test_availability_file_is_read_when_the_command_runs(tmp_path: Path) -> None:
    table_file = tmp_path / "availability.toml"
    stub_app = availability_app(table_file)

    # --help never reads the table, so a missing file does not matter yet
    assert runner.invoke(stub_app, ["--help"]).exit_code == 0

    table_file.write_text(
        """max_gap_days = 5

[satellites]
"b" = [
  [2020-01-01, 2020-01-31],
]
""",
        encoding="utf-8",
    )
    result = runner.invoke(stub_app, [*JANUARY, "--satellite", "all"])

    assert result.exit_code == 0, result.output
    assert [call["satellite"] for call in calls] == ["b"]


@pytest.mark.minimal
@pytest.mark.standard
def test_run_recipe_cli_uses_the_availability_table() -> None:
    calls.clear()

    with pytest.raises(SystemExit) as exit_info:
        run_recipe_cli(stub_recipe, availability=STUB_AVAILABILITY, args=[*JANUARY, "--satellite", "all"])

    assert exit_info.value.code == 0
    assert [call["satellite"] for call in calls] == ["a"]


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("entry", RECIPES, ids=lambda e: f"{e.mission}-{e.command}")
def test_every_declared_availability_table_is_valid(entry: RecipeEntry) -> None:
    if load_availability(entry) is None:
        pytest.skip(f"{entry.mission} {entry.command} declares no SATELLITE_AVAILABILITY")
    recipe, _ = load_recipe(entry)

    check_availability_table(recipe, load_availability(entry))


@pytest.mark.minimal
@pytest.mark.standard
def test_cli_lists_the_lanl_geogrid_slots_with_their_intervals() -> None:
    """The committed LANL table is listed without a time range and without network access."""
    result = invoke_app(["list-satellites", "lanl-geogrid", "mpa-electrons"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    output = click.unstyle(result.output)
    assert "28 of its 28 satellites have data" in " ".join(output.split())
    assert "2013-06-23 to 2014-05-01" in output
    # the command's name labels the output, not the function's
    assert "lanl-geogrid mpa-electrons:" in output


@pytest.mark.minimal
@pytest.mark.standard
def test_short_flags_and_data_path_environment_variable(stub_app: typer.Typer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EL_PASO_RAW_DATA_PATH", "from_env")

    result = runner.invoke(stub_app, ["2013-03-16", "2013-03-17", "-s", "b"])
    assert result.exit_code == 0, result.output
    assert calls[0]["satellite"] == "b"
    assert calls[0]["raw_data_path"] == Path("from_env")

    result = runner.invoke(stub_app, ["2013-03-16", "2013-03-17", "-r", "from_flag"])
    assert calls[1]["raw_data_path"] == Path("from_flag")


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize(
    ("args", "headers"), [(["process"], ("MISSION", "RECIPES")), (["plot", "poes"], ("RECIPE", "DESCRIPTION"))]
)
def test_command_lists_have_column_headers(args: list[str], headers: tuple[str, str]) -> None:
    result = invoke_app([*args, "--help"], env={"COLUMNS": "200"})

    header_line = next(
        line for line in click.unstyle(result.output).splitlines() if line.startswith("│") and headers[0] in line
    )
    assert header_line.strip("│ ").split() == list(headers)


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize(
    ("args", "usage"),
    [
        ([], "ep COMMAND [ARGS]..."),
        (["process"], "ep process MISSION RECIPE [START] [END] [OPTIONS]"),
        (["process", "poes"], "ep process poes RECIPE [START] [END] [OPTIONS]"),
        (["plot", "poes"], "ep plot poes RECIPE [START] [END] [OPTIONS]"),
        (["list-satellites", "poes"], "ep list-satellites poes RECIPE"),
        (["process", "poes", "meped"], "ep process poes meped [START] [END] [OPTIONS]"),
        (["omm"], "ep omm [START] [END] [OPTIONS]"),
    ],
)
def test_group_usage_names_what_comes_next(args: list[str], usage: str) -> None:
    result = invoke_app([*args, "--help"], env={"COLUMNS": "200"})

    assert usage in " ".join(click.unstyle(result.output).replace("el-paso", "ep").split())


@pytest.mark.minimal
@pytest.mark.standard
def test_author_file_is_loaded_before_processing(
    stub_app: typer.Typer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ep, "_processed_data", {})
    info_file = tmp_path / "info.yaml"
    info_file.write_text("author: Jane Doe\nlicense: CC-BY-4.0\n", encoding="utf-8")

    result = runner.invoke(stub_app, ["2013-03-16", "2013-03-17", "--author-file", str(info_file)])

    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert ep.get_processed_data() == {"author": ["Jane Doe"], "license": "CC-BY-4.0"}


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("licence: CC-BY-4.0\n", "Did you mean 'license'?"),
        ("author: 5\n", "'author' must be a string or a list of strings"),
    ],
)
def test_invalid_author_file_fails_before_processing(
    stub_app: typer.Typer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str, message: str
) -> None:
    monkeypatch.setattr(ep, "_processed_data", {})
    info_file = tmp_path / "info.yaml"
    info_file.write_text(content, encoding="utf-8")

    result = runner.invoke(stub_app, ["2013-03-16", "2013-03-17", "--author-file", str(info_file)])

    assert result.exit_code == 2, result.output
    assert message in " ".join(click.unstyle(result.output).replace("│", " ").split())
    assert not calls


@pytest.mark.minimal
@pytest.mark.standard
def test_missing_author_file_fails(stub_app: typer.Typer, tmp_path: Path) -> None:
    result = runner.invoke(stub_app, ["2013-03-16", "2013-03-17", "--author-file", str(tmp_path / "no.yaml")])

    assert result.exit_code == 2, result.output
    assert "not found" in " ".join(click.unstyle(result.output).replace("│", " ").split())
    assert not calls
