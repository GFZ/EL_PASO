# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

import importlib
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import el_paso as ep
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest


@pytest.mark.minimal
@pytest.mark.standard
def test_calculate_w_parameters() -> None:
    start_time = datetime(2015, 3, 17, 0, 0, tzinfo=timezone.utc)
    end_time = start_time + timedelta(days=1)

    w_vars = ep.load_indices_solar_wind_parameters(start_time, end_time, ["W_params"], w_parameter_method="Calculation")

    true_max_values = [6.94, 7.36, 5.64, 15.9, 8.71, 42.95]

    w_params = w_vars["W_params"][0].get_data()
    assert w_params.shape[1] == 6

    for i in range(6):
        assert np.max(w_params[:, i]) == pytest.approx(true_max_values[i], abs=0.05)


@pytest.mark.minimal
@pytest.mark.standard
def test_fill_sw_controls_gap_filling_for_high_res_omni_params(monkeypatch: pytest.MonkeyPatch) -> None:
    load_sw_module = importlib.import_module("el_paso.load_indices_solar_wind_parameters")

    idx = pd.date_range("2020-01-01", periods=5, freq="h", tz="UTC")
    raw_df = pd.DataFrame({"pdyn": [np.nan, 1.0, np.nan, 3.0, np.nan]}, index=idx)

    monkeypatch.setattr(load_sw_module, "_cache_omni_high_res", lambda *args, **kwargs: raw_df.copy())

    start_time = datetime(2020, 1, 1, 0, 0, tzinfo=timezone.utc)
    end_time = datetime(2020, 1, 1, 5, 0, tzinfo=timezone.utc)

    filled = ep.load_indices_solar_wind_parameters(start_time, end_time, ["Pdyn"], fill_sw=True)
    data_filled = filled["Pdyn"][0].get_data()
    assert not np.any(np.isnan(data_filled))
    assert data_filled[0] == pytest.approx(1.0)  # back-filled from index 1
    assert data_filled[2] == pytest.approx(2.0)  # interior gap linearly interpolated
    assert data_filled[-1] == pytest.approx(3.0)  # held forward by interpolate() itself

    unfilled = ep.load_indices_solar_wind_parameters(start_time, end_time, ["Pdyn"], fill_sw=False)
    data_unfilled = unfilled["Pdyn"][0].get_data()
    assert np.isnan(data_unfilled[0])  # the leading gap is left unfilled
    assert np.isnan(data_unfilled[2])  # the interior gap is also left unfilled
    assert np.isnan(data_unfilled[-1])  # the trailing gap is also left unfilled


@pytest.mark.visual
def test_w_parameters_comparison(skip_if_unreachable: Callable[..., None]) -> None:
    skip_if_unreachable("https://geo.phys.spbu.ru")

    start_time = datetime(2015, 3, 17, 0, 0, tzinfo=timezone.utc)
    end_time = start_time + timedelta(days=1)

    w_vars_calc = ep.load_indices_solar_wind_parameters(
        start_time, end_time, ["W_params"], w_parameter_method="Calculation"
    )

    w_params_calc = w_vars_calc["W_params"][0].get_data().astype(np.float64)
    time_var = w_vars_calc["W_params"][1]

    w_vars_website = ep.load_indices_solar_wind_parameters(
        start_time, end_time, ["W_params"], target_time_variable=time_var, w_parameter_method="TsyWebsite"
    )

    w_params_website = w_vars_website["W_params"].get_data().astype(np.float64)

    assert w_params_calc.shape == w_params_website.shape

    _, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    axes = axes.flatten()

    for i in range(6):
        axes[i].plot(w_params_calc[:, i], label=f"W{i} calc", linestyle="--", marker="o")
        axes[i].plot(w_params_website[:, i], label=f"W{i} website", linestyle="-", marker="x")
        axes[i].set_title(f"Comparison: W{i}")
        axes[i].set_ylabel("Value")
        axes[i].legend()
        axes[i].grid()

    axes[-1].set_xlabel("Index")
    plt.tight_layout()
    plt.savefig(f"{Path(__file__).parent / 'test_w_parameters_comparison.png'}")


# ── W parameters from Tsyganenko's website (download mocked) ──────────────────


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text

    def raise_for_status(self) -> None:
        pass


def _tsyganenko_file(year: int, day: int, rows: list[tuple[int, int, list[float]]]) -> str:
    """Build a TS05 input file: columns 0-3 are year, day, hour, minute; columns 17-22 are W1-W6."""
    lines = []
    for hour, minute, w_values in rows:
        filler = [99.0] * 13  # columns 4-16 (OMNI values not read by el_paso)
        columns = [year, day, hour, minute, *filler, *w_values]
        lines.append(" ".join(str(c) for c in columns))
    return "\n".join(lines) + "\n"


def _mock_tsyganenko_website(monkeypatch: pytest.MonkeyPatch, files: dict[int, str]) -> list[str]:
    load_sw_module = importlib.import_module("el_paso.load_indices_solar_wind_parameters")
    requested_urls: list[str] = []

    def fake_get(url: str, **_kwargs: object) -> _FakeResponse:
        requested_urls.append(url)
        year = int(url.rsplit("/", 1)[1][:4])
        return _FakeResponse(files[year])

    monkeypatch.setattr(load_sw_module.requests, "get", fake_get)
    return requested_urls


def _posix_time_variable(*times: datetime) -> ep.Variable:
    return ep.Variable(data=np.array([t.timestamp() for t in times]), original_unit=ep.units.posixtime)


@pytest.mark.minimal
@pytest.mark.standard
def test_w_parameters_from_tsyganenko_website_are_interpolated_to_target_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 2015-03-17 is day 76
    w_at_0000 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    w_at_0005 = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    files = {2015: _tsyganenko_file(2015, 76, [(0, 0, w_at_0000), (0, 5, w_at_0005)])}
    requested_urls = _mock_tsyganenko_website(monkeypatch, files)

    start_time = datetime(2015, 3, 17, 0, 0, tzinfo=timezone.utc)
    time_var = _posix_time_variable(start_time, start_time + timedelta(minutes=2, seconds=30))

    w_vars = ep.load_indices_solar_wind_parameters(
        start_time,
        start_time + timedelta(minutes=5),
        ["W_params"],
        target_time_variable=time_var,
        w_parameter_method="TsyWebsite",
    )

    w_params = w_vars["W_params"].get_data()
    assert w_params.shape == (2, 6)
    np.testing.assert_allclose(w_params[0], w_at_0000)
    np.testing.assert_allclose(w_params[1], [2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    assert requested_urls == ["https://geo.phys.spbu.ru/~tsyganenko/models/ts05/2015_OMNI_5m_with_TS05_variables.dat"]


@pytest.mark.standard
def test_w_parameters_from_tsyganenko_website_span_two_years(monkeypatch: pytest.MonkeyPatch) -> None:
    files = {
        2014: _tsyganenko_file(2014, 365, [(23, 55, [1.0] * 6)]),
        2015: _tsyganenko_file(2015, 1, [(0, 0, [2.0] * 6)]),
    }
    requested_urls = _mock_tsyganenko_website(monkeypatch, files)

    t_2014 = datetime(2014, 12, 31, 23, 55, tzinfo=timezone.utc)
    t_2015 = datetime(2015, 1, 1, 0, 0, tzinfo=timezone.utc)

    w_vars = ep.load_indices_solar_wind_parameters(
        t_2014,
        t_2015,
        ["W_params"],
        target_time_variable=_posix_time_variable(t_2014, t_2015),
        w_parameter_method="TsyWebsite",
    )

    np.testing.assert_allclose(w_vars["W_params"].get_data(), [[1.0] * 6, [2.0] * 6])
    assert [url.rsplit("/", 1)[1][:4] for url in requested_urls] == ["2014", "2015"]


@pytest.mark.standard
def test_w_parameters_from_tsyganenko_website_reject_years_after_2023() -> None:
    t = datetime(2024, 1, 1, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="only available until 2023"):
        ep.load_indices_solar_wind_parameters(
            t, t, ["W_params"], target_time_variable=_posix_time_variable(t), w_parameter_method="TsyWebsite"
        )


@pytest.mark.standard
def test_w_parameters_from_tsyganenko_website_require_target_time_variable() -> None:
    t = datetime(2015, 1, 1, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="target_time_variable"):
        ep.load_indices_solar_wind_parameters(t, t, ["W_params"], w_parameter_method="TsyWebsite")
