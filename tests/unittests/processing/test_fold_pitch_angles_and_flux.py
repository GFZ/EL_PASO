# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import el_paso as ep
import numpy as np
import pytest
from astropy import units as u


def _make_vars(pitch_angles: np.ndarray) -> tuple[ep.Variable, ep.Variable]:
    n_time, n_pa = pitch_angles.shape
    flux = np.ones((n_time, 2, n_pa))
    return ep.Variable(original_unit=u.dimensionless_unscaled, data=flux), ep.Variable(
        original_unit=u.deg, data=pitch_angles
    )


@pytest.mark.minimal
@pytest.mark.standard
def test_fold_constant_pitch_angles() -> None:
    pa = np.tile(np.array([[30.0, 60.0, 120.0, 150.0]]), (3, 1))
    flux_var, pa_var = _make_vars(pa)

    ep.processing.fold_pitch_angles_and_flux(flux_var, pa_var)

    assert np.allclose(pa_var.get_data(u.deg), np.tile([30.0, 60.0], (3, 1)))
    assert flux_var.get_data().shape == (3, 2, 2)


@pytest.mark.minimal
@pytest.mark.standard
def test_fold_constant_pitch_angles_with_nan() -> None:
    pa = np.tile(np.array([[30.0, np.nan, 150.0]]), (3, 1))
    flux_var, pa_var = _make_vars(pa)

    ep.processing.fold_pitch_angles_and_flux(flux_var, pa_var)

    assert flux_var.get_data().shape == (3, 2, 1)


@pytest.mark.minimal
@pytest.mark.standard
def test_fold_raises_for_time_varying_pitch_angles() -> None:
    pa = np.array([[30.0, 60.0, 120.0], [31.0, 60.0, 120.0], [30.0, 60.0, 120.0]])
    flux_var, pa_var = _make_vars(pa)

    with pytest.raises(ValueError, match="do not change in time"):
        ep.processing.fold_pitch_angles_and_flux(flux_var, pa_var)


@pytest.mark.standard
def test_fold_raises_for_mismatched_time_dimensions() -> None:
    flux_var = ep.Variable(original_unit=u.dimensionless_unscaled, data=np.ones((4, 2, 2)))
    pa_var = ep.Variable(original_unit=u.deg, data=np.tile([[30.0, 150.0]], (3, 1)))

    with pytest.raises(ValueError, match="Size of time dimensions"):
        ep.processing.fold_pitch_angles_and_flux(flux_var, pa_var)


@pytest.mark.standard
def test_fold_raises_for_mismatched_pitch_angle_dimensions() -> None:
    flux_var = ep.Variable(original_unit=u.dimensionless_unscaled, data=np.ones((3, 2, 3)))
    pa_var = ep.Variable(original_unit=u.deg, data=np.tile([[30.0, 150.0]], (3, 1)))

    with pytest.raises(ValueError, match="Dimension mismatch"):
        ep.processing.fold_pitch_angles_and_flux(flux_var, pa_var)


@pytest.mark.standard
def test_fold_averages_mirrored_pitch_angles_and_saves_a_statistic_plot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fluxes at alpha and 180 - alpha are averaged; the statistic plot goes into the working directory."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)

    pa = np.tile(np.array([[30.0, 60.0, 120.0, 150.0]]), (3, 1))
    flux = np.empty((3, 2, 4))
    flux[:, :, 0], flux[:, :, 1], flux[:, :, 2], flux[:, :, 3] = 1.0, 2.0, 4.0, 3.0
    flux_var = ep.Variable(original_unit=u.dimensionless_unscaled, data=flux)
    pa_var = ep.Variable(original_unit=u.deg, data=pa)

    ep.processing.fold_pitch_angles_and_flux(flux_var, pa_var, produce_statistic_plot=True)

    np.testing.assert_allclose(flux_var.get_data()[:, :, 0], 2.0)  # 30 and 150 deg
    np.testing.assert_allclose(flux_var.get_data()[:, :, 1], 3.0)  # 60 and 120 deg
    assert (tmp_path / "folded_pitch_angle_statistics.png").exists()
