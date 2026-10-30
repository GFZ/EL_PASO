# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import el_paso as ep
import irbem
import numpy as np
import pytest
from astropy import units as u

mag_field_list = ["Dip", "OP77", "T89", "T01s", "TS04"]


@pytest.mark.minimal
@pytest.mark.parametrize("mag_field", mag_field_list)
@pytest.mark.standard
def test_magnetic_field(mag_field: Literal["T89", "OP77", "TS04", "T01s"]):

    true_data = {
        "Dip": (110.12, 110.12, 110.12),
        "OP77": (92.3, 97.27, 106.77),
        "T89": (82.31, 90.91, 96.11),
        "T01s": (35.51, 93.21, 170.67),
        "TS04": (26.55, 91.12, 155.83),
    }

    start_time = datetime(2024, 5, 10, 16, tzinfo=timezone.utc)
    end_time = datetime(2024, 5, 11, 0, tzinfo=timezone.utc)

    time_list: list[float] = []
    curr_time = start_time

    while curr_time <= end_time:
        time_list.append(curr_time.timestamp())
        curr_time += timedelta(minutes=30)

    time_var = ep.Variable(data=np.asarray(time_list), original_unit=ep.units.posixtime)

    xgeo_data = np.tile(np.array([0, 6.6, 0]), (len(time_var.get_data()), 1))
    xgeo_var = ep.Variable(data=xgeo_data, original_unit=ep.units.RE)

    variables_to_compute: ep.processing.VariableRequest = [
        ("B_Calc", mag_field),
    ]

    magnetic_field_variables = ep.processing.compute_magnetic_field_variables(
        time_var=time_var,
        xgeo_var=xgeo_var,
        variables_to_compute=variables_to_compute,
        irbem_options=irbem.IrbemOptions(),
        num_cores=12,
    )

    mag_field_data = magnetic_field_variables["B_Calc_" + mag_field].get_data("nT")
    min_value = np.round(mag_field_data.min(), 2)
    mean_value = np.round(mag_field_data.mean(), 2)
    max_value = np.round(mag_field_data.max(), 2)

    assert min_value == true_data[mag_field][0]
    assert mean_value == true_data[mag_field][1]
    assert max_value == true_data[mag_field][2]


@pytest.mark.minimal
@pytest.mark.standard
def test_mlt_mlt_eq_equal():

    start_time = datetime(2024, 5, 10, 16, tzinfo=timezone.utc)
    time_var = ep.Variable(data=np.asarray([start_time.timestamp()]), original_unit=ep.units.posixtime)

    xgeo_data = np.array([[0, 6.6, 0]])
    xgeo_var = ep.Variable(data=xgeo_data, original_unit=ep.units.RE)

    variables_to_compute: ep.processing.VariableRequest = [
        ("MLT", "OP77"),
        ("MLT_Eq", "OP77"),
    ]

    magnetic_field_variables = ep.processing.compute_magnetic_field_variables(
        time_var=time_var,
        xgeo_var=xgeo_var,
        variables_to_compute=variables_to_compute,
        irbem_options=irbem.IrbemOptions(),
        num_cores=12,
    )

    mlt = np.round(magnetic_field_variables["MLT_OP77"].get_data())
    mlt_eq = np.round(magnetic_field_variables["MLT_Eq_OP77"].get_data())
    assert mlt == mlt_eq


def _leo_request(lat_lon_deg: list[tuple[float, float]]) -> tuple[ep.Variable, ep.Variable]:
    """Time and position variables for points at 500 km altitude, given as geocentric latitude and longitude."""
    radius = 1 + 500 / 6371.2
    lat, lon = np.radians(np.asarray(lat_lon_deg)).T
    x_geo = np.column_stack(
        [radius * np.cos(lat) * np.cos(lon), radius * np.cos(lat) * np.sin(lon), radius * np.sin(lat)]
    )

    epoch = datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp()
    time_var = ep.Variable(data=np.full(len(x_geo), epoch), original_unit=ep.units.posixtime)
    xgeo_var = ep.Variable(data=x_geo, original_unit=ep.units.RE)

    return time_var, xgeo_var


LOSS_CONE_REQUEST: ep.processing.VariableRequest = [
    ("Alpha_LC", "Dip"),
    ("Alpha_LC_Eq", "Dip"),
    ("Alpha_DLC", "Dip"),
    ("Alpha_DLC_Eq", "Dip"),
]


@pytest.mark.minimal
@pytest.mark.standard
def test_drift_loss_cone_equals_bounce_loss_cone_in_centred_dipole():
    # With no South Atlantic Anomaly, every longitude on a drift shell has the same foot point field, so nothing
    # mirrors lower anywhere else on the drift than it does locally: the two loss cones coincide.
    time_var, xgeo_var = _leo_request([(-40, -20), (-33, 10), (55, 100), (-55, 150)])
    irbem_options = irbem.IrbemOptions(
        drift_shell_resolution=1,
        internal_field_model=irbem.InternalFieldModel.CENTERED_DIPOLE,
    )

    out = ep.processing.compute_magnetic_field_variables(
        time_var, xgeo_var, LOSS_CONE_REQUEST, irbem_options, num_cores=4, cache_dir=None
    )

    # Both hemispheres' foot points of a centred dipole field line have the same field strength.
    lc_eq = out["Alpha_LC_Eq_Dip"].get_data("deg")
    assert lc_eq.shape == (4, 2)
    np.testing.assert_allclose(lc_eq[:, 0], lc_eq[:, 1], rtol=1e-3)

    # half the default bisection tolerance of 0.1 degrees, plus a little slack
    np.testing.assert_allclose(
        out["Alpha_DLC_Eq_Dip"].get_data("deg"), np.fmax.reduce(lc_eq, axis=1), rtol=0, atol=0.06
    )


@pytest.mark.standard  # traces drift shells, too slow for the minimal tests
def test_drift_loss_cone_in_igrf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # No lookup table in an empty model data path, so the drift loss cone is traced at every point.
    monkeypatch.setenv("EL_PASO_MODEL_DATA_PATH", str(tmp_path))

    # Two points under the South Atlantic Anomaly and two well away from it.
    time_var, xgeo_var = _leo_request([(-40, -20), (-33, 10), (55, 100), (-55, 150)])
    irbem_options = irbem.IrbemOptions(drift_shell_resolution=1)

    out = ep.processing.compute_magnetic_field_variables(
        time_var, xgeo_var, LOSS_CONE_REQUEST, irbem_options, num_cores=4, cache_dir=None
    )

    dlc = out["Alpha_DLC_Dip"].get_data("deg")
    dlc_eq = out["Alpha_DLC_Eq_Dip"].get_data("deg")
    # one bounce loss cone per hemisphere; particles are lost within a bounce inside either, i.e. the larger one
    assert out["Alpha_LC_Dip"].get_data("deg").shape == (4, 2)
    lc = np.fmax.reduce(out["Alpha_LC_Dip"].get_data("deg"), axis=1)
    lc_eq = np.fmax.reduce(out["Alpha_LC_Eq_Dip"].get_data("deg"), axis=1)

    assert np.isfinite(dlc).all()
    assert np.isfinite(dlc_eq).all()

    # The drift loss cone can never be narrower than the bounce loss cone, in either frame. Where the two are
    # equal by definition they come from different code paths, so allow for round-off.
    assert (dlc >= lc - 1e-6).all()
    assert (dlc_eq >= lc_eq - 1e-6).all()
    assert (dlc <= 90).all()

    # Under the anomaly the local field line is already the weakest on the drift shell, so part of the locally
    # observable distribution is stably trapped. Away from it, all of it drifts into the anomaly and is lost.
    assert (dlc[:2] < 80).all()
    np.testing.assert_allclose(dlc[2:], 90)
    # There, a quasi-trapped band separates the two cones: at least 0.2 deg wide at these points, which is well
    # clear of the +-0.05 deg the bisection resolves the drift loss cone to.
    assert (dlc_eq[2:] - lc_eq[2:] > 0.2).all()


@pytest.mark.minimal
@pytest.mark.standard
def test_lm_keeps_magnitude_of_flagged_values():
    # IRBEM negates Lm when the mirror point is in the loss cone, but the magnitude still names the drift shell,
    # so L_m keeps it instead of turning it into NaN.
    # The far mirror points of the first three positions lie at 0.86 to 0.88 RE, well below the surface. Those of the
    # last two lie above it.
    time_var, xgeo_var = _leo_request([(25, -60), (40, -15), (55, -15), (55, 100), (-40, -20)])
    irbem_options = irbem.IrbemOptions(lstar_quantity=irbem.LstarQuantity.NONE)

    x_geo = xgeo_var.get_data(ep.units.RE)
    raw_lm = (
        irbem.MagFields(kext=0, sysaxes=ep.IRBEM_SYSAXIS_GEO, options=irbem_options)
        .make_lstar_shell_splitting(
            [datetime.fromtimestamp(t, tz=timezone.utc) for t in time_var.get_data(ep.units.posixtime)],
            {"x1": x_geo[:, 0], "x2": x_geo[:, 1], "x3": x_geo[:, 2]},
            {"Kp": np.zeros(len(x_geo))},
            alpha=[90.0],
        )
        .lm[0]
    )
    np.testing.assert_array_equal(raw_lm < 0, [True, True, True, False, False])

    out = ep.processing.compute_magnetic_field_variables(
        time_var,
        xgeo_var,
        [("L_m", "Dip")],
        irbem_options,
        num_cores=4,
        pa_local_var=ep.Variable(data=np.full((len(x_geo), 1), 90.0), original_unit=u.deg),
        cache_dir=None,
    )

    np.testing.assert_allclose(out["L_m_Dip"].get_data()[:, 0], np.abs(raw_lm))


@pytest.mark.standard  # traces drift shells for the IRBEM reference, too slow for the minimal tests
def test_loss_cone_uses_weaker_foot_point():
    # A particle is lost if it mirrors below 100 km in either hemisphere, so Alpha_LC is set by the weaker of the two
    # foot point fields. IRBEM's drift_loss_cone computes the same bounce loss cone independently, in Fortran.
    # The first two points lie on field lines whose southern end is in the South Atlantic Anomaly, where the weaker
    # foot point field is below the local one and the whole locally observed distribution is inside the loss cone.
    time_var, xgeo_var = _leo_request([(20, -60), (40, -60), (55, 100), (-40, -20), (-55, 150)])
    irbem_options = irbem.IrbemOptions(drift_shell_resolution=1)

    out = ep.processing.compute_magnetic_field_variables(
        time_var,
        xgeo_var,
        [("Alpha_LC", "Dip"), ("Alpha_LC_Eq", "Dip")],
        irbem_options,
        num_cores=4,
        cache_dir=None,
    )

    x_geo = xgeo_var.get_data(ep.units.RE)
    reference = irbem.MagFields(kext=0, sysaxes=ep.IRBEM_SYSAXIS_GEO, options=irbem_options).drift_loss_cone(
        [datetime.fromtimestamp(t, tz=timezone.utc) for t in time_var.get_data(ep.units.posixtime)],
        {"x1": x_geo[:, 0], "x2": x_geo[:, 1], "x3": x_geo[:, 2]},
        {"Kp": np.zeros(len(x_geo))},
    )

    # one value per magnetic hemisphere (north, south); the larger one belongs to the weaker foot point
    lc = out["Alpha_LC_Dip"].get_data(u.deg)
    lc_eq = out["Alpha_LC_Eq_Dip"].get_data(u.deg)
    assert lc.shape == lc_eq.shape == (5, 2)

    np.testing.assert_allclose(np.fmax.reduce(lc, axis=1), reference.alpha_blc_loc, rtol=0, atol=1e-4)
    np.testing.assert_allclose(np.fmax.reduce(lc_eq, axis=1), reference.alpha_blc_eq, rtol=0, atol=1e-4)
    # only the southern end, in the anomaly, takes the whole locally observed distribution
    np.testing.assert_allclose(lc[:2, 1], 90)
    assert (lc[:2, 0] < 90).all()


def _inner_magnetosphere_request() -> tuple[ep.Variable, ep.Variable]:
    """Time and position variables for points at 3 Earth radii, at several latitudes (degrees)."""
    radius = 3.0
    lat = np.radians([0.0, 10.0, -20.0, 30.0])
    lon = np.radians([0.0, 90.0, 180.0, 270.0])
    x_geo = np.column_stack(
        [radius * np.cos(lat) * np.cos(lon), radius * np.cos(lat) * np.sin(lon), radius * np.sin(lat)]
    )
    epoch = datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp()
    time_var = ep.Variable(data=np.full(len(x_geo), epoch), original_unit=ep.units.posixtime)
    xgeo_var = ep.Variable(data=x_geo, original_unit=ep.units.RE)
    return time_var, xgeo_var


def _gyrofrequency(b_nt: np.ndarray) -> np.ndarray:
    # e * B / (2 * pi * m_e) is about 28 Hz per nT
    return 1.602176634e-19 * b_nt * 1e-9 / (2 * np.pi * 9.1093837015e-31)


@pytest.mark.minimal
@pytest.mark.standard
def test_electron_gyrofrequency_from_modelled_field():
    time_var, xgeo_var = _inner_magnetosphere_request()

    out = ep.processing.compute_magnetic_field_variables(
        time_var,
        xgeo_var,
        [("f_ce", "Dip"), ("f_ce_Eq", "Dip"), ("B_Calc", "Dip"), ("B_Eq", "Dip")],
        irbem.IrbemOptions(),
        num_cores=2,
        cache_dir=None,
    )

    f_ce = out["f_ce_Dip"].get_data(u.Hz)
    f_ce_eq = out["f_ce_Eq_Dip"].get_data(u.Hz)

    np.testing.assert_allclose(f_ce, _gyrofrequency(out["B_Calc_Dip"].get_data(u.nT)), rtol=1e-6)
    np.testing.assert_allclose(f_ce_eq, _gyrofrequency(out["B_Eq_Dip"].get_data(u.nT)), rtol=1e-6)
    # The field is weakest at the magnetic equator of a field line.
    assert (f_ce_eq <= f_ce * (1 + 1e-6)).all()
    # About 30 kHz for the point near the equator at 3 Earth radii (B ~ 30000 nT / 27, at 28 Hz per nT).
    assert 20e3 < f_ce_eq[0] < 40e3


@pytest.mark.standard
@pytest.mark.parametrize("variable", ["f_ce", "f_ce_Eq"])
def test_electron_gyrofrequency_computes_the_field_it_needs(variable: str):
    # Requested alone, f_ce must compute B_Calc (and f_ce_Eq must compute B_Eq) itself.
    time_var, xgeo_var = _inner_magnetosphere_request()

    out = ep.processing.compute_magnetic_field_variables(
        time_var, xgeo_var, [(variable, "Dip")], irbem.IrbemOptions(), num_cores=1, cache_dir=None
    )

    f_ce = out[f"{variable}_Dip"]
    assert f_ce.metadata.unit == u.Hz
    assert np.isfinite(f_ce.get_data()).all()
    assert "gyrofrequency" in f_ce.metadata.processing_notes


@pytest.mark.minimal
@pytest.mark.standard
def test_mirror_point_field_follows_from_local_pitch_angle():
    # Conservation of the first invariant along the field line: B_mirr = B_local / sin^2(alpha_local), in any field.
    time_var, xgeo_var = _inner_magnetosphere_request()
    pitch_angles_deg = np.array([90.0, 60.0, 45.0, 30.0])
    pa_local_var = ep.Variable(data=np.tile(pitch_angles_deg, (4, 1)), original_unit=u.deg)

    out = ep.processing.compute_magnetic_field_variables(
        time_var,
        xgeo_var,
        [("B_mirr", "Dip"), ("B_Calc", "Dip")],
        irbem.IrbemOptions(),
        num_cores=2,
        pa_local_var=pa_local_var,
        cache_dir=None,
    )

    b_mirr = out["B_mirr_Dip"].get_data(u.nT)
    b_local = out["B_Calc_Dip"].get_data(u.nT)

    assert b_mirr.shape == (4, 4)
    expected = b_local[:, np.newaxis] / np.sin(np.radians(pitch_angles_deg))[np.newaxis, :] ** 2
    np.testing.assert_allclose(b_mirr, expected, rtol=1e-3)
