# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of the drift loss cone of the IGRF drift shell, converted with the fields of each model, without IRBEM."""

from __future__ import annotations

import importlib

import el_paso as ep
import numpy as np
import pytest
from astropy import units as u
from el_paso.processing.magnetic_field_utils import (
    InternalFieldModel,
    IrbemInput,
    IrbemOptions,
    MagneticField,
    create_var_name,
)

# monkeypatched IRBEM calls only, so every test here is fast
pytestmark = [pytest.mark.minimal, pytest.mark.standard]

# the module name is shadowed by the function the lazy loader exports under it
cmfv = importlib.import_module("el_paso.processing.compute_magnetic_field_variables")

XGEO = ep.Variable(data=np.ones((2, 3)), original_unit=ep.units.RE)
TIME = ep.Variable(data=np.array([1.5e9, 1.5e9 + 10]), original_unit=ep.units.posixtime)


def _irbem_input(
    magnetic_field: MagneticField = MagneticField.Dip,
    internal_field_model: InternalFieldModel = InternalFieldModel.IGRF,
) -> IrbemInput:
    return IrbemInput(
        magnetic_field=magnetic_field,
        maginput={"Kp": np.zeros(2)},
        irbem_options=IrbemOptions(internal_field_model=internal_field_model),
    )


def _fields(model: str, b_calc: list[float], b_eq: list[float], b_fofl: list[float]) -> dict[str, ep.Variable]:
    return {
        f"B_Calc_{model}": ep.Variable(data=np.asarray(b_calc), original_unit=u.nT),
        f"B_Eq_{model}": ep.Variable(data=np.asarray(b_eq), original_unit=u.nT),
        # the weaker foot point is the given one, the other hemisphere's is stronger
        f"B_fofl_{model}": ep.Variable(
            data=np.column_stack([np.asarray(b_fofl), 3 * np.asarray(b_fofl)]), original_unit=u.nT
        ),
    }


@pytest.fixture
def traced(monkeypatch: pytest.MonkeyPatch) -> list[IrbemInput]:
    """Replaces the drift shell tracing by an equatorial drift loss cone of 10 degrees, recording each call."""
    calls: list[IrbemInput] = []

    def fake_get_drift_loss_cone(
        xgeo_var: ep.Variable, _time_var: ep.Variable, irbem_input: IrbemInput
    ) -> dict[str, ep.Variable]:
        calls.append(irbem_input)
        n_points = len(xgeo_var.get_data(ep.units.RE))
        field = irbem_input.magnetic_field
        return {
            # capped: every locally observable pitch angle is lost, which says nothing about B_m_crit
            create_var_name("Alpha_DLC", field): ep.Variable(
                data=np.full(n_points, np.radians(90.0)), original_unit=u.rad
            ),
            create_var_name("Alpha_DLC_Eq", field): ep.Variable(
                data=np.full(n_points, np.radians(10.0)), original_unit=u.rad
            ),
        }

    def fail(*_args: object, **_kwargs: object) -> None:
        pytest.fail("all fields must be taken from computed_vars")

    monkeypatch.setattr(cmfv.mag_utils, "get_drift_loss_cone", fake_get_drift_loss_cone, raising=False)
    for name in ("get_local_B_field", "get_magequator", "get_footpoint_atmosphere"):
        monkeypatch.setattr(cmfv.mag_utils, name, fail, raising=False)

    return calls


# B_Eq of IGRF is 100 nT, so B_m_crit = 100 / sin^2(10 deg)
B_M_CRIT = 100.0 / np.sin(np.radians(10.0)) ** 2


def _sin2_deg(value: float) -> float:
    return float(np.degrees(np.arcsin(np.sqrt(value))))


def test_b_m_crit_is_taken_from_the_equatorial_angle_and_bounded_by_the_bounce_loss_cone(
    traced: list[IrbemInput],
) -> None:
    # The second field line has a weak foot point, so its bounce loss cone exceeds the converted drift loss cone.
    computed_vars = _fields("Dip", b_calc=[500.0, 500.0], b_eq=[100.0, 100.0], b_fofl=[2 * B_M_CRIT, 600.0])

    out = cmfv._get_drift_loss_cone_of_igrf_drift_shell(XGEO, TIME, computed_vars, _irbem_input())

    assert [call.magnetic_field for call in traced] == [MagneticField.Dip]
    # not the capped local angle of the trace: B_m_crit comes from the equatorial one
    np.testing.assert_allclose(out["Alpha_DLC_Dip"].get_data(u.deg), [_sin2_deg(500 / B_M_CRIT), _sin2_deg(500 / 600)])
    np.testing.assert_allclose(out["Alpha_DLC_Eq_Dip"].get_data(u.deg), [10.0, _sin2_deg(100 / 600)])

    notes = out["Alpha_DLC_Dip"].metadata.processing_notes
    assert "IGRF field without external field" in notes
    assert "L > 5" not in notes


def test_external_field_model_converts_the_igrf_drift_shell_with_its_own_fields(traced: list[IrbemInput]) -> None:
    # T89 stretches the field: weaker at the equator than IGRF would be
    computed_vars = _fields("T89", b_calc=[480.0, 480.0], b_eq=[40.0, 40.0], b_fofl=[1e5, 1e5])
    computed_vars["B_Eq_Dip"] = ep.Variable(data=np.full(2, 100.0), original_unit=u.nT)

    out = cmfv._get_drift_loss_cone_of_igrf_drift_shell(XGEO, TIME, computed_vars, _irbem_input(MagneticField.T89))

    # the drift shell is traced in IGRF without external field, whatever model the result is converted with
    assert [call.magnetic_field for call in traced] == [MagneticField.Dip]
    dlc = out["Alpha_DLC_T89"].get_data(u.rad)
    dlc_eq = out["Alpha_DLC_Eq_T89"].get_data(u.rad)
    np.testing.assert_allclose(np.sin(dlc) ** 2, 480 / B_M_CRIT)
    np.testing.assert_allclose(np.sin(dlc_eq) ** 2, 40 / B_M_CRIT)

    # Pitch angles mapped to the equator with T89 stay on the same side of the drift loss cone.
    for local_pa in (dlc[0] - 1e-3, dlc[0] + 1e-3):
        mapped = np.asin(np.sqrt(40 / 480) * np.sin(local_pa))
        assert (mapped < dlc_eq[0]) == (local_pa < dlc[0])

    notes = out["Alpha_DLC_T89"].metadata.processing_notes
    assert "B_Calc and B_Eq of model MagneticField.T89" in notes
    assert "small deviations at L > 5" in notes


def test_drift_shells_are_traced_once_for_all_requests(traced: list[IrbemInput]) -> None:
    computed_vars = _fields("Dip", b_calc=[500.0, 500.0], b_eq=[100.0, 100.0], b_fofl=[1e5, 1e5])
    computed_vars |= _fields("T89", b_calc=[480.0, 480.0], b_eq=[40.0, 40.0], b_fofl=[1e5, 1e5])

    # as in the POES recipe: the local drift loss cone in IGRF, the equatorial one in the recipe's field model
    for var_type, magnetic_field in (("Alpha_DLC", MagneticField.Dip), ("Alpha_DLC_Eq", MagneticField.T89)):
        computed_vars |= cmfv._get_result(
            var_type,
            XGEO,
            TIME,
            None,  # ty: ignore[invalid-argument-type]
            None,  # ty: ignore[invalid-argument-type]
            computed_vars,
            _irbem_input(magnetic_field),
            "electron",
        )

    assert len(traced) == 1
    np.testing.assert_allclose(np.sin(computed_vars["Alpha_DLC_Dip"].get_data(u.rad)) ** 2, 500 / B_M_CRIT)
    np.testing.assert_allclose(np.sin(computed_vars["Alpha_DLC_Eq_T89"].get_data(u.rad)) ** 2, 40 / B_M_CRIT)


@pytest.mark.parametrize("magnetic_field", [MagneticField.Dip, MagneticField.T89])
def test_other_internal_field_models_are_traced_in_the_requested_model(
    traced: list[IrbemInput], magnetic_field: MagneticField
) -> None:
    irbem_input = _irbem_input(magnetic_field, InternalFieldModel.CENTERED_DIPOLE)

    out = cmfv._get_result(
        "Alpha_DLC",
        XGEO,
        TIME,
        None,  # ty: ignore[invalid-argument-type]
        None,  # ty: ignore[invalid-argument-type]
        {},
        irbem_input,
        "electron",
    )

    assert traced == [irbem_input]
    # the traced values themselves, not converted through B_m_crit
    np.testing.assert_allclose(out[create_var_name("Alpha_DLC", magnetic_field)].get_data(u.deg), 90.0)
