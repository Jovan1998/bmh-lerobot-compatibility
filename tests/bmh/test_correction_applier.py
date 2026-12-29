"""`CorrectionApplier`: the correction offsets as the last step before the servos (stdlib only)."""

import math

import pytest

from bmh.policy_client.correction import CorrectionApplier

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"]
CONTROLLED = [f"{side}_{m}.pos" for side in ("left", "right") for m in ARM]
HEAD = ["left_head_pan.pos", "left_head_tilt.pos"]
PAN = "left_shoulder_pan.pos"
GRIP = "right_gripper.pos"


def _applier(slew: float = 10.0, cap: float = 8.0) -> CorrectionApplier:
    return CorrectionApplier(CONTROLLED, slew_per_tick=slew, max_offset=cap)


def _action(value: float = 10.0) -> dict[str, float]:
    return dict.fromkeys(CONTROLLED + HEAD, value)


def _glide(applier: CorrectionApplier, ticks: int, key: str = PAN) -> list[float]:
    out = []
    for _ in range(ticks):
        applier.step()
        out.append(round(applier.applied[key], 6))
    return out


def test_a_zero_offset_sends_the_action_bit_identical():
    applier = _applier()
    action = dict.fromkeys(CONTROLLED + HEAD, 0.1 + 0.2)  # values with float residue
    applier.set_plan([{}], 10)
    applier.step()
    out = applier.apply(action)
    assert out == action and out is not action
    assert all(out[k].hex() == action[k].hex() for k in action)


def test_one_point_arrives_on_its_due_tick():
    applier = _applier()
    applier.set_plan([{PAN: 1.0}], ticks_per_point=4, seq=7)
    assert _glide(applier, 6) == [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]
    assert applier.seq == 7 and applier.target[PAN] == 1.0


def test_two_points_arrive_on_their_due_ticks():
    applier = _applier()
    applier.set_plan([{PAN: 1.0}, {PAN: -1.0}], ticks_per_point=2)
    assert _glide(applier, 5) == [0.5, 1.0, 0.0, -1.0, -1.0]


def test_fractional_ticks_per_point():
    applier = _applier()
    applier.set_plan([{PAN: 3.0}, {PAN: 3.0}], ticks_per_point=1.5)  # refetch 3, 2 points
    values = _glide(applier, 3)
    assert values[0] == pytest.approx(2.0) and values[-1] == 3.0


def test_an_early_swap_continues_from_the_applied_offset():
    applier = _applier()
    applier.set_plan([{PAN: 2.0}], ticks_per_point=4)
    assert _glide(applier, 2) == [0.5, 1.0]
    applier.set_plan([{PAN: 0.0}], ticks_per_point=4)  # the next chunk came early
    assert _glide(applier, 4) == [0.75, 0.5, 0.25, 0.0]  # no jump back to the old start


def test_the_slew_bounds_every_tick():
    applier = _applier(slew=0.15)
    applier.set_plan([{PAN: 1.0}], ticks_per_point=2)
    values = _glide(applier, 8)
    assert values[:3] == [0.15, 0.3, 0.45]
    assert max(b - a for a, b in zip([0.0] + values, values, strict=False)) <= 0.15 + 1e-9
    assert values[-1] == 1.0  # it gets there, late


def test_offsets_are_clamped_to_the_cap():
    applier = _applier(cap=3.0)
    applier.set_plan([{PAN: 9.0, GRIP: -9.0}], ticks_per_point=1)
    applier.step()
    assert applier.applied[PAN] == 3.0 and applier.applied[GRIP] == -3.0


def test_the_head_is_never_corrected_and_missing_keys_are_zero():
    applier = _applier()
    applier.set_plan([{"left_head_pan.pos": 5.0, PAN: 1.0}], ticks_per_point=1)
    applier.step()
    out = applier.apply(_action())
    assert out["left_head_pan.pos"] == 10.0 and out[PAN] == 11.0
    assert out["left_elbow_flex.pos"] == 10.0
    assert "left_head_pan.pos" not in applier.applied


@pytest.mark.parametrize("bad", [math.nan, math.inf, "1", True, None])
def test_a_non_finite_plan_is_rejected_and_the_old_one_stays(bad):
    applier = _applier()
    applier.set_plan([{PAN: 1.0}], ticks_per_point=1, seq=3)
    with pytest.raises(ValueError):
        applier.set_plan([{PAN: bad}], ticks_per_point=1, seq=4)
    applier.step()
    assert applier.applied[PAN] == 1.0 and applier.seq == 3


def test_a_plan_has_one_or_two_points():
    applier = _applier()
    for points in ([], [{}, {}, {}]):
        with pytest.raises(ValueError):
            applier.set_plan(points, 1)
    with pytest.raises(ValueError):
        applier.set_plan([{}], 0)


def test_reset_is_immediate_and_release_glides():
    applier = _applier(slew=0.5)
    applier.set_plan([{PAN: 2.0}], ticks_per_point=1, seq=9)
    _glide(applier, 4)
    applier.release()
    assert _glide(applier, 2) == [1.5, 1.0]
    applier.reset()
    assert applier.applied[PAN] == 0.0 and applier.seq == 0 and applier.target[PAN] == 0.0
    applier.step()  # no plan: nothing moves
    assert applier.applied[PAN] == 0.0


def test_gripper_commands_stay_in_range():
    applier = _applier()
    applier.set_plan([{GRIP: 5.0, "left_gripper.pos": -5.0}], ticks_per_point=1)
    applier.step()
    out = applier.apply({GRIP: 98.0, "left_gripper.pos": 2.0, PAN: -170.0})
    assert out[GRIP] == 100.0 and out["left_gripper.pos"] == 0.0 and out[PAN] == -170.0


def test_apply_does_not_mutate_its_input():
    applier = _applier()
    applier.set_plan([{PAN: 1.0}], ticks_per_point=1)
    applier.step()
    action = _action()
    applier.apply(action)
    assert action == _action()


def test_report_and_max_abs():
    applier = _applier()
    applier.set_plan([{PAN: -2.0}], ticks_per_point=2)
    applier.step()
    report = applier.report()
    assert report["offset"][PAN] == -1.0 and report["target"][PAN] == -2.0
    assert applier.max_abs() == 1.0
    assert set(report["offset"]) == set(CONTROLLED)
