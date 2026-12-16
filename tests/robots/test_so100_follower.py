#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import time
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest

from lerobot.robots.so_follower import (
    SO100Follower,
    SO100FollowerConfig,
)


def _make_bus_mock() -> MagicMock:
    """Return a bus mock with just the attributes used by the robot."""
    bus = MagicMock(name="FeetechBusMock")
    bus.is_connected = False

    def _connect():
        bus.is_connected = True

    def _disconnect(_disable=True):
        bus.is_connected = False

    bus.connect.side_effect = _connect
    bus.disconnect.side_effect = _disconnect

    @contextmanager
    def _dummy_cm(*_args, **_kwargs):
        yield

    bus.torque_disabled.side_effect = _dummy_cm

    return bus


@contextmanager
def _patched_follower(calibration_dir, **cfg_kwargs):
    bus_mock = _make_bus_mock()

    def _bus_side_effect(*_args, **kwargs):
        bus_mock.motors = kwargs["motors"]
        motors_order: list[str] = list(bus_mock.motors)

        bus_mock.sync_read.return_value = {motor: idx for idx, motor in enumerate(motors_order, 1)}
        bus_mock.sync_write.return_value = None
        bus_mock.write.return_value = None
        bus_mock.disable_torque.return_value = None
        bus_mock.enable_torque.return_value = None
        bus_mock.is_calibrated = True
        return bus_mock

    with (
        patch(
            "lerobot.robots.so_follower.so_follower.SerialMotorsBus",
            side_effect=_bus_side_effect,
        ),
        patch.object(SO100Follower, "configure", lambda self: None),
    ):
        cfg = SO100FollowerConfig(port="/dev/null", calibration_dir=calibration_dir, **cfg_kwargs)
        robot = SO100Follower(cfg)
        yield robot
        if robot.is_connected:
            robot.disconnect()


@pytest.fixture
def follower(tmp_path):
    with _patched_follower(tmp_path) as robot:
        yield robot


def test_motor_layout(follower):
    # BMH-101 arm: 7 motors, IDs 7 (shoulder_pan) down to 1 (gripper), no head by default
    assert list(follower.bus.motors) == [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_yaw",
        "wrist_roll",
        "gripper",
    ]
    assert [m.id for m in follower.bus.motors.values()] == [7, 6, 5, 4, 3, 2, 1]
    assert "head_pan.pos" not in follower.action_features


def test_motor_layout_with_head(tmp_path):
    with _patched_follower(tmp_path, with_head=True) as robot:
        assert len(robot.bus.motors) == 9
        assert list(robot.bus.motors)[-2:] == ["head_pan", "head_tilt"]
        assert [robot.bus.motors[m].id for m in ("head_pan", "head_tilt")] == [8, 9]
        assert "head_pan.pos" in robot.action_features
        assert "head_tilt.pos" in robot.action_features
        assert "head_pan.pos" in robot.observation_features


def _calibration_file(motors) -> dict:
    return {
        m: {"id": i, "drive_mode": 0, "homing_offset": 10 * i, "range_min": 1000, "range_max": 3000}
        for i, m in enumerate(motors, 1)
    }


@contextmanager
def _uncalibrated_follower(tmp_path, with_file: bool):
    """Follower whose motor registers do not match the calibration (bus.is_calibrated False)."""
    arm = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"]
    if with_file:
        (tmp_path / "follower.json").write_text(json.dumps(_calibration_file(arm)))
    with (
        patch.object(SO100Follower, "calibrate") as calibrate_mock,
        _patched_follower(tmp_path, id="follower") as robot,
    ):
        robot.bus.is_calibrated = False
        yield robot, calibrate_mock


def test_connect_applies_drifted_calibration_file_without_prompting(tmp_path):
    # BMH: connect() must work headless — a drifted motor gets the file's values, no prompt.
    with _uncalibrated_follower(tmp_path, with_file=True) as (robot, calibrate_mock):
        assert len(robot.calibration) == 7
        robot.connect()

        robot.bus.write_calibration.assert_called_once_with(robot.calibration)
        calibrate_mock.assert_not_called()
        assert robot.is_connected


def test_connect_without_calibration_file_runs_calibrate(tmp_path):
    with _uncalibrated_follower(tmp_path, with_file=False) as (robot, calibrate_mock):
        assert robot.calibration == {}
        robot.connect()

        calibrate_mock.assert_called_once_with()
        robot.bus.write_calibration.assert_not_called()


_REAL_CONFIGURE = SO100Follower.configure  # the fixtures replace it with a no-op


def test_configure_retries_the_torque_changes(follower):
    # BMH: a servo sometimes misses the torque-on reply when every motor starts drawing
    # current at once; one miss used to abort teleop / recording / inference at startup.
    _REAL_CONFIGURE(follower)

    follower.bus.torque_disabled.assert_called_once_with(num_retry=5)


def test_connect_disconnect(follower):
    assert not follower.is_connected

    follower.connect()
    assert follower.is_connected

    follower.disconnect()
    assert not follower.is_connected


def test_get_observation(follower):
    follower.connect()
    obs = follower.get_observation()

    expected_keys = {f"{m}.pos" for m in follower.bus.motors}
    assert set(obs.keys()) == expected_keys

    for idx, motor in enumerate(follower.bus.motors, 1):
        assert obs[f"{motor}.pos"] == idx


def test_observation_keys_match_features_with_mock_camera(follower):
    # `observation_features` and `get_observation()` must use the same depth predicate:
    # a bare mock camera is not a `DepthCamera`, so neither side may advertise `<cam>_depth`.
    cam = MagicMock(name="CameraMock")
    cam.height, cam.width = 480, 640
    follower.cameras = {"wrist": cam}
    follower.connect()

    obs = follower.get_observation()
    assert set(obs) == set(follower.observation_features)
    assert "wrist" in obs and "wrist_depth" not in obs


def _fail_position_reads(bus, times: int) -> None:
    """The next `times` position reads fail; every other read answers as before."""
    answer = bus.sync_read.return_value
    left = [times]

    def _sync_read(data_name, *_args, **_kwargs):
        if data_name == "Present_Position" and left[0] > 0:
            left[0] -= 1
            raise ConnectionError("Failed to sync read 'Present_Position'. motor 6: Parsing error")
        return answer

    bus.sync_read.side_effect = _sync_read


def _position_reads(bus) -> int:
    return sum(call.args[0] == "Present_Position" for call in bus.sync_read.call_args_list)


def test_get_observation_uses_read_retries(tmp_path):
    # Feetech buses can intermittently fail a sync_read; the follower retries as often as configured
    # so transient failures don't abort the control loop (see #3131). BMH: the retries happen in
    # `BusHealth`, one bus call each, so that a glitch leaves a trace in the log.
    with _patched_follower(tmp_path, num_read_retries=7, read_retry_window_s=0) as follower:
        follower.connect()
        _fail_position_reads(follower.bus, 7)

        obs = follower.get_observation()

        assert obs == {f"{motor}.pos": idx for idx, motor in enumerate(follower.bus.motors, 1)}
        assert _position_reads(follower.bus) == 8


def test_get_observation_gives_up_after_the_read_retries(tmp_path):
    with _patched_follower(tmp_path, num_read_retries=7, read_retry_window_s=0) as follower:
        follower.connect()
        _fail_position_reads(follower.bus, 8)

        with pytest.raises(ConnectionError, match="read failed 8 times"):
            follower.get_observation()


def test_send_action_uses_read_retries(tmp_path):
    with _patched_follower(
        tmp_path, max_relative_target=10.0, num_read_retries=7, read_retry_window_s=0
    ) as follower:
        follower.connect()
        _fail_position_reads(follower.bus, 7)

        action = {f"{motor}.pos": value * 10 for value, motor in enumerate(follower.bus.motors, 1)}
        follower.send_action(action)

        assert _position_reads(follower.bus) == 8
        follower.bus.sync_write.assert_called_once()


def test_the_flight_recorder_samples_from_both_calls_of_a_tick(tmp_path):
    # BMH: an arm that only holds a pose is never read, so `send_action` feeds the recorder too.
    with _patched_follower(tmp_path, telemetry_hz=1000.0) as follower:
        follower.connect()
        action = {f"{motor}.pos": 0.0 for motor in follower.bus.motors}

        time.sleep(0.005)
        follower.send_action(action)
        assert [call.args[0] for call in follower.bus.sync_read.call_args_list] == [
            "Present_Voltage",
            "Present_Current",
            "Present_Temperature",
        ]

        time.sleep(0.005)
        follower.get_observation()
        assert [call.args[0] for call in follower.bus.sync_read.call_args_list[3:]] == [
            "Present_Position",
            "Present_Voltage",
            "Present_Current",
        ]


def test_the_flight_recorder_can_be_turned_off(tmp_path):
    with _patched_follower(tmp_path, telemetry_hz=0) as follower:
        follower.connect()
        time.sleep(0.005)
        follower.get_observation()
        follower.send_action({f"{motor}.pos": 0.0 for motor in follower.bus.motors})

        assert [call.args[0] for call in follower.bus.sync_read.call_args_list] == ["Present_Position"]


def test_send_action(follower):
    follower.connect()

    action = {f"{m}.pos": i * 10 for i, m in enumerate(follower.bus.motors, 1)}
    returned = follower.send_action(action)

    assert returned == action

    goal_pos = {m: (i + 1) * 10 for i, m in enumerate(follower.bus.motors)}
    follower.bus.sync_write.assert_called_once_with("Goal_Position", goal_pos)


def test_configure_writes_position_pid_coefficients():
    bus_mock = _make_bus_mock()
    bus_mock.motors = ["shoulder_pan"]
    robot = MagicMock()
    robot.bus = bus_mock
    robot.config = SO100FollowerConfig(
        port="/dev/null",
        position_p_coefficient=32,
        position_i_coefficient=1,
        position_d_coefficient=16,
    )

    SO100Follower.configure(robot)

    bus_mock.write.assert_any_call("P_Coefficient", "shoulder_pan", 32)
    bus_mock.write.assert_any_call("I_Coefficient", "shoulder_pan", 1)
    bus_mock.write.assert_any_call("D_Coefficient", "shoulder_pan", 16)
