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

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ..config import RobotConfig


@dataclass
class SOFollowerConfig:
    """Base configuration class for SO Follower robots."""

    # Port to connect to the arm
    port: str

    disable_torque_on_disconnect: bool = True

    # `max_relative_target` limits the magnitude of the relative positional target vector for safety purposes.
    # Set this to a positive scalar to have the same value for all motors, or a dictionary that maps motor
    # names to the max_relative_target value for that motor.
    max_relative_target: float | dict[str, float] | None = None

    # cameras
    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    # Set to `True` for backward compatibility with previous policies/dataset
    use_degrees: bool = True

    # BMH-101: head_pan/head_tilt (IDs 8/9) ride the LEFT arm's serial bus
    with_head: bool = False

    # Position-mode PID gains written to Feetech STS3215 motors at connect time.
    position_p_coefficient: int = 16
    position_i_coefficient: int = 0
    position_d_coefficient: int = 32

    # Number of extra attempts when a `sync_read` of the motors fails. Feetech buses can occasionally
    # return a corrupted status packet ("Incorrect status packet!"), especially when several joints move
    # at once, which otherwise aborts the control loop. Retries are immediate (no sleep) and only happen on
    # failure, so the steady-state read cost is unchanged.
    num_read_retries: int = 2

    # BMH: when the immediate retries did not help, the position read keeps trying with growing
    # pauses (10 ms, 20 ms, ...) until this many seconds have passed, and only then fails. A servo
    # that glitches under peak load answers again within a fraction of a second, and the servos hold
    # their last goal meanwhile. 0 gives up right after the immediate retries, as upstream does.
    read_retry_window_s: float = 0.5

    # BMH: flight recorder (`bus_health.py`). Voltage and current of every motor are sampled
    # `telemetry_hz` times per second into a buffer of `telemetry_window_s` seconds. The buffer is
    # written to the log only when a read had to be retried; apart from that there is one summary
    # line per `telemetry_summary_s`. `telemetry_hz: 0` turns the recorder off.
    telemetry_hz: float = 3.0
    telemetry_window_s: float = 10.0
    telemetry_summary_s: float = 300.0


@RobotConfig.register_subclass("so101_follower")
@RobotConfig.register_subclass("so100_follower")
@dataclass
class SOFollowerRobotConfig(RobotConfig, SOFollowerConfig):
    pass


SO100FollowerConfig = SOFollowerRobotConfig
SO101FollowerConfig = SOFollowerRobotConfig
