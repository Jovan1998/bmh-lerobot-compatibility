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

"""BMH: a follower arm's bus health — the patient position read and the flight recorder.

On the BMH-101 a servo under peak load (the right shoulder_lift, while lifting or pressing)
sometimes answers a position read with a corrupt packet for a short moment. Three tries within a
few milliseconds do not bridge that, and the error used to end teleoperation, recording, inference
and DAgger alike, with every motor of both arms going limp.

`BusHealth` sits between one `SOFollower` and its bus and does two things:

- **Patient read.** `read_positions()` tries again at once, as before, and then keeps trying with
  growing pauses for a bounded time. The servos hold their last goal meanwhile. A motor that lost
  power in between comes back with its torque off; that still ends the run, with a message that
  says so, instead of a loop that goes on with a limp joint.
- **Flight recorder.** `sample()` reads voltage and current of every motor a few times per second
  into a ring buffer. Nothing of it reaches the log until a read had to be retried: then the
  buffer is written once, so the seconds before the glitch can be read. One summary line every few
  minutes shows the trend (lowest voltage, highest current, temperature).

One instance belongs to one bus and is used from the thread that drives the robot.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from lerobot.motors import SerialMotorsBus
    from lerobot.motors.motors_bus import Value

logger = logging.getLogger(__name__)

# What a warning is about. Each kind has its own limit, so that a failed telemetry read does not
# hide the position read retried right after it, whose tries and milliseconds are the point.
_WarningKind = Literal["position", "telemetry"]

# The first pause between two tries; each next one is twice as long.
_FIRST_PAUSE_S = 0.010
# No more than one warning line per arm and kind in this time; the others are counted.
_WARNING_INTERVAL_S = 1.0
# The temperature moves slowly: one read per this many seconds.
_TEMPERATURE_INTERVAL_S = 30.0

# Feetech STS units: `Present_Voltage` counts 0.1 V, `Present_Current` 6.5 mA with the
# direction in bit 15.
_VOLT_PER_UNIT = 0.1
_MILLIAMP_PER_UNIT = 6.5
_CURRENT_MAGNITUDE_MASK = 0x7FFF


def _reason(error: BaseException) -> str:
    """The servo-side reason of a bus error (`motor 6: Parsing error`), without the bus' own framing."""
    return str(error.__cause__ or error)


@dataclass
class _Read:
    values: dict[str, Value]
    tries: int
    paused: bool
    seconds: float
    error: ConnectionError | None  # the last failure before the answer


@dataclass
class _Sample:
    at: float
    volts: dict[str, float]
    milliamps: dict[str, float]


@dataclass
class _MotorStats:
    volts_min: float = math.inf
    volts_max: float = -math.inf
    milliamps_max: float = 0.0
    celsius_max: int | None = None


class BusHealth:
    """The patient position read and the flight recorder of one follower arm.

    Args:
        bus: The arm's motor bus.
        label: Names the arm in the log, e.g. `so_follower_right`.
        immediate_retries: Tries without a pause after the first failed read.
        retry_window_s: How long a read may take in all before it fails. `0` gives up after the
            immediate retries.
        telemetry_hz: Samples per second. `0` turns the flight recorder off.
        telemetry_window_s: Seconds of samples kept, and the least time between two dumps.
        telemetry_summary_s: Seconds between two summary lines. `0` turns them off.
        clock, sleep: For tests.
    """

    def __init__(
        self,
        bus: SerialMotorsBus,
        label: str,
        *,
        immediate_retries: int = 2,
        retry_window_s: float = 0.5,
        telemetry_hz: float = 3.0,
        telemetry_window_s: float = 10.0,
        telemetry_summary_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._bus = bus
        self._label = label
        self._immediate_retries = max(0, immediate_retries)
        self._retry_window_s = max(0.0, retry_window_s)
        self._period_s = 1.0 / telemetry_hz if telemetry_hz > 0 else math.inf
        self._window_s = max(0.0, telemetry_window_s)
        self._summary_s = max(0.0, telemetry_summary_s)
        self._clock = clock
        self._sleep = sleep

        kept = math.ceil(self._window_s * telemetry_hz) if self.records else 0
        self._samples: deque[_Sample] = deque(maxlen=max(1, kept))
        self._celsius: dict[str, int] = {}
        self.start()

    @property
    def records(self) -> bool:
        """Whether the flight recorder is on."""
        return math.isfinite(self._period_s)

    def start(self) -> None:
        """Forget everything recorded: the arm has just connected."""
        now = self._clock()
        self._samples.clear()
        self._celsius = {}
        self._celsius_at: float | None = None
        self._sample_due_at = now + self._period_s
        self._warned_at: dict[_WarningKind, float] = {}
        self._warnings_skipped: dict[_WarningKind, int] = {}
        self._dumped_at: float | None = None
        self._start_summary(now)

    def close(self) -> None:
        """Write the summary of what was recorded since the last one: the arm disconnects."""
        if self._summary_samples or self._retried_reads or self._failed_telemetry_reads:
            self._log_summary(self._clock())

    # --- patient read -----------------------------------------------------------------------

    def read_positions(self) -> dict[str, Value]:
        """`Present_Position` of every motor, trying again through a short glitch.

        Raises:
            ConnectionError: If a motor does not answer within the retry window, or if one came
                back from a power loss with its torque off.
        """
        try:
            read = self._patient_read("Present_Position")
        except ConnectionError:
            self._dump(self._clock())  # what led up to it, ahead of the caller's traceback
            raise
        if read.tries > 1 and read.error is not None:
            self._retried_reads += 1
            now = self._clock()
            self._warn(
                now,
                "position",
                f"position read answered on try {read.tries} after {read.seconds * 1e3:.0f} ms "
                f"({_reason(read.error)})",
            )
            self._dump(now)
            if read.paused:
                # Only a read that had to wait can have outlasted a servo restarting.
                self._raise_if_a_motor_reset()
        return read.values

    def _patient_read(
        self, data_name: str, motors: Sequence[str] | None = None, *, normalize: bool = True
    ) -> _Read:
        start = self._clock()
        tries = 0
        pause = _FIRST_PAUSE_S
        paused = False
        error: ConnectionError | None = None
        while True:
            tries += 1
            try:
                values = self._bus.sync_read(data_name, motors, normalize=normalize)
            except ConnectionError as e:
                error = e
            else:
                return _Read(values, tries, paused, self._clock() - start, error)
            if tries <= self._immediate_retries:
                continue
            elapsed = self._clock() - start
            if elapsed >= self._retry_window_s:
                raise ConnectionError(
                    f"{self._label}: '{data_name}' read failed {tries} times in {elapsed * 1e3:.0f} ms: "
                    f"{_reason(error) if error is not None else 'no answer'}"
                ) from error
            self._sleep(min(pause, self._retry_window_s - elapsed))
            paused = True
            pause *= 2

    def _raise_if_a_motor_reset(self) -> None:
        """A servo that lost power comes back with its torque off, whatever it was told before."""
        holding = [
            name for name, motor in self._bus.motors.items() if self._bus.torque_commanded.get(motor.id)
        ]
        if not holding:
            return  # relaxed on purpose: torque off says nothing
        torque = self._patient_read("Torque_Enable", holding, normalize=False).values
        limp = [f"'{name}' (motor ID {self._bus.motors[name].id})" for name in holding if not torque[name]]
        if limp:
            raise ConnectionError(
                f"{self._label}: {', '.join(limp)} lost power and restarted, the torque is off there. "
                "Check the servo's cable and plugs."
            )

    # --- flight recorder --------------------------------------------------------------------

    def sample(self) -> None:
        """Record one sample if one is due. Never raises: telemetry must not stop the robot."""
        if not self.records:
            return
        now = self._clock()
        if now < self._sample_due_at:
            return
        # The next one is due a period after this one was, not after it was taken: the loop's ticks
        # rarely land on the period, and the rate would come out lower than configured.
        self._sample_due_at += self._period_s
        if self._sample_due_at <= now:
            self._sample_due_at = now + self._period_s
        if not self._take_sample(now):
            self._dump(now, fresh=False)
        if self._summary_s > 0 and now - self._summary_at >= self._summary_s:
            self._log_summary(now)

    def _take_sample(self, now: float) -> bool:
        """Read voltage and current (and the temperature when due). False when the bus failed."""
        try:
            volts = self._bus.sync_read("Present_Voltage", normalize=False)
            current = self._bus.sync_read("Present_Current", normalize=False)
            if self._celsius_at is None or now - self._celsius_at >= _TEMPERATURE_INTERVAL_S:
                celsius = self._bus.sync_read("Present_Temperature", normalize=False)
                self._celsius = {name: int(value) for name, value in celsius.items()}
                self._celsius_at = now
        except Exception as e:  # noqa: BLE001 - whatever the bus raises, the robot goes on
            self._failed_telemetry_reads += 1
            self._warn(now, "telemetry", f"telemetry read failed ({_reason(e)})")
            return False

        sample = _Sample(
            at=now,
            volts={name: value * _VOLT_PER_UNIT for name, value in volts.items()},
            milliamps={
                name: (int(value) & _CURRENT_MAGNITUDE_MASK) * _MILLIAMP_PER_UNIT
                for name, value in current.items()
            },
        )
        self._samples.append(sample)
        self._summary_samples += 1
        for name in sample.volts:
            stats = self._stats.setdefault(name, _MotorStats())
            stats.volts_min = min(stats.volts_min, sample.volts[name])
            stats.volts_max = max(stats.volts_max, sample.volts[name])
            stats.milliamps_max = max(stats.milliamps_max, sample.milliamps.get(name, 0.0))
            if name in self._celsius:
                stats.celsius_max = max(stats.celsius_max or 0, self._celsius[name])
        return True

    def _motor(self, name: str) -> str:
        return f"{name}({self._bus.motors[name].id})"

    def _warn(self, now: float, kind: _WarningKind, message: str) -> None:
        """Log a warning, at most one per `kind` and interval; the skipped ones are counted per kind."""
        warned_at = self._warned_at.get(kind)
        if warned_at is not None and now - warned_at < _WARNING_INTERVAL_S:
            self._warnings_skipped[kind] = self._warnings_skipped.get(kind, 0) + 1
            return
        skipped = self._warnings_skipped.pop(kind, 0)
        suffix = f" [{skipped} more like it not logged]" if skipped else ""
        logger.warning("%s: %s%s", self._label, message, suffix)
        self._warned_at[kind] = now

    def _dump(self, now: float, *, fresh: bool = True) -> None:
        """Write the buffer to the log, at most once per window. `fresh` adds a sample of right now."""
        if not self.records:
            return
        if self._dumped_at is not None and now - self._dumped_at < self._window_s:
            return
        self._dumped_at = now
        if fresh:
            self._take_sample(now)
        if not self._samples:
            return
        samples = list(self._samples)
        logger.warning(
            "%s flight recorder: %d samples over the last %.1f s, oldest first",
            self._label,
            len(samples),
            now - samples[0].at,
        )
        for name in samples[-1].volts:
            celsius = f" {self._celsius[name]}°C" if name in self._celsius else ""
            logger.warning(
                "%s   %s%s V: %s | mA: %s",
                self._label,
                self._motor(name),
                celsius,
                " ".join(f"{s.volts[name]:.1f}" for s in samples if name in s.volts),
                " ".join(f"{s.milliamps[name]:.0f}" for s in samples if name in s.milliamps),
            )

    def _start_summary(self, now: float) -> None:
        self._summary_at = now
        self._summary_samples = 0
        self._retried_reads = 0
        self._failed_telemetry_reads = 0
        self._stats: dict[str, _MotorStats] = {}

    def _log_summary(self, now: float) -> None:
        motors = "; ".join(
            f"{self._motor(name)} {stats.volts_min:.1f}-{stats.volts_max:.1f} V, max {stats.milliamps_max:.0f} mA"
            + (f", {stats.celsius_max}°C" if stats.celsius_max is not None else "")
            for name, stats in self._stats.items()
        )
        logger.info(
            "%s telemetry over %.0f s (%d samples): %s; retried reads %d, failed telemetry reads %d",
            self._label,
            now - self._summary_at,
            self._summary_samples,
            motors or "no samples",
            self._retried_reads,
            self._failed_telemetry_reads,
        )
        self._start_summary(now)
