"""The correction policy's last step on the robot: bounded per-joint offsets on the sent action.

The pod's correction policy (BMHAPP-32, platform `bmh-runner-common/PROTOCOL.md`,
"Correction (v1)") answers each policy request with one or two target offsets per arm and
gripper joint. The robot handles the base chunk exactly as without a correction (cut, drop
stale steps, crossfade, look-ahead, smoothing) and adds the offset as the very last step
before the servos, so what the network chose is what the motors get.

`CorrectionApplier` keeps the applied offset per controlled joint:

- `set_plan(points, ticks_per_point)` when a chunk is swapped in: point k of n is due
  ``k * ticks_per_point`` ticks later. Each glide starts at the offset applied now, so
  nothing jumps, also when the next swap comes early.
- `step()` once per policy tick: every joint moves linearly toward the point that is due
  next so that it arrives on its due tick, never faster than ``slew_per_tick``; after the
  last point it holds.
- `apply(action)`: a new action with the offsets added. A joint whose offset is exactly
  0.0 is copied untouched, so a session without corrections sends bit-identical actions.
  Gripper keys are clamped to 0..100.
- `reset()` sets everything to zero at once (the policy stopped: the robot holds the last
  sent pose, which already contains the old offset, so nothing moves). `release()` glides
  back to zero instead.

stdlib only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

GRIPPER_MIN = 0.0
GRIPPER_MAX = 100.0


def _is_gripper(key: str) -> bool:
    return key.endswith("_gripper.pos")


class CorrectionApplier:
    """Applied offsets of the controlled joints, gliding toward the pod's planned points."""

    def __init__(self, controlled_keys: Iterable[str], slew_per_tick: float, max_offset: float):
        """Start at zero.

        Args:
            controlled_keys: Action keys that may be corrected (arm joints and grippers,
                never the head).
            slew_per_tick: Largest change of one joint's offset per tick (degrees, or
                gripper units).
            max_offset: Client-side cap of any offset, independent of the pod's bound.

        Raises:
            ValueError: On a non-positive slew or cap, or no keys.
        """
        self.keys: tuple[str, ...] = tuple(controlled_keys)
        if not self.keys:
            raise ValueError("no controlled keys")
        if not slew_per_tick > 0 or not max_offset > 0:
            raise ValueError("slew_per_tick and max_offset must be > 0")
        self.slew_per_tick = float(slew_per_tick)
        self.max_offset = float(max_offset)
        self.applied: dict[str, float] = dict.fromkeys(self.keys, 0.0)
        self._points: list[dict[str, float]] = []
        self._ticks_per_point = 1.0
        self._t = 0  # ticks since the plan was set
        self.seq = 0  # the pod's seq of the adopted plan (0 for none)

    # ------------------------------------------------------------------ plan

    def set_plan(self, points: list[Mapping[str, float]], ticks_per_point: float, seq: int = 0) -> None:
        """Adopt a plan of one or two targets; missing keys are 0, values clamped to the cap.

        Raises:
            ValueError: On no point or more than two, a non-finite value, or a
                non-positive ``ticks_per_point``. The current plan stays.
        """
        if not 1 <= len(points) <= 2:
            raise ValueError(f"a plan has 1 or 2 points, got {len(points)}")
        if not ticks_per_point > 0:
            raise ValueError("ticks_per_point must be > 0")
        plan: list[dict[str, float]] = []
        for point in points:
            target: dict[str, float] = {}
            for key in self.keys:
                value = point.get(key, 0.0)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"offset for {key!r} must be a finite number, got {value!r}")
                target[key] = max(-self.max_offset, min(self.max_offset, float(value)))
            plan.append(target)
        self._points = plan
        self._ticks_per_point = float(ticks_per_point)
        self._t = 0
        self.seq = int(seq)

    @property
    def target(self) -> dict[str, float]:
        """Where the current glide ends: the plan's last point (zero without a plan)."""
        return dict(self._points[-1]) if self._points else dict.fromkeys(self.keys, 0.0)

    def step(self) -> None:
        """Advance one policy tick along the plan."""
        if not self._points:
            return
        self._t += 1
        # The point due next: point k is due at tick (k + 1) * ticks_per_point.
        k = 0
        while k < len(self._points) - 1 and (k + 1) * self._ticks_per_point < self._t - 1e-9:
            k += 1
        remaining = max(1.0, (k + 1) * self._ticks_per_point - (self._t - 1))
        point = self._points[k]
        for key in self.keys:
            delta = (point[key] - self.applied[key]) / remaining
            delta = max(-self.slew_per_tick, min(self.slew_per_tick, delta))
            value = self.applied[key] + delta
            # Land exactly on the point (no float residue that would keep a joint "corrected").
            if abs(point[key] - value) < 1e-9:
                value = point[key]
            self.applied[key] = value

    def reset(self) -> None:
        """Applied and target zero at once (the robot holds its last sent pose)."""
        self.applied = dict.fromkeys(self.keys, 0.0)
        self._points = []
        self._t = 0
        self.seq = 0

    def release(self) -> None:
        """Glide back to zero at the slew limit."""
        self._points = [dict.fromkeys(self.keys, 0.0)]
        self._ticks_per_point = 1.0
        self._t = 0

    # ----------------------------------------------------------------- apply

    def apply(self, action: Mapping[str, float]) -> dict[str, float]:
        """A new action: the offsets added, grippers clamped; zero offsets copied untouched."""
        out = dict(action)
        for key, offset in self.applied.items():
            if offset == 0.0 or key not in out:
                continue
            value = out[key] + offset
            if _is_gripper(key):
                value = max(GRIPPER_MIN, min(GRIPPER_MAX, value))
            out[key] = value
        return out

    def max_abs(self) -> float:
        """The largest |applied offset| over the joints."""
        return max(abs(v) for v in self.applied.values())

    def report(self) -> dict[str, dict[str, float]]:
        """What a request block reports: the applied offset and the target, per joint."""
        return {"offset": dict(self.applied), "target": self.target}
