#!/usr/bin/env python
"""bmh-dagger — DAgger recording on the BMH-101: a policy runs, the operator takes over.

One long-running process on the follower Pi owns the robot for a whole session. It
connects the follower, the cameras, the leader stream and the dataset writer once, and
switches between policy, hold, rewind and teleoperation inside one loop, so a switch
costs one tick. (`bmh-policy-client` and `bmh-record` each need the serial ports and the
cameras, and ~10 s to start, so they cannot be alternated.)

Of a running policy, only the operator's correction is recorded: each take-over becomes
one episode of a v3 staging dataset that has exactly the features of a `bmh-record`
staging dataset. The connection itself is not: the follower follows the leader for
`takeover_settle_s` before the first frame is written, so the bounce of the connection
(the blend, the leader assist letting go, the operator taking the arms' weight) stays out
of the episode. The other way into the dataset is a practice attempt (`attempt`): the
policy drives and every policy tick is written (the observation and the action sent);
the operator's `outcome` keeps it as an episode (`very_good`) or drops it.

Session phases:

    connecting  not connected yet                          -> paused (prints DAGGER_READY)
    paused      holds history[cursor]                      -> run, step, home, align, attempt,
                                                              jitter, relax, finish
    running     policy chunks (look-ahead, smoothing)      -> pause, align; policy error -> paused
    stepping    one history frame per tick to the cursor   -> arrival -> paused; pause, run, step, home,
                                                              align, attempt
    homing      smoothstep ramp to the Home pose           -> arrival -> paused (attempting after an
                                                              `attempt` with `home`); pause -> paused
    aligning    holds; compares the leader with the hold   -> aligned 0.4 s (auto_start) or record
                                                              -> settling; cancel -> paused
    settling    follows the leader (blended in), writes    -> 3 s later -> recording; cancel -> paused
                nothing yet
    recording   follows the leader, writes                 -> save / discard -> saving
    attempting  policy chunks, writes one frame per tick   -> outcome -> saving; pause, policy error,
                                                              episode_time_s -> judging
    judging     holds the last action, frames pending      -> outcome -> saving
    saving      servos keep their last goal (loop blocked) -> paused
    jittering   smoothstep ramp of the head to a new pose  -> arrival -> paused
    relaxed     torque off on every motor, sends nothing   -> hold -> paused
    finishing   dataset.finalize(), disconnect             -> exit 0

The controller-app drives it with JSON lines on stdin and reads `BMH_DAGGER` /
`BMH_DAGGER_ACK` lines from stdout (see `bmh/dagger/protocol.py`). A command that is not
valid in the current phase is refused, never queued. `finish`, stdin EOF (the app died),
SIGTERM / SIGINT and any error all end the session through the same path: an unsaved take
or an unjudged attempt is discarded, the dataset is finalized, robot and leader are
disconnected. An error then prints `ERROR <message>` and exits 1, so saved episodes survive
a hardware fault.

Practice: an attempt's frames are the take's (same recorder, same `saving` path), so a
`very_good` attempt is an episode like a take. Its id (`<session>-<n>`: 8 hex characters
drawn at start, then a running number) is reported in the status's `attempt` and, once
judged, `last_attempt`. A practice session needs no leader: without `teleop` in the config
only the robot connects, and `align` / `assist` are refused.

Correction policy (BMHAPP-32): inside an attempt, every policy request carries a
`correction` block (attempt id, mode, the applied offset, the last command) once the pod
answered `correction_status` (`bmh/dagger/correction_channel.py`), and the chunk that is
swapped in brings the pod's next one or two target offsets per arm and gripper joint
(`bmh/dagger/correction_link.py`). The robot plays the chunk exactly as without them and
adds the offset as the very last step (`bmh/policy_client/correction.py`): what is sent,
pushed to the history and recorded as the dataset action is the base action plus the
offset. When the policy stops driving, the robot holds the last sent pose and the offset
is reset without motion. The `outcome` goes to the pod as the attempt's verdict; `finish`
with an open attempt sends `discard`. Outside attempts, and in a `baseline` attempt
against a pod without corrections, the actions sent are bit-identical to before.

Reused as they are from the policy client: the adapter, the policy connect, the inference
worker (which logs the `BMH_TARGET` lines), look-ahead and smoothing, and the loop
settings file (`--loop_file` of `bmh-policy-client`, answered with the same `BMH_LOOP`
lines), so corrections are collected under the motion shaping the policy is deployed with.

Leader assist: with `assist` on (in `align`, or the `assist` command while aligning) and a
leader stream that has the feedback channel (`feedback_port_zmq` on both arms of the
`bi_so_network_leader` config), every aligning tick sends the hold pose of the arm joints
and grippers that are not locked to the leader host, which pulls the leader arms toward it
with a low torque. Leaving `aligning` (the arms connect, cancel, finish, an error) releases
the leader at once; the leader host also lets go by itself 0.3 s after the messages stop.
Without the channel the status reports `"assist": "unavailable"`.

Rewind: every action sent while the robot is being moved (policy, teleop) goes into a ring
buffer, one frame per 30 Hz tick. `step` carries an absolute cursor and the loop walks
toward it by one frame per tick, so the robot replays its own motion and lost or repeated
key events cannot make it jump. Running or recording from a rewound cursor drops the
frames after it.

Head jitter: the controller-app sends `jitter` with a head pose after every take (it draws
the random offset and owns the centre it is drawn around). The head ramps there over
`jitter_ramp_s` while the arms hold, and the reached head values are written into every
history frame, so stepping back afterwards replays the arms and leaves the head.

Relax: `relax` turns the torque off on every motor (head included) so the operator can
move the arms by hand; nothing is sent while relaxed. Only `hold` (or the end of the
session) leaves it: the torque comes back on where the arms are, and the history restarts
at that pose, because the frames before no longer lead to it.

The JSON config mirrors `bmh-record`'s (`robot`, `teleop` and `dataset` are the same
blocks; `teleop` is optional, see Practice):

    {
      "robot": {"type": "bi_so_follower", ...},
      "teleop": {"type": "bi_so_network_leader", ...},
      "dataset": {"repo_id": "local/my-set", "root": "/path/to/staging", ...},
      "control_fps": 60,
      "loop_file": "/home/pi/.cache/bmh-101/inference-loop.json",
      "jpeg_quality": 80
    }

Usage:
    bmh-dagger --config ~/.cache/bmh-101/dagger-config.json
"""

import argparse
import json
import logging
import signal
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Any, Protocol

from bmh.dagger.history import ActionHistory
from bmh.dagger.protocol import (
    ERROR_PREFIX,
    READY_LINE,
    Align,
    Assist,
    AssistState,
    Attempt,
    AttemptEnd,
    AttemptResult,
    Cancel,
    Command,
    Correction,
    CorrectionMode,
    Discard,
    Eof,
    Finish,
    Hold,
    Home,
    Invalid,
    Jitter,
    Outcome,
    Pause,
    Phase,
    Policy,
    Record,
    Relax,
    Run,
    Save,
    StdinReader,
    Step,
    format_ack,
    format_align,
    format_attempt,
    format_correction,
    format_last_attempt,
    format_status,
)
from bmh.dagger.takeover import AlignGate, AlignState, TakeoverBlend, alignment
from bmh.motion.player import smoothstep
from bmh.policy_client.control import (
    LoopFileWatcher,
    LoopSettings,
    format_loop_status,
    ramp_pose,
    validate_loop_settings,
)
from bmh.policy_client.correction import CorrectionApplier
from bmh.policy_client.layout import group_key_for

# Importing the camera, robot and teleoperator configs registers their `type` names, which
# `draccus.decode` needs (the network leaders register with `lerobot.teleoperators` itself).
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.robots import RobotConfig, bi_so_follower, so_follower  # noqa: F401
from lerobot.teleoperators import TeleoperatorConfig

logger = logging.getLogger(__name__)

# The policy's control rate, and the rate of the rewind history: one frame per tick.
POLICY_FPS = 30
# Status lines per second: normally, and while the operator aligns the leader.
STATUS_HZ = 2.0
ALIGN_STATUS_HZ = 10.0
# A leader message older than this means the stream is dead; a take must not start on it.
LEADER_STALE_S = 0.5
# `assist_torque_pct` is percent of full torque; the servos' `Torque_Limit` counts in 0.1 %.
TORQUE_LIMIT_PER_PCT = 10
# Reserved observation key of the correction block (`bmh.dagger.correction_link.CORRECTION_KEY`;
# repeated here so this module imports nothing heavy at load time).
CORRECTION_KEY = "__bmh_correction__"
# Correction states in which no practice or evaluate attempt starts
# (`bmh.dagger.correction_channel.OFF_STATES`).
CORRECTION_OFF_STATES = frozenset({None, "unreachable", "unsupported", "unavailable"})
# An applied offset this close to the pod's bound counts as "at its limit".
CORRECTION_AT_LIMIT = 0.95


@dataclass
class DaggerConfig:
    """JSON configuration of `bmh-dagger` (decoded with `draccus.decode`, like `bmh-record`)."""

    robot: RobotConfig
    dataset: DatasetRecordConfig
    # The leader. `None` (the key left out) is a practice session: attempts only, no take-over.
    teleop: TeleoperatorConfig | None = None
    # Rate the arms are commanded at while the operator steers. A multiple of `dataset.fps`:
    # a frame is recorded on every `control_fps // dataset.fps`-th command, as in `bmh-record`.
    control_fps: int = 60
    # The controller-app's loop-settings file (see bmh/policy_client/control.py), polled
    # every tick. Missing file or `None`: the policy client's default settings.
    loop_file: str | None = None
    jpeg_quality: int = 80
    # Seconds of sent actions kept for rewinding.
    history_s: float = 60.0
    # The leader counts as aligned when every joint is within these of the hold pose
    # (degrees; 0..100 for the grippers) ...
    align_arm_tol_deg: float = 4.0
    align_gripper_tol: float = 5.0
    # ... for this long without a gap; then, with `auto_start`, the arms connect by themselves.
    align_hold_s: float = 0.4
    # Shortest fade of the leader / follower offset at the start of a take.
    takeover_blend_s: float = 1.0
    # Seconds the follower follows the leader before the take's first frame is written
    # (`settling`); 0 writes from the connection on.
    takeover_settle_s: float = 3.0
    home_ramp_s: float = 2.5
    # Duration of the head's move to its next jitter pose.
    jitter_ramp_s: float = 1.0
    # Policy server timeouts, as for `bmh-policy-client`.
    probe_timeout_ms: int = 5000
    timeout_ms: int = 15000
    # Correction policy: the fastest change of an applied offset (degrees / gripper units per
    # policy tick), a client-side cap of any offset (independent of the pod's bound, 1..8),
    # and the timeout of the correction channel's calls.
    correction_slew_per_tick: float = 0.15
    correction_max_offset: float = 8.0
    correction_timeout_ms: int = 2000

    def __post_init__(self) -> None:
        """Reject values the loop cannot run with."""
        if self.control_fps <= 0 or self.control_fps % self.dataset.fps != 0:
            raise ValueError(
                f"control_fps ({self.control_fps}) must be a positive multiple of "
                f"dataset.fps ({self.dataset.fps})."
            )
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError(f"jpeg_quality must be in [1, 100], got {self.jpeg_quality}.")
        for name in ("history_s", "home_ramp_s", "jitter_ramp_s", "takeover_blend_s"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}.")
        if not self.takeover_settle_s >= 0:
            raise ValueError(f"takeover_settle_s must be >= 0, got {self.takeover_settle_s}.")
        for name in ("correction_slew_per_tick", "correction_max_offset", "correction_timeout_ms"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}.")

    @property
    def control_multiplier(self) -> int:
        """Commands per recorded frame during a take."""
        return self.control_fps // self.dataset.fps


def load_dagger_config(path: Path | str) -> DaggerConfig:
    """Decode a JSON file into a `DaggerConfig`.

    Raises:
        ValueError: If the file is not a JSON object or does not decode.
    """
    import draccus
    from draccus.utils import ParsingError

    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object at the top level, got {type(data).__name__}")
    try:
        return draccus.decode(DaggerConfig, data)
    except ParsingError as e:
        # draccus hides the dataclass' own error behind a generic message; surface it.
        cause = f" ({e.__cause__})" if e.__cause__ else ""
        raise ValueError(f"{path}: {e}{cause}") from e


class _Runner(Protocol):
    """What the session needs of `bmh.dagger.policy_runner.PolicyRunner`."""

    # Chunks swapped in so far, and the `info` of the last one (the correction plan).
    swaps: int
    swap_info: dict[str, Any] | None

    @property
    def policy_state(self) -> str: ...
    @property
    def settings(self) -> LoopSettings: ...
    def period_s(self) -> float: ...
    def set_target(self, host: str, port: int, lang_instruction: str, api_token: str) -> Any: ...
    def apply_settings(self, settings: LoopSettings) -> None: ...
    def resume(self, pose: dict[str, float]) -> None: ...
    def suspend(self) -> None: ...
    def tick(self, tick_start: float) -> dict[str, float] | None: ...
    def fire(self, get_observation: Callable[[], dict[str, Any]]) -> bool: ...


class _Recorder(Protocol):
    """What the session needs of `bmh.dagger.recorder.TakeRecorder`."""

    frames: int

    @property
    def episodes(self) -> int: ...
    def add(self, observation: dict[str, Any], action: dict[str, float], task: str) -> None: ...
    def save(self) -> bool: ...
    def discard(self) -> None: ...


@dataclass
class _HomeRamp:
    start: dict[str, float]
    target: dict[str, float]
    t0: float | None = None


@dataclass
class _Attempt:
    """The open practice attempt, from `attempting` until its `saving` is done."""

    id: str
    task: str
    # When the policy was resumed for it.
    t0: float
    mode: CorrectionMode = "baseline"
    # The loop settings it started with (camelCase, as the app's `PracticeLoop`).
    loop: dict[str, int] | None = None
    # Frozen when it stops driving (`judging`, or straight to `saving` on an outcome).
    seconds: float | None = None
    ended: AttemptEnd | None = None
    result: AttemptResult | None = None
    # Correction: policy actions sent, of which with an offset at its limit; largest offset.
    policy_ticks: int = 0
    at_limit_ticks: int = 0
    applied_max: float = 0.0
    # Its requests carry the correction block. Decided when it starts: a status poll that gets
    # no answer must not switch the correction off for a part of the attempt.
    corrected: bool = False
    # The pod's seq of the plan adopted last, kept when it stops driving (0 for none).
    seq: int = 0


def _loop_of(settings: LoopSettings) -> dict[str, int]:
    """The loop settings as the controller-app's `PracticeLoop` (and the pod's `loop`)."""
    return {
        "speedPct": settings.speed_pct,
        "actionHorizon": settings.action_horizon,
        "refetchAfter": settings.refetch_after,
        "blendFrames": settings.blend_frames,
        "lookaheadFrames": settings.lookahead_frames,
        "smoothingPct": settings.smoothing_pct,
    }


def _controlled_keys(action_keys: Any) -> list[str]:
    """The action keys a correction may change: arm joints and grippers, never the head."""
    keys = []
    for key in action_keys:
        try:
            group = group_key_for(key)
        except ValueError:
            continue
        if not group.endswith("_head"):
            keys.append(key)
    return keys


def _plan_of(info: Any) -> tuple[list[dict[str, float]], int]:
    """The correction plan of a swapped-in chunk's `info`: its points and seq; one zero point if none."""
    correction = info.get("correction") if isinstance(info, dict) else None
    if not isinstance(correction, dict) or correction.get("v") != 1:
        return [{}], 0
    points = correction.get("points")
    if (
        not isinstance(points, list)
        or not 1 <= len(points) <= 2
        or not all(isinstance(p, dict) for p in points)
    ):
        return [{}], 0
    seq = correction.get("seq")
    return points, seq if isinstance(seq, int) and not isinstance(seq, bool) else 0


class DaggerSession:
    """The session's state machine: one `tick` per control period.

    Owns no hardware set-up or tear-down (see `run_session`); it is handed a connected
    robot and leader (no leader in a practice session), the take recorder and the policy
    runner, and is driven by the commands `read_commands` returns.
    """

    def __init__(
        self,
        robot: Any,
        teleop: Any,
        recorder: _Recorder,
        runner: _Runner,
        cfg: DaggerConfig,
        *,
        read_commands: Callable[[], list[Command | Eof | Invalid]],
        emit: Callable[[str], None],
        relax: Callable[[], None],
        stiffen: Callable[[], dict[str, float]],
        loop_watcher: LoopFileWatcher | None = None,
        stop_requested: Callable[[], bool] = lambda: False,
        session_id: str | None = None,
        channel: Any = None,
    ):
        """Wire the session up; nothing moves before `start`.

        Args:
            robot: Connected follower.
            teleop: Connected leader; its ``last_message_age_s`` (when it has one) guards
                the start of a take against a dead stream. ``None`` for a practice
                session: attempts only, every take-over command is refused.
            recorder: Writes the takes.
            runner: Plays the policy.
            cfg: The session's configuration.
            read_commands: Returns the commands that arrived since the last call.
            emit: Writes one protocol line.
            relax: Turns the torque off on every motor.
            stiffen: Turns it back on where the arms are; returns that pose as an action.
            loop_watcher: Live loop settings, ``None`` for fixed ones.
            stop_requested: Polled every tick; ``True`` finishes the session.
            session_id: First part of every attempt id (``[a-z0-9]``); default 8 random
                hex characters.
            channel: The correction channel (`bmh.dagger.correction_channel.CorrectionChannel`);
                ``None``: no correction policy, `practice` / `evaluate` attempts and the
                `correction` command are refused and the status has no ``correction``.
        """
        self._robot = robot
        self._teleop = teleop
        self._recorder = recorder
        self._runner = runner
        self._cfg = cfg
        self._read_commands = read_commands
        self._emit = emit
        self._relax = relax
        self._stiffen = stiffen
        self._loop_watcher = loop_watcher
        self._stop_requested = stop_requested

        self.phase: Phase = "connecting"
        self._history = ActionHistory(max(1, round(cfg.history_s * POLICY_FPS)))
        self._cursor = 0
        self._step_target = 0
        self._home: _HomeRamp | None = None
        self._jitter: _HomeRamp | None = None
        # The last action sent to the robot (what it holds between ticks).
        self._last_sent: dict[str, float] = {}

        self._task = ""
        self._auto_start = True
        self._assist: AssistState = "off"
        self._assist_torque_limit = 0
        # A goal went to the leader since the last release.
        self._assisting = False
        self._gate = AlignGate(cfg.align_hold_s)
        self._align: AlignState | None = None
        self._leader: dict[str, float] | None = None
        self._leader_age_s = 0.0

        self._blend: TakeoverBlend | None = None
        self._take_t0: float | None = None
        self._ticks_in_frame = 0
        self._frame_start = 0.0
        self._max_take_frames = max(1, round(cfg.dataset.episode_time_s * cfg.dataset.fps))
        self._save_pending: bool | None = None

        # Practice attempts. An `attempt` with `home` waits in `_attempt_after_home` while
        # the robot ramps there; `_last_attempt` is the status object of the last judged one.
        self._session_id = session_id if session_id is not None else uuid.uuid4().hex[:8]
        self._attempt_n = 0
        self._attempt: _Attempt | None = None
        self._attempt_after_home: Attempt | None = None
        self._last_attempt: dict[str, object] | None = None

        # Correction policy: the pod's channel, the offsets on the sent actions, the swaps
        # seen so far, and the attempt whose correction stats the status reports.
        self._channel = channel
        self._applier = CorrectionApplier(
            _controlled_keys(robot.action_features), cfg.correction_slew_per_tick, cfg.correction_max_offset
        )
        self._seen_swaps = 0
        self._correction_attempt: _Attempt | None = None

        self._finish = False
        self._reported_phase: Phase | None = None
        self._status_at = 0.0

    # ------------------------------------------------------------------ public

    @property
    def cursor(self) -> int:
        """Frames back from the newest history frame the robot is at."""
        return self._cursor

    @property
    def history(self) -> ActionHistory:
        """The rewind history."""
        return self._history

    @property
    def hold(self) -> dict[str, float]:
        """The pose the robot holds while nothing moves it: the history frame at the cursor."""
        return self._history.at(self._cursor)

    def start(self, pose: dict[str, float], now: float) -> None:
        """Both sides are connected and the arms are at ``pose``: hold it and report ready."""
        self._history.clear()
        self._history.push(pose)
        self._cursor = 0
        self._last_sent = dict(pose)
        self.phase = "paused"
        self._emit(READY_LINE)
        self._emit_status(now, force=True)

    def period_s(self) -> float:
        """Seconds until the next tick is due, by phase."""
        if self.phase in ("running", "attempting"):
            return self._runner.period_s()
        if self.phase in ("aligning", "settling", "recording"):
            return 1.0 / self._cfg.control_fps
        return 1.0 / POLICY_FPS

    def run(
        self,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Tick until the session is finished."""
        while True:
            tick_start = clock()
            if not self.tick(tick_start):
                return
            remaining = self.period_s() - (clock() - tick_start)
            if remaining > 0:
                sleep(remaining)

    def tick(self, now: float) -> bool:
        """One control tick.

        Returns:
            ``False`` once the session is finished (`finish`, stdin EOF or a stop signal);
            the caller then finalizes.
        """
        for item in self._read_commands():
            self._handle(item, now)
        if self._stop_requested() and not self._finish:
            logger.info("Stop signal received — finishing the session.")
            self._finish = True
        if self._finish:
            self._release_assist()
            self.abandon_attempt()
            if self.phase == "saving":
                # Save was pressed just before the end: the take must not be lost to it.
                self._finish_take()
            self.phase = "finishing"
            self._emit_status(now, force=True)
            return False
        self._poll_loop_settings()

        if self.phase == "saving":
            # The tick that ended the take reports `saving`; the next one blocks in the save.
            if self._reported_phase == "saving":
                self._finish_take()
            else:
                self._send(self.hold)
        elif self.phase == "running":
            self._tick_policy(now, record=False)
        elif self.phase == "attempting":
            self._tick_policy(now, record=True)
        elif self.phase == "stepping":
            self._tick_stepping()
        elif self.phase == "homing":
            self._tick_homing(now)
        elif self.phase == "jittering":
            self._tick_jittering(now)
        elif self.phase == "relaxed":
            pass  # torque is off and the arms are in the operator's hands: send nothing
        elif self.phase == "aligning":
            self._tick_aligning(now)
        elif self.phase in ("settling", "recording"):
            self._tick_take(now)
        else:
            self._send(self.hold)  # paused, judging
        if self.phase in ("paused", "stepping", "homing", "jittering", "relaxed", "judging"):
            # A target set while the policy does not drive is still probed (its chunk is
            # dropped), so the app sees `ready` or the error before Run. While judging, a
            # reply that was in flight when the attempt stopped is drained (and dropped).
            self._runner.tick(now)
            self._runner.fire(self._robot.get_observation)
        if self.phase != "aligning" or self._assist != "on":
            # The same tick the arms connect (or the take-over ends): the leader goes limp.
            self._release_assist()
        self._emit_status(now)
        return True

    def abandon_attempt(self) -> None:
        """The session ends (finished, or an error): the pod drops the rows of an unjudged attempt.

        Without it the pod would hold the attempt open and refuse to change its settings.
        """
        attempt = self._attempt
        if attempt is None or attempt.result is not None or self._channel is None:
            return
        attempt.result = "discard"
        self._channel.attempt_end(attempt.id, "discard", attempt.loop, attempt.seq)

    # ---------------------------------------------------------------- commands

    def _handle(self, item: Command | Eof | Invalid, now: float) -> None:
        if isinstance(item, Eof):
            logger.warning("stdin closed (the controller-app is gone) — finishing the session.")
            self._finish = True
            return
        if isinstance(item, Invalid):
            logger.warning("Ignoring an invalid command line: %s", item.error)
            if item.id is not None:
                self._emit(format_ack(item.id, False, item.error))
            return
        error = self._apply(item, now)
        if error is not None:
            logger.warning("command #%d (%s) refused: %s", item.id, type(item).__name__.lower(), error)
        self._emit(format_ack(item.id, error is None, error))

    def _apply(self, cmd: Command, now: float) -> str | None:
        """Carry out one command. Returns why it was refused, or ``None``."""
        phase = self.phase
        if isinstance(cmd, Finish):
            self._finish = True
            return None
        if isinstance(cmd, Policy):
            if self._attempt is not None:
                return "not during an attempt"
            if phase in ("aligning", "settling", "recording", "saving"):
                return "not during a take-over"
            self._runner.set_target(cmd.policy_host, cmd.policy_port, cmd.lang_instruction, cmd.api_token)
            if self._channel is not None:
                self._channel.set_endpoint(
                    cmd.policy_host, cmd.policy_port, cmd.api_token, cmd.lang_instruction
                )
            return None
        if isinstance(cmd, (Run, Attempt)):
            if phase not in ("paused", "stepping"):
                return "not paused"
            if self._runner.policy_state == "none":
                return "no policy set"
            if isinstance(cmd, Attempt):
                refusal = self._correction_refusal(cmd.mode)
                if refusal is not None:
                    return refusal
                if cmd.home is None:
                    self._begin_attempt(cmd, now)
                    return None
                # The attempt begins when the ramp arrives (`_tick_homing`).
                error = self._start_home(cmd.home)
                if error is None:
                    self._attempt_after_home = cmd
                return error
            self._settle_at_cursor()
            self._runner.resume(self.hold)
            self.phase = "running"
            return None
        if isinstance(cmd, Pause):
            if phase == "attempting":
                # Stops the policy; the operator still has to judge it.
                self._end_attempt(now, "pause")
                return None
            if phase == "running":
                self._runner.suspend()
            elif phase == "homing":
                self._end_home()
                self._attempt_after_home = None  # the attempt waiting for the ramp is off
            elif phase != "stepping":
                return "nothing to pause"
            self.phase = "paused"
            return None
        if isinstance(cmd, Outcome):
            if phase not in ("attempting", "judging"):
                return "no attempt to judge"
            if phase == "attempting":
                self._end_attempt(now, None)
            if self._attempt is not None:
                attempt = self._attempt
                attempt.result = cmd.result
                if self._channel is not None:
                    self._channel.attempt_end(attempt.id, cmd.result, attempt.loop, attempt.seq)
            # Saved or dropped on the next tick, the same way as a take.
            self._save_pending = cmd.result == "very_good"
            self.phase = "saving"
            return None
        if isinstance(cmd, Step):
            if phase not in ("paused", "stepping"):
                return "not paused"
            self._step_target = min(cmd.cursor, len(self._history) - 1)
            self.phase = "paused" if self._step_target == self._cursor else "stepping"
            return None
        if isinstance(cmd, Home):
            if phase not in ("paused", "stepping"):
                return "not paused"
            return self._start_home(cmd.pose)
        if isinstance(cmd, Jitter):
            if phase != "paused":
                return "not paused"
            target = {key: value for key, value in cmd.pose.items() if key in self._robot.action_features}
            if not target:
                return "the pose names no joint of this robot"
            self._jitter = _HomeRamp(start=self.hold, target=target)
            self.phase = "jittering"
            return None
        if isinstance(cmd, Relax):
            if phase != "paused":
                return "not paused"
            self._relax()
            self.phase = "relaxed"
            logger.info("Motors relaxed (torque off)")
            return None
        if isinstance(cmd, Hold):
            if phase != "relaxed":
                return "not relaxed"
            pose = self._stiffen()
            # The arms were moved by hand: the old frames no longer lead to where they are.
            self._history.clear()
            self._history.push(pose)
            self._cursor = 0
            self._last_sent = pose
            self.phase = "paused"
            logger.info("Motors stiffened, holding the current pose")
            return None
        if isinstance(cmd, (Align, Assist)) and self._teleop is None:
            # A practice session; `record`, `cancel`, `save` and `discard` are refused by
            # their phase, which only `align` reaches.
            return "this session has no leader"
        if isinstance(cmd, Align):
            if phase not in ("paused", "running", "stepping"):
                return "not paused or running"
            if phase == "running":
                self._runner.suspend()
            self._task = cmd.task
            self._auto_start = cmd.auto_start
            self._set_assist(cmd.assist, cmd.assist_torque_pct)
            self._gate.reset()
            self._align = None
            self._leader = None
            self.phase = "aligning"
            return None
        if isinstance(cmd, Assist):
            if phase != "aligning":
                return "not aligning"
            self._set_assist(cmd.assist, cmd.assist_torque_pct)
            return None
        if isinstance(cmd, Record):
            if phase != "aligning":
                return "not aligning"
            leader = self._read_leader()
            if self._leader_age_s > LEADER_STALE_S:
                return "the leader stream is stale"
            self._begin_take(leader)
            return None
        if isinstance(cmd, Cancel):
            if phase == "settling":
                # Nothing was written yet; the robot stays where the leader took it.
                self._stop_following()
            elif phase != "aligning":
                return "nothing to cancel"
            self.phase = "paused"
            return None
        if isinstance(cmd, (Save, Discard)):
            if phase != "recording":
                return "not recording"
            self._end_take(save=isinstance(cmd, Save))
            return None
        if isinstance(cmd, Correction):
            if phase != "paused":
                return "not paused"
            if self._channel is None or self._channel.state in CORRECTION_OFF_STATES:
                return "correction unavailable on this server"
            self._channel.configure(cmd.points, cmd.bound, cmd.step, cmd.reset)
            return None
        return f"unhandled command {type(cmd).__name__}"

    def _correction_refusal(self, mode: CorrectionMode) -> str | None:
        """Why an attempt in ``mode`` cannot start now, or ``None``."""
        if mode == "baseline":
            return None
        state = self._channel.state if self._channel is not None else None
        if state in CORRECTION_OFF_STATES:
            return "correction unavailable on this server"
        if state == "loading":
            return "the correction is still loading"
        if mode == "practice" and state == "read_only":
            return "another pod of yours is learning this correction; only evaluate here"
        return None

    # ------------------------------------------------------------------ phases

    def _send(self, action: dict[str, float]) -> None:
        self._robot.send_action(action)
        self._last_sent = action

    def _settle_at_cursor(self) -> None:
        """Make the frame at the cursor the newest: what follows starts from here."""
        self._history.truncate(self._cursor)
        self._cursor = 0

    def _start_home(self, pose: Mapping[str, float]) -> str | None:
        """Ramp from the hold pose to ``pose`` (`homing`). Returns why not, or ``None``."""
        target = {key: value for key, value in pose.items() if key in self._robot.action_features}
        if not target:
            return "the Home position names no joint of this robot"
        self._home = _HomeRamp(start=self.hold, target=target)
        self.phase = "homing"
        return None

    def _tick_policy(self, now: float, record: bool) -> None:
        """The policy drives (`running`; `attempting` with ``record``, one frame per action played).

        An attempt's actions get the correction's offset as the last step: the action sent,
        pushed to the history and recorded is the base action plus the applied offset.
        """
        attempt = self._attempt if record else None
        if record and attempt is None:
            raise RuntimeError("attempting without an attempt")
        action = self._runner.tick(now)
        if self._runner.policy_state == "error":
            # Rejected server or failed request (reported by the worker's BMH_TARGET line).
            self._send(self.hold)
            if attempt is not None:
                self._end_attempt(now, "policy_error")
            else:
                self._runner.suspend()
                self.phase = "paused"
            return
        self._adopt_plan(attempt)
        if action is None:
            # The first chunk is on its way: hold (and write nothing yet).
            self._send(self.hold)
            self._fire(attempt, None)
            return
        if attempt is None:
            self._send(action)
            self._history.push(action)
            self._runner.fire(self._robot.get_observation)
            return
        self._applier.step()
        sent = self._applier.apply(action)
        # Observed before the send, and the action recorded is the action sent, as in a take.
        observation = self._robot.get_observation()
        self._send(sent)
        self._history.push(sent)
        self._count_correction(attempt)
        self._recorder.add(observation, sent, attempt.task)
        if self._recorder.frames >= self._max_take_frames:
            logger.info("attempt %s reached dataset.episode_time_s — judging it", attempt.id)
            self._end_attempt(now, "time_limit")
            return
        # The same observation serves the next request.
        self._fire(attempt, observation)

    def _adopt_plan(self, attempt: _Attempt | None) -> None:
        """On the tick a chunk is swapped in, adopt its correction plan (zero when it has none)."""
        swaps = self._runner.swaps
        if swaps == self._seen_swaps:
            return
        self._seen_swaps = swaps
        if attempt is None:
            return  # outside an attempt the offset stays zero
        points, seq = _plan_of(self._runner.swap_info)
        if attempt.mode == "baseline":
            points = [{}]  # the pod answers zero; never apply anything else in a baseline
        ticks_per_point = self._runner.settings.refetch_after / len(points)
        try:
            self._applier.set_plan(points, ticks_per_point, seq)
        except ValueError as e:
            logger.warning("correction plan ignored: %s", e)
            self._applier.set_plan([{}], ticks_per_point, 0)

    def _fire(self, attempt: _Attempt | None, observation: dict[str, Any] | None) -> None:
        """Request the next chunk when due; inside an attempt with the correction block."""

        def get_observation() -> dict[str, Any]:
            # A copy: the worker adds `lang` to it (and the adapter pops the block).
            obs = dict(observation) if observation is not None else self._robot.get_observation()
            block = self._correction_block(attempt)
            if block is not None:
                obs[CORRECTION_KEY] = block
            return obs

        self._runner.fire(get_observation)

    def _correction_block(self, attempt: _Attempt | None) -> dict[str, Any] | None:
        """The request block of the running attempt, or ``None`` (no attempt, no correction)."""
        if attempt is None or not attempt.corrected:
            return None
        report = self._applier.report()
        return {
            "v": 1,
            "attempt_id": attempt.id,
            "mode": attempt.mode,
            "tick": attempt.policy_ticks,
            "seq": self._applier.seq,
            "target": report["target"],
            "offset": report["offset"],
            "last_action": dict(self._last_sent),
        }

    def _count_correction(self, attempt: _Attempt) -> None:
        attempt.policy_ticks += 1
        largest = self._applier.max_abs()
        attempt.applied_max = max(attempt.applied_max, largest)
        if largest > 0 and largest >= CORRECTION_AT_LIMIT * self._correction_bound():
            attempt.at_limit_ticks += 1

    def _correction_bound(self) -> float:
        bounds = self._channel.snapshot().get("bounds") if self._channel is not None else None
        bound = bounds.get("max") if isinstance(bounds, dict) else None
        if isinstance(bound, (int, float)) and not isinstance(bound, bool) and bound > 0:
            return min(float(bound), self._cfg.correction_max_offset)
        return self._cfg.correction_max_offset

    def _begin_attempt(self, cmd: Attempt, now: float) -> None:
        self._settle_at_cursor()
        self._recorder.frames = 0
        self._attempt_n += 1
        self._attempt = _Attempt(
            id=f"{self._session_id}-{self._attempt_n}",
            task=cmd.task,
            t0=now,
            mode=cmd.mode,
            loop=_loop_of(self._runner.settings),
            corrected=self._channel is not None and self._channel.offered,
        )
        self._correction_attempt = self._attempt
        # The offset starts at zero; only a chunk requested from here brings a plan.
        self._applier.reset()
        self._seen_swaps = self._runner.swaps
        if self._channel is not None:
            self._channel.clear_refused()
        self._runner.resume(self.hold)
        self.phase = "attempting"
        logger.info('attempt %s (%s): "%s"', self._attempt.id, cmd.mode, cmd.task)

    def _end_attempt(self, now: float, ended: AttemptEnd | None) -> None:
        """The policy stops; the robot holds the last action sent (the newest history frame).

        That action already contains the applied offset, so resetting the offset to zero
        here moves nothing; the next attempt starts at zero and glides up.
        """
        self._runner.suspend()
        if self._attempt is not None:
            self._attempt.seq = self._applier.seq
        self._applier.reset()
        if self._attempt is not None:
            self._attempt.seconds = now - self._attempt.t0
            self._attempt.ended = ended
        self.phase = "judging"

    def _tick_stepping(self) -> None:
        if self._cursor != self._step_target:
            self._cursor += 1 if self._step_target > self._cursor else -1
        self._send(self.hold)
        if self._cursor == self._step_target:
            self.phase = "paused"

    def _tick_homing(self, now: float) -> None:
        ramp = self._home
        if ramp is None:
            self.phase = "paused"
            return
        if ramp.t0 is None:
            ramp.t0 = now
        alpha = smoothstep(min(1.0, (now - ramp.t0) / self._cfg.home_ramp_s))
        self._send(ramp_pose(ramp.start, ramp.target, alpha))
        if alpha >= 1.0:
            logger.info("Home position reached")
            self._end_home()
            self.phase = "paused"
            pending, self._attempt_after_home = self._attempt_after_home, None
            if pending is not None:
                self._begin_attempt(pending, now)

    def _tick_jittering(self, now: float) -> None:
        ramp = self._jitter
        if ramp is None:
            self.phase = "paused"
            return
        if ramp.t0 is None:
            ramp.t0 = now
        alpha = smoothstep(min(1.0, (now - ramp.t0) / self._cfg.jitter_ramp_s))
        # The keys the target does not list (the arms) keep their start values: they hold.
        action = ramp_pose(ramp.start, ramp.target, alpha)
        self._send(action)
        if alpha >= 1.0:
            # The history keeps its frames; the head stays where it went when stepping back.
            self._history.overlay({key: action[key] for key in ramp.target if key in action})
            self._jitter = None
            self.phase = "paused"

    def _end_home(self) -> None:
        """The rollout before a Home move is over: the history restarts at the pose reached."""
        self._home = None
        self._history.clear()
        self._history.push(self._last_sent)
        self._cursor = 0

    def _read_leader(self) -> dict[str, float]:
        leader = self._teleop.get_action()
        self._leader = leader
        self._leader_age_s = float(getattr(self._teleop, "last_message_age_s", 0.0))
        return leader

    def _set_assist(self, on: bool, torque_pct: int) -> None:
        if not on:
            self._assist = "off"
        elif getattr(self._teleop, "has_feedback", False):
            self._assist = "on"
        else:
            # The leader stream was started without the follower-to-leader channel.
            self._assist = "unavailable"
        self._assist_torque_limit = torque_pct * TORQUE_LIMIT_PER_PCT

    def _pull_leader(self, hold: dict[str, float]) -> None:
        """Send the leader the hold pose of every arm joint whose group follows the leader."""
        locked: frozenset[str] = getattr(self._teleop, "locked_keys", frozenset())
        goal = {key: hold[key] for key in self._teleop.feedback_features if key in hold and key not in locked}
        self._teleop.send_feedback(goal, self._assist_torque_limit)
        self._assisting = True

    def _release_assist(self) -> None:
        if self._assisting and self._teleop is not None:
            self._assisting = False
            self._teleop.release_feedback()

    def _tick_aligning(self, now: float) -> None:
        hold = self.hold
        leader = self._read_leader()
        self._align = alignment(leader, hold, self._cfg.align_arm_tol_deg, self._cfg.align_gripper_tol)
        self._send(hold)
        if self._assist == "on":
            self._pull_leader(hold)
        fresh = self._leader_age_s <= LEADER_STALE_S
        if self._gate.update(self._align.aligned and fresh, now) and self._auto_start:
            self._begin_take(leader)

    def _begin_take(self, leader: dict[str, float]) -> None:
        self._settle_at_cursor()
        self._blend = TakeoverBlend(self.hold, leader, self._cfg.takeover_blend_s)
        self._take_t0 = None
        self._ticks_in_frame = 0
        self._frame_start = 0.0
        self._recorder.frames = 0
        self.phase = "settling"
        logger.info(
            "arms connected (blend %.2f s); recording in %.1f s",
            self._blend.duration_s,
            self._cfg.takeover_settle_s,
        )

    def _tick_take(self, now: float) -> None:
        """Settling or recording: the follower follows the leader, blended in from the hold pose."""
        blend = self._blend
        if blend is None:
            raise RuntimeError("following the leader without a take")
        if self._take_t0 is None:
            self._take_t0 = now
        connected_s = now - self._take_t0
        # 1 µs of slack: tick times are sums of float periods.
        if self.phase == "settling" and connected_s >= self._cfg.takeover_settle_s - 1e-6:
            self.phase = "recording"
            self._ticks_in_frame = 0  # the take's first frame is this tick's
            logger.info('recording: "%s"', self._task)
        writing = self.phase == "recording"
        # A frame every `control_multiplier` ticks, or earlier once the current frame has
        # used up its 1/fps (as `record_loop`: recorded frames come first). While settling the
        # same ticks only feed the rewind history.
        record_tick = (
            self._ticks_in_frame % self._cfg.control_multiplier == 0
            or now - self._frame_start >= 1.0 / self._cfg.dataset.fps
        )
        observation: dict[str, Any] = {}
        if record_tick:
            self._frame_start = now
            self._ticks_in_frame = 0
            if writing:
                observation = self._robot.get_observation()
        action = blend.apply(self._read_leader(), connected_s)
        self._send(action)
        if record_tick:
            if writing:
                # The action recorded is the action sent, as in `record_loop`.
                self._recorder.add(observation, action, self._task)
            self._history.push(action)
        self._ticks_in_frame += 1
        if writing and self._recorder.frames >= self._max_take_frames:
            logger.info("take reached dataset.episode_time_s — saving it")
            self._end_take(save=True)

    def _stop_following(self) -> None:
        # The frame the robot stopped on becomes the newest, so paused holds exactly it.
        if self._last_sent and self._history.at(0) != self._last_sent:
            self._history.push(self._last_sent)
        self._cursor = 0
        self._blend = None

    def _end_take(self, save: bool) -> None:
        self._stop_following()
        self._save_pending = save
        self.phase = "saving"

    def _finish_take(self) -> None:
        """Save or drop the take or attempt. Blocks while videos encode; the servos keep their last goal."""
        attempt = self._attempt
        what = "take" if attempt is None else f"attempt {attempt.id}"
        frames = self._recorder.frames  # `save` / `discard` zero it
        episode: int | None = None
        if self._save_pending:
            if self._recorder.save():
                episode = self._recorder.episodes - 1
                logger.info("%s saved as episode %d", what, episode)
        else:
            self._recorder.discard()
            logger.info("%s discarded", what)
        if attempt is not None:
            # `outcome` set the result before `saving`; `last_attempt` reports it until the next one.
            self._last_attempt = format_last_attempt(attempt.id, attempt.result or "discard", episode, frames)
            self._attempt = None
        self._save_pending = None
        self.phase = "paused"

    # ---------------------------------------------------------------- settings

    def _poll_loop_settings(self) -> None:
        """Pick up live loop settings, answered with a `BMH_LOOP` line like the policy client."""
        if self._loop_watcher is None:
            return
        new = self._loop_watcher.poll()
        current = self._runner.settings
        if new is None or new.seq == current.seq:
            return
        reason = validate_loop_settings(new)
        if reason is not None:
            logger.error("loop settings #%d rejected: %s", new.seq, reason)
            logger.info(format_loop_status(replace(current, seq=new.seq), False, reason))
            return
        self._runner.apply_settings(new)
        logger.info(format_loop_status(new, True, None))

    # ------------------------------------------------------------------ status

    def _emit_status(self, now: float, force: bool = False) -> None:
        interval = 1.0 / (ALIGN_STATUS_HZ if self.phase in ("aligning", "settling") else STATUS_HZ)
        # 1 ms of slack: tick times are sums of float periods and land just short of the interval.
        if not force and self.phase == self._reported_phase and now - self._status_at < interval - 1e-3:
            return
        self._reported_phase = self.phase
        self._status_at = now
        align = None
        if self.phase == "aligning":
            state = self._align
            align = format_align(
                state.diff if state else {},
                bool(state and state.aligned),
                self._leader_age_s * 1000.0,
                self._assist,
            )
        record_in_s = None
        if self.phase == "settling":
            connected_s = 0.0 if self._take_t0 is None else now - self._take_t0
            record_in_s = max(0.0, self._cfg.takeover_settle_s - connected_s)
        attempt = None
        current = self._attempt
        if current is not None and self.phase in ("attempting", "judging", "saving"):
            seconds = now - current.t0 if current.seconds is None else current.seconds
            attempt = format_attempt(current.id, self._recorder.frames, seconds, current.ended)
        self._emit(
            format_status(
                self.phase,
                self._runner.policy_state,  # type: ignore[arg-type]
                len(self._history),
                self._cursor,
                self._recorder.episodes,
                hold=self.hold if self.phase in ("paused", "aligning") else None,
                align=align,
                take_frames=self._recorder.frames
                if self.phase in ("aligning", "settling", "recording", "saving") and attempt is None
                else None,
                record_in_s=record_in_s,
                attempt=attempt,
                last_attempt=self._last_attempt,
                correction=self._correction_status(),
            )
        )

    def _correction_status(self) -> dict[str, object] | None:
        if self._channel is None:
            return None
        stats = self._correction_attempt
        ticks = stats.policy_ticks if stats is not None else 0
        return format_correction(
            self._channel.snapshot(),
            applied_max=stats.applied_max if stats is not None else 0.0,
            at_limit_pct=round(100 * stats.at_limit_ticks / ticks) if stats is not None and ticks else 0,
            seq=self._applier.seq,
        )


def _connect_both(robot: Any, teleop: Any) -> None:
    """Connect the leader stream and the robot side by side; raise the first failure.

    Without a leader (``teleop`` is ``None``, a practice session) only the robot connects.
    """
    if teleop is None:
        robot.connect()
        return
    errors: list[BaseException] = []

    def connect_teleop() -> None:
        try:
            teleop.connect()
        except BaseException as e:  # noqa: BLE001 - re-raised on the main thread
            errors.append(e)

    thread = threading.Thread(target=connect_teleop, name="bmh-dagger-teleop-connect", daemon=True)
    thread.start()
    try:
        robot.connect()
    finally:
        thread.join()
    if errors:
        raise errors[0]


def _emit_line(line: str) -> None:
    print(line, flush=True)


def run_session(
    cfg: DaggerConfig,
    robot: Any,
    teleop: Any,
    *,
    stream: IO[str],
    emit: Callable[[str], None] = _emit_line,
    stop_requested: Callable[[], bool] = lambda: False,
    policy_connect: Callable[[Any], Any] | None = None,
    correction_connect: Callable[[Any, int], Any] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Run one session on a not-yet-connected robot and leader, through to the clean-up.

    Args:
        cfg: The decoded configuration.
        robot: A `bi_so_follower` (its arms' buses are read for the start pose).
        teleop: The leader teleoperator, or ``None`` for a practice session.
        stream: Where the command lines come from (stdin).
        emit: Writes one protocol line (stdout).
        stop_requested: Polled every tick; ``True`` finishes the session (signals).
        policy_connect: Opens a policy client for a target; default is the policy
            client's `_connect_policy`. Tests pass a fake.
        correction_connect: Opens the correction channel's client for an endpoint; default
            a `PolicyClient`. Tests pass a fake.
        clock: Monotonic clock in seconds.
        sleep: Waits out the rest of a tick.

    Returns:
        The process exit code: 0 after a finished session, 1 after an error (reported
        with an ``ERROR`` line once everything is cleaned up).
    """
    # Heavy imports (torch via lerobot.datasets, cv2) only here, after argument errors.
    from bmh.dagger.correction_channel import CorrectionChannel
    from bmh.dagger.correction_link import CorrectionAdapter, CorrectionClient
    from bmh.dagger.policy_runner import PolicyRunner
    from bmh.dagger.recorder import TakeRecorder, open_dataset
    from bmh.scripts.bmh_policy_client import (
        BmhInferenceConfig,
        _connect_policy,
        _initial_loop_settings,
        _present_pose,
        _relax_motors,
        _stiffen_motors,
    )
    from lerobot.datasets import VideoEncodingManager

    error: BaseException | None = None
    runner: PolicyRunner | None = None
    channel: CorrectionChannel | None = None
    session: DaggerSession | None = None
    try:
        dataset = open_dataset(cfg.dataset, robot)
        with VideoEncodingManager(dataset):
            recorder = TakeRecorder(dataset)
            # Errors are caught inside the context: it must exit cleanly, so that it
            # finalizes the episodes saved so far instead of cancelling their videos.
            try:
                _connect_both(robot, teleop)
                logger.info(
                    "%s connected. Recording at %d fps, arm commands at %d Hz",
                    "Robot (no leader: practice session)" if teleop is None else "Robot and leader",
                    cfg.dataset.fps,
                    cfg.control_fps,
                )
                # The adapter and client wrappers carry the correction block and plan
                # (`bmh/dagger/correction_link.py`); without a block they behave as the
                # policy client's.
                adapter = CorrectionAdapter(
                    None, jpeg_quality=cfg.jpeg_quality, joint_names=list(robot.action_features.keys())
                )

                def connect(target: Any) -> Any:
                    if policy_connect is not None:
                        return CorrectionClient(policy_connect(target))
                    return CorrectionClient(
                        _connect_policy(target, adapter, cfg.probe_timeout_ms, cfg.timeout_ms)
                    )

                channel = (
                    CorrectionChannel(timeout_ms=cfg.correction_timeout_ms, make_client=correction_connect)
                    if correction_connect is not None
                    else CorrectionChannel(timeout_ms=cfg.correction_timeout_ms)
                )

                loop_watcher = LoopFileWatcher(Path(cfg.loop_file).expanduser()) if cfg.loop_file else None
                settings = _initial_loop_settings(loop_watcher, BmhInferenceConfig(robot=cfg.robot))
                logger.info(format_loop_status(settings, True, None))
                runner = PolicyRunner(adapter, connect, settings, POLICY_FPS)

                reader = StdinReader(stream)
                reader.start()
                session = DaggerSession(
                    robot,
                    teleop,
                    recorder,
                    runner,
                    cfg,
                    read_commands=reader.drain,
                    emit=emit,
                    relax=lambda: _relax_motors(robot),
                    stiffen=lambda: _stiffen_motors(robot),
                    loop_watcher=loop_watcher,
                    stop_requested=stop_requested,
                    channel=channel,
                )
                session.start(_present_pose(robot), clock())
                session.run(clock, sleep)
            except (Exception, SystemExit) as e:
                logger.exception("session failed")
                error = e
                if session is not None:
                    session.abandon_attempt()  # sent by `channel.close()` below
            finally:
                recorder.discard()
        logger.info("Dataset finalized: %d episode(s) saved.", dataset.num_episodes)
    except (Exception, SystemExit) as e:
        logger.exception("session failed")
        error = error or e
    finally:
        if runner is not None:
            runner.close()
        if channel is not None:
            channel.close()  # after the last attempt end went out
        for name, device in (("robot", robot), ("leader", teleop)):
            if device is None:
                continue  # no leader in a practice session
            try:
                if device.is_connected:
                    device.disconnect()
            except Exception as e:
                logger.error("Error disconnecting the %s: %s", name, e)
    if error is not None:
        emit(f"{ERROR_PREFIX}{type(error).__name__}: {error}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> None:
    """Entry point of `bmh-dagger`."""
    parser = argparse.ArgumentParser(
        prog="bmh-dagger",
        description="DAgger recording session on the Handsome Jovis, driven by JSON commands on stdin.",
    )
    parser.add_argument("--config", required=True, type=Path, help="Path to the DaggerConfig JSON file")
    args = parser.parse_args(argv)

    from lerobot.robots import make_robot_from_config
    from lerobot.teleoperators import make_teleoperator_from_config
    from lerobot.utils.import_utils import register_third_party_plugins
    from lerobot.utils.utils import init_logging

    init_logging()
    register_third_party_plugins()
    try:
        cfg = load_dagger_config(args.config)
    except (OSError, ValueError) as e:
        _emit_line(f"{ERROR_PREFIX}{e}")
        sys.exit(1)

    # SIGTERM / SIGINT finish the session through the normal path (finalize, disconnect).
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())

    robot = make_robot_from_config(cfg.robot)
    teleop = make_teleoperator_from_config(cfg.teleop) if cfg.teleop is not None else None
    sys.exit(run_session(cfg, robot, teleop, stream=sys.stdin, stop_requested=stop.is_set))


if __name__ == "__main__":
    main()
