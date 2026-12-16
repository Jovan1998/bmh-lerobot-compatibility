"""BMH: `BusHealth` — a follower arm reads through a short bus glitch and records what led to it.

The bus and the clock are fakes: a read fails as often as a test says, and time only moves
when the code under test sleeps or a test advances it.
"""

import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from lerobot.motors import Motor, MotorNormMode
from lerobot.robots.so_follower.bus_health import BusHealth
from tests.mocks.mock_motors_bus import MockMotorsBus

MOTORS = {"shoulder_pan": 7, "shoulder_lift": 6, "gripper": 1}
LOGGER = "lerobot.robots.so_follower.bus_health"


def _glitch(motor_id: int = 6) -> ConnectionError:
    """What `SerialMotorsBus.sync_read` raises: its own framing around rustypot's reason."""
    error = ConnectionError("Failed to sync read 'Present_Position' from motor IDs [7, 6, 1] after 1 tries.")
    error.__cause__ = RuntimeError(f"motor {motor_id}: Parsing error")
    return error


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _Bus:
    """Registers by name; `failures[register]` is how many of the next reads of it fail."""

    def __init__(self) -> None:
        self.motors = {name: SimpleNamespace(id=id_) for name, id_ in MOTORS.items()}
        self.torque_commanded = dict.fromkeys(MOTORS.values(), True)
        self.registers: dict[str, dict[str, int | float]] = {
            "Present_Position": {"shoulder_pan": 1.5, "shoulder_lift": -20.0, "gripper": 40.0},
            "Present_Voltage": dict.fromkeys(MOTORS, 121),
            "Present_Current": dict.fromkeys(MOTORS, 10),
            "Present_Temperature": dict.fromkeys(MOTORS, 33),
            "Torque_Enable": dict.fromkeys(MOTORS, 1),
        }
        self.failures: dict[str, int] = {}
        self.reads: list[str] = []

    def sync_read(self, data_name, motors=None, *, normalize=True):
        self.reads.append(data_name)
        if self.failures.get(data_name, 0) > 0:
            self.failures[data_name] -= 1
            raise _glitch()
        values = self.registers[data_name]
        return {name: values[name] for name in (motors or values)}

    def count(self, data_name: str) -> int:
        return self.reads.count(data_name)


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def bus() -> _Bus:
    return _Bus()


def _health(bus: _Bus, clock: _Clock, **kwargs) -> BusHealth:
    return BusHealth(bus, "so_follower_right", clock=clock, sleep=clock.sleep, **kwargs)


def _messages(caplog, level: int) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno == level]


# --- patient read ------------------------------------------------------------------------


def test_a_clean_read_is_one_bus_call_and_no_log_line(bus, clock, caplog):
    health = _health(bus, clock)

    assert health.read_positions() == bus.registers["Present_Position"]

    assert bus.reads == ["Present_Position"]
    assert clock.sleeps == []
    assert caplog.records == []


def test_a_glitch_the_immediate_retry_absorbs_is_logged(bus, clock, caplog):
    """Upstream retried inside rustypot and left no trace; now every glitch counts."""
    health = _health(bus, clock)
    bus.failures["Present_Position"] = 1

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        positions = health.read_positions()

    assert positions == bus.registers["Present_Position"]
    assert clock.sleeps == []  # the second try came at once
    assert "Torque_Enable" not in bus.reads  # no pause, so no servo can have restarted meanwhile
    warnings = _messages(caplog, logging.WARNING)
    assert warnings[0] == (
        "so_follower_right: position read answered on try 2 after 0 ms (motor 6: Parsing error)"
    )


def test_a_longer_glitch_is_bridged_with_growing_pauses(bus, clock):
    health = _health(bus, clock, immediate_retries=2)
    bus.failures["Present_Position"] = 5

    assert health.read_positions() == bus.registers["Present_Position"]

    # tries 1-3 back to back, then a pause before each of tries 4, 5 and 6
    assert clock.sleeps == pytest.approx([0.010, 0.020, 0.040])
    assert bus.count("Present_Position") == 6
    assert bus.count("Torque_Enable") == 1  # it waited, so it checks that nothing restarted


def test_the_read_fails_once_the_window_is_used_up(bus, clock):
    health = _health(bus, clock, immediate_retries=2, retry_window_s=0.5)
    bus.failures["Present_Position"] = 1000

    with pytest.raises(ConnectionError) as failure:
        health.read_positions()

    # 10 + 20 + 40 + 80 + 160 ms, then what is left of the 500 ms
    assert clock.sleeps == pytest.approx([0.010, 0.020, 0.040, 0.080, 0.160, 0.190])
    assert str(failure.value) == (
        "so_follower_right: 'Present_Position' read failed 9 times in 500 ms: motor 6: Parsing error"
    )


def test_without_a_window_it_gives_up_after_the_immediate_retries(bus, clock):
    """`read_retry_window_s: 0` is upstream's behaviour: three tries, no pause."""
    health = _health(bus, clock, immediate_retries=2, retry_window_s=0)
    bus.failures["Present_Position"] = 1000

    with pytest.raises(ConnectionError, match="read failed 3 times"):
        health.read_positions()

    assert clock.sleeps == []


def test_a_motor_that_restarted_stops_the_run(bus, clock):
    """The read came back, but shoulder_lift lost power meanwhile: its torque is off by itself."""
    health = _health(bus, clock)
    bus.failures["Present_Position"] = 5
    bus.registers["Torque_Enable"]["shoulder_lift"] = 0

    with pytest.raises(ConnectionError, match=r"'shoulder_lift' \(motor ID 6\) lost power and restarted"):
        health.read_positions()


def test_an_arm_relaxed_on_purpose_is_not_taken_for_a_restart(bus, clock):
    health = _health(bus, clock)
    bus.failures["Present_Position"] = 5
    bus.torque_commanded = dict.fromkeys(MOTORS.values(), False)
    bus.registers["Torque_Enable"] = dict.fromkeys(MOTORS, 0)

    assert health.read_positions() == bus.registers["Present_Position"]
    assert "Torque_Enable" not in bus.reads


def test_only_the_motors_told_to_hold_are_checked(bus, clock):
    health = _health(bus, clock)
    bus.failures["Present_Position"] = 5
    bus.torque_commanded[MOTORS["gripper"]] = False
    bus.registers["Torque_Enable"]["gripper"] = 0

    assert health.read_positions() == bus.registers["Present_Position"]


def test_warnings_are_limited_to_one_per_second(bus, clock, caplog):
    health = _health(bus, clock, telemetry_hz=0)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        for _ in range(4):
            bus.failures["Present_Position"] = 1
            health.read_positions()
            clock.now += 0.1
        clock.now += 1.0
        bus.failures["Present_Position"] = 1
        health.read_positions()

    warnings = _messages(caplog, logging.WARNING)
    assert len(warnings) == 2
    assert warnings[1].endswith("[3 more like it not logged]")


def test_a_failed_telemetry_read_does_not_hide_the_retried_position_read(bus, clock, caplog):
    """A glitch often hits a telemetry read first; the position read right after it must still be
    logged with its tries and milliseconds, and each kind counts only its own skipped lines."""
    health = _health(bus, clock)
    clock.now += 1.0

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        bus.failures["Present_Voltage"] = 1
        health.sample()
        clock.now += 0.033  # the next tick meets the rest of the glitch
        bus.failures["Present_Position"] = 1
        health.read_positions()
        clock.now += 0.1
        bus.failures["Present_Position"] = 1
        health.read_positions()  # a second position line within the second: counted
        clock.now += 1.0
        bus.failures["Present_Voltage"] = 1
        health.sample()
        bus.failures["Present_Position"] = 1
        health.read_positions()

    # The flight recorder's dump lines carry no colon after the label.
    lines = [m for m in _messages(caplog, logging.WARNING) if m.startswith("so_follower_right: ")]
    telemetry = "so_follower_right: telemetry read failed (motor 6: Parsing error)"
    position = "so_follower_right: position read answered on try 2 after 0 ms (motor 6: Parsing error)"
    assert lines == [telemetry, position, telemetry, f"{position} [1 more like it not logged]"]


# --- flight recorder ---------------------------------------------------------------------


def test_samples_are_taken_at_the_configured_rate(bus, clock):
    health = _health(bus, clock, telemetry_hz=3.0)

    for _ in range(30 * 20 + 1):  # twenty seconds of a 30 Hz loop
        clock.now += 1 / 30
        health.sample()

    assert bus.count("Present_Voltage") == 60
    assert bus.count("Present_Current") == 60
    assert bus.count("Present_Temperature") == 1  # once per 30 s


def test_nothing_is_logged_while_all_is_well(bus, clock, caplog):
    health = _health(bus, clock, telemetry_summary_s=300)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        for _ in range(30 * 60):  # one minute
            clock.now += 1 / 30
            health.sample()

    assert caplog.records == []


def test_a_retried_read_dumps_the_seconds_before_it(bus, clock, caplog):
    health = _health(bus, clock, telemetry_hz=3.0, telemetry_window_s=10.0)
    for second in range(20):  # 20 s of samples: only the last 10 s are kept
        bus.registers["Present_Voltage"]["shoulder_lift"] = 121 - second
        for _ in range(3):
            clock.now += 1 / 3 + 1e-6
            health.sample()
    bus.registers["Present_Current"]["shoulder_lift"] = 32768 + 400  # direction bit set
    bus.failures["Present_Position"] = 1

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        health.read_positions()

    warnings = _messages(caplog, logging.WARNING)
    assert warnings[1].startswith("so_follower_right flight recorder: 30 samples over the last 9.")
    lift = next(line for line in warnings if "shoulder_lift(6)" in line)
    volts, milliamps = lift.split(" V: ")[1].split(" | mA: ")
    assert volts.split()[0] == "11.1" and volts.split()[-1] == "10.2"  # 10 s ago ... now
    assert milliamps.split()[-1] == "2600"  # the fresh sample: 400 units of 6.5 mA, sign dropped
    assert "33°C" in lift
    assert len(warnings) == 2 + len(MOTORS)


def test_the_buffer_is_dumped_once_per_window(bus, clock, caplog):
    health = _health(bus, clock, telemetry_window_s=10.0)
    clock.now += 1.0
    health.sample()

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        for _ in range(3):
            bus.failures["Present_Position"] = 1
            health.read_positions()
            clock.now += 2.0

    headers = [m for m in _messages(caplog, logging.WARNING) if "flight recorder" in m]
    assert len(headers) == 1


def test_a_failed_telemetry_read_never_reaches_the_loop(bus, clock, caplog):
    health = _health(bus, clock)
    clock.now += 1.0
    health.sample()
    bus.failures["Present_Current"] = 1
    clock.now += 1.0

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        health.sample()

    warnings = _messages(caplog, logging.WARNING)
    assert warnings[0] == "so_follower_right: telemetry read failed (motor 6: Parsing error)"
    assert any("flight recorder: 1 samples" in m for m in warnings)


def test_a_summary_line_every_five_minutes(bus, clock, caplog):
    health = _health(bus, clock, telemetry_summary_s=300.0)
    bus.failures["Present_Position"] = 1
    health.read_positions()

    with caplog.at_level(logging.INFO, logger=LOGGER):
        for tick in range(30 * 301):
            if tick == 30 * 150:  # half way the shoulder starts to lift something
                bus.registers["Present_Voltage"]["shoulder_lift"] = 109
                bus.registers["Present_Current"]["shoulder_lift"] = 280
                bus.registers["Present_Temperature"]["shoulder_lift"] = 47
            clock.now += 1 / 30
            health.sample()

    (summary,) = _messages(caplog, logging.INFO)
    assert summary.startswith("so_follower_right telemetry over 300 s (90")  # 3 Hz
    assert "shoulder_lift(6) 10.9-12.1 V, max 1820 mA, 47°C" in summary
    assert "shoulder_pan(7) 12.1-12.1 V, max 65 mA, 33°C" in summary
    assert summary.endswith("retried reads 1, failed telemetry reads 0")


def test_close_writes_the_summary_of_a_short_run(bus, clock, caplog):
    """Many crashes come within the first minute: such a run still leaves its numbers."""
    health = _health(bus, clock)
    clock.now += 1.0
    health.sample()

    with caplog.at_level(logging.INFO, logger=LOGGER):
        health.close()

    (summary,) = _messages(caplog, logging.INFO)
    assert "telemetry over 1 s (1 samples)" in summary


def test_close_is_silent_when_nothing_was_recorded(bus, clock, caplog):
    health = _health(bus, clock)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        health.close()

    assert caplog.records == []


def test_the_recorder_can_be_turned_off(bus, clock, caplog):
    health = _health(bus, clock, telemetry_hz=0)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        for _ in range(100):
            clock.now += 1.0
            health.sample()
        bus.failures["Present_Position"] = 1
        health.read_positions()
        health.close()

    assert set(bus.reads) == {"Present_Position"}
    assert not any("flight recorder" in m for m in _messages(caplog, logging.WARNING))
    assert len(_messages(caplog, logging.INFO)) == 1  # the summary still counts the retried read


# --- through the real bus class ----------------------------------------------------------


class _ServoOutage:
    """A servo on a `MockMotorsBus` that stops answering, and answers again after some pauses."""

    def __init__(self, bus: MockMotorsBus, motor_id: int, pauses: int, restarts: bool = False):
        self.bus, self.motor_id, self.pauses_left, self.restarts = bus, motor_id, pauses, restarts
        self.slept: list[float] = []
        bus._bus.absent.add(motor_id)

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.pauses_left -= 1
        if self.pauses_left == 0:
            self.bus._bus.absent.discard(self.motor_id)
            if self.restarts:  # back from a power loss: the servo forgot that it was holding
                self.bus._bus.seed(self.motor_id, "torque_enable", 0)


@pytest.fixture
def real_bus():
    bus = MockMotorsBus(
        "/dev/dummy-port",
        {
            "shoulder_pan": Motor(7, "model_2", MotorNormMode.DEGREES),
            "shoulder_lift": Motor(6, "model_2", MotorNormMode.DEGREES),
            "gripper": Motor(1, "model_2", MotorNormMode.RANGE_0_100),
        },
    )
    bus.connect(handshake=False)
    for id_ in bus.ids:
        bus._bus.seed(id_, "present_position", 2000 + id_)
    bus.enable_torque()
    with patch.object(MockMotorsBus, "_normalize", side_effect=lambda ids_values: ids_values):
        yield bus


def test_a_servo_outage_is_bridged_on_the_real_bus(real_bus, caplog):
    outage = _ServoOutage(real_bus, motor_id=6, pauses=3)
    health = BusHealth(real_bus, "so_follower_right", telemetry_hz=0, sleep=outage.sleep)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        positions = health.read_positions()

    assert positions == {"shoulder_pan": 2007, "shoulder_lift": 2006, "gripper": 2001}
    assert outage.slept == pytest.approx([0.010, 0.020, 0.040])
    (warning,) = _messages(caplog, logging.WARNING)
    assert "position read answered on try 6" in warning and "(Timeout error)" in warning


def test_a_servo_restart_is_caught_on_the_real_bus(real_bus):
    outage = _ServoOutage(real_bus, motor_id=6, pauses=3, restarts=True)
    health = BusHealth(real_bus, "so_follower_right", telemetry_hz=0, sleep=outage.sleep)

    with pytest.raises(ConnectionError, match=r"'shoulder_lift' \(motor ID 6\) lost power and restarted"):
        health.read_positions()


def test_a_relaxed_arm_is_not_a_restart_on_the_real_bus(real_bus):
    real_bus.disable_torque()
    outage = _ServoOutage(real_bus, motor_id=6, pauses=3, restarts=True)
    health = BusHealth(real_bus, "so_follower_right", telemetry_hz=0, sleep=outage.sleep)

    assert health.read_positions()["shoulder_lift"] == 2006


def test_start_forgets_the_previous_connection(bus, clock, caplog):
    health = _health(bus, clock)
    clock.now += 1.0
    health.sample()

    health.start()

    with caplog.at_level(logging.INFO, logger=LOGGER):
        health.close()
    assert caplog.records == []
