"""`bmh-dagger` wire contract: stdin command lines in, `BMH_DAGGER` / ack lines out."""

import io
import json
import time

import pytest

from bmh.dagger.protocol import (
    ACK_PREFIX,
    STATUS_PREFIX,
    Align,
    Assist,
    Attempt,
    Cancel,
    Correction,
    Discard,
    Eof,
    Finish,
    Hold,
    Home,
    Invalid,
    Jitter,
    Outcome,
    Pause,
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
    parse_command,
    parse_line,
)


def _line(**fields) -> str:
    return json.dumps(fields)


# --------------------------------------------------------------------------- accept


@pytest.mark.parametrize(
    "cmd, cls",
    [
        ("run", Run),
        ("pause", Pause),
        ("record", Record),
        ("cancel", Cancel),
        ("save", Save),
        ("discard", Discard),
        ("finish", Finish),
        ("relax", Relax),
        ("hold", Hold),
    ],
)
def test_plain_commands(cmd, cls):
    assert parse_command(_line(id=7, cmd=cmd)) == cls(7)


def test_policy_is_stripped_and_hides_the_token():
    cmd = parse_command(
        _line(
            id=1,
            cmd="policy",
            policy_host=" 1.2.3.4 ",
            policy_port=5555,
            api_token=" secret ",
            lang_instruction="  put the cube in the bowl ",
        )
    )
    assert cmd == Policy(1, "1.2.3.4", 5555, "put the cube in the bowl", "secret")
    assert "secret" not in repr(cmd)


def test_policy_token_is_optional():
    cmd = parse_command(_line(id=1, cmd="policy", policy_host="h", policy_port=1, lang_instruction="x"))
    assert isinstance(cmd, Policy) and cmd.api_token == ""


def test_step_home_and_align():
    assert parse_command(_line(id=4, cmd="step", cursor=45)) == Step(4, 45)
    assert parse_command(_line(id=4, cmd="step", cursor=0)) == Step(4, 0)
    assert parse_command(_line(id=5, cmd="home", pose={"left_shoulder_pan.pos": 0, "g": 2.5})) == Home(
        5, {"left_shoulder_pan.pos": 0.0, "g": 2.5}
    )
    assert parse_command(_line(id=6, cmd="align", task=" fold ")) == Align(6, "fold", True, False, 10)
    assert parse_command(
        _line(id=6, cmd="align", task="fold", auto_start=False, assist=True, assist_torque_pct=20)
    ) == Align(6, "fold", False, True, 20)


def test_jitter():
    pose = {"left_head_pan.pos": 3.2, "left_head_tilt.pos": -11}
    assert parse_command(_line(id=13, cmd="jitter", pose=pose)) == Jitter(
        13, {"left_head_pan.pos": 3.2, "left_head_tilt.pos": -11.0}
    )


def test_assist():
    assert parse_command(_line(id=12, cmd="assist", assist=True, assist_torque_pct=15)) == Assist(
        12, True, 15
    )
    assert parse_command(_line(id=12, cmd="assist", assist=True)) == Assist(12, True, 10)
    assert parse_command(_line(id=12, cmd="assist")) == Assist(12, False, 10)


def test_attempt_with_and_without_home():
    assert parse_command(_line(id=16, cmd="attempt", task=" fold ")) == Attempt(16, "fold", None)
    assert parse_command(_line(id=16, cmd="attempt", task="fold", home=None)) == Attempt(16, "fold", None)
    assert parse_command(
        _line(id=16, cmd="attempt", task="fold", home={"left_shoulder_pan.pos": 0, "g": 2.5})
    ) == Attempt(16, "fold", {"left_shoulder_pan.pos": 0.0, "g": 2.5})


@pytest.mark.parametrize("result", ["failure", "success", "very_good", "discard"])
def test_outcome(result):
    assert parse_command(_line(id=17, cmd="outcome", result=result)) == Outcome(17, result)


# --------------------------------------------------------------------------- reject


@pytest.mark.parametrize(
    "line, match",
    [
        ("not json", "not JSON"),
        ("[1]", "expected a JSON object"),
        (_line(cmd="run"), "'id' must be a non-negative integer"),
        (_line(id="1", cmd="run"), "'id' must be"),
        (_line(id=True, cmd="run"), "'id' must be"),
        (_line(id=-1, cmd="run"), "'id' must be"),
        (_line(id=1), "unknown cmd None"),
        (_line(id=1, cmd="dance"), "unknown cmd 'dance'"),
        (_line(id=1, cmd="step"), "'cursor' must be a non-negative integer"),
        (_line(id=1, cmd="step", cursor=-1), "'cursor' must be"),
        (_line(id=1, cmd="step", cursor=1.5), "'cursor' must be"),
        (_line(id=1, cmd="step", cursor=True), "'cursor' must be"),
        (_line(id=1, cmd="home"), "'pose' must be a non-empty object"),
        (_line(id=1, cmd="home", pose={}), "'pose' must be a non-empty object"),
        (_line(id=1, cmd="home", pose={"j": "1"}), "must be a finite number"),
        (_line(id=1, cmd="home", pose={"j": True}), "must be a finite number"),
        ('{"id": 1, "cmd": "home", "pose": {"j": NaN}}', "must be a finite number"),
        (_line(id=1, cmd="jitter"), "'pose' must be a non-empty object"),
        (_line(id=1, cmd="jitter", pose={}), "'pose' must be a non-empty object"),
        (_line(id=1, cmd="jitter", pose={"left_head_pan.pos": "3"}), "must be a finite number"),
        (_line(id=1, cmd="align"), "'task' must be a non-empty string"),
        (_line(id=1, cmd="align", task="  "), "'task' must be a non-empty string"),
        (_line(id=1, cmd="align", task="t", assist_torque_pct=0), "'assist_torque_pct' must be"),
        (_line(id=1, cmd="align", task="t", assist_torque_pct=21), "'assist_torque_pct' must be"),
        (_line(id=1, cmd="align", task="t", assist_torque_pct=10.0), "'assist_torque_pct' must be"),
        (_line(id=1, cmd="align", task="t", auto_start="yes"), "'auto_start' must be a boolean"),
        (_line(id=1, cmd="align", task="t", assist=1), "'assist' must be a boolean"),
        (_line(id=1, cmd="assist", assist="on"), "'assist' must be a boolean"),
        (_line(id=1, cmd="assist", assist=True, assist_torque_pct=0), "'assist_torque_pct' must be"),
        (_line(id=1, cmd="assist", assist=True, assist_torque_pct=21), "'assist_torque_pct' must be"),
        (_line(id=1, cmd="policy", policy_port=1, lang_instruction="x"), "'policy_host' must be"),
        (_line(id=1, cmd="policy", policy_host="h", lang_instruction="x"), "'policy_port' must be"),
        (
            _line(id=1, cmd="policy", policy_host="h", policy_port=70000, lang_instruction="x"),
            "'policy_port' must be",
        ),
        (_line(id=1, cmd="policy", policy_host="h", policy_port=1), "'lang_instruction' must be"),
        (
            _line(id=1, cmd="policy", policy_host="h", policy_port=1, lang_instruction="x", api_token=5),
            "'api_token' must be a string",
        ),
        (_line(id=1, cmd="attempt"), "'task' must be a non-empty string"),
        (_line(id=1, cmd="attempt", task=" "), "'task' must be a non-empty string"),
        (_line(id=1, cmd="attempt", task="t", home={}), "'home' must be a non-empty object"),
        (_line(id=1, cmd="attempt", task="t", home=[1.0]), "'home' must be a non-empty object"),
        (_line(id=1, cmd="attempt", task="t", home={"j": "1"}), "'home' position for 'j' must be a finite"),
        (_line(id=1, cmd="outcome"), "'result' must be one of 'failure', 'success', 'very_good', 'discard'"),
        (_line(id=1, cmd="outcome", result="great"), "'result' must be one of .*got 'great'"),
        (_line(id=1, cmd="outcome", result="VERY_GOOD"), "'result' must be one of"),
    ],
)
def test_rejections_name_the_problem(line, match):
    with pytest.raises(ValueError, match=match):
        parse_command(line)


def test_parse_line_keeps_the_id_of_a_rejected_command():
    assert parse_line(_line(id=9, cmd="dance")) == Invalid("unknown cmd 'dance'", 9)
    assert parse_line("garbage").id is None
    assert parse_line(_line(cmd="run")).id is None
    assert parse_line(_line(id=3, cmd="run")) == Run(3)
    assert parse_line(_line(id=10, cmd="stiffen")) == Invalid("unknown cmd 'stiffen'", 10)


# --------------------------------------------------------------------------- output


def _payload(line: str, prefix: str) -> dict:
    assert line.startswith(prefix)
    return json.loads(line[len(prefix) :])


def test_ack_lines():
    assert format_ack(6, True) == 'BMH_DAGGER_ACK {"id": 6, "ok": true}'
    assert format_ack(7, False, "not aligning") == (
        'BMH_DAGGER_ACK {"id": 7, "ok": false, "error": "not aligning"}'
    )
    assert _payload(format_ack(1, True), ACK_PREFIX) == {"id": 1, "ok": True}


def test_status_line_minimal():
    line = format_status("running", "ready", 412, 0, 3)
    assert (
        line
        == 'BMH_DAGGER {"phase": "running", "policy": "ready", "history": 412, "cursor": 0, "episodes": 3}'
    )


def test_status_line_with_hold_align_and_take_in_fixed_order():
    align = format_align({"left_shoulder_pan.pos": -3.2049, "g": 0.004}, False, 14.4, "off")
    line = format_status(
        "aligning",
        "ready",
        412,
        0,
        3,
        hold={"left_shoulder_pan.pos": 12.3456},
        align=align,
        take_frames=0,
    )
    payload = _payload(line, STATUS_PREFIX)
    assert payload == {
        "phase": "aligning",
        "policy": "ready",
        "history": 412,
        "cursor": 0,
        "episodes": 3,
        "hold": {"left_shoulder_pan.pos": 12.35},
        "align": {
            "diff": {"left_shoulder_pan.pos": -3.2, "g": 0.0},
            "aligned": False,
            "leader_age_ms": 14,
            "assist": "off",
        },
        "take": {"frames": 0},
    }
    assert list(payload) == ["phase", "policy", "history", "cursor", "episodes", "hold", "align", "take"]
    assert list(payload["align"]) == ["diff", "aligned", "leader_age_ms", "assist"]
    assert "\n" not in line


def test_status_line_while_settling_says_when_the_recording_starts():
    line = format_status("settling", "ready", 412, 0, 3, take_frames=0, record_in_s=2.3456)
    assert _payload(line, STATUS_PREFIX)["take"] == {"frames": 0, "record_in_s": 2.35}


def test_attempt_objects():
    assert format_attempt("7c1e9a04-2", 130, 4.5249) == {"id": "7c1e9a04-2", "frames": 130, "seconds": 4.52}
    assert format_attempt("7c1e9a04-2", 412, 13.9, "pause") == {
        "id": "7c1e9a04-2",
        "frames": 412,
        "seconds": 13.9,
        "ended": "pause",
    }
    assert format_last_attempt("7c1e9a04-2", "very_good", 3, 412) == {
        "id": "7c1e9a04-2",
        "result": "very_good",
        "episode": 3,
        "frames": 412,
    }
    assert format_last_attempt("7c1e9a04-3", "discard", None, 20)["episode"] is None


def test_status_line_appends_attempt_and_last_attempt_after_take():
    line = format_status(
        "judging",
        "ready",
        413,
        0,
        3,
        hold={"j": 1.0},
        take_frames=0,
        attempt=format_attempt("7c1e9a04-3", 412, 13.9, "time_limit"),
        last_attempt=format_last_attempt("7c1e9a04-2", "success", None, 300),
    )
    payload = _payload(line, STATUS_PREFIX)
    assert list(payload) == [
        "phase",
        "policy",
        "history",
        "cursor",
        "episodes",
        "hold",
        "take",
        "attempt",
        "last_attempt",
    ]
    assert list(payload["attempt"]) == ["id", "frames", "seconds", "ended"]
    assert payload["last_attempt"] == {
        "id": "7c1e9a04-2",
        "result": "success",
        "episode": None,
        "frames": 300,
    }
    assert '"episode": null' in line
    # Without them the line is what an older app has always parsed.
    assert "attempt" not in format_status("paused", "ready", 1, 0, 0)


# --------------------------------------------------------------------------- stdin


def _drain_until(reader: StdinReader, count: int) -> list:
    items: list = []
    deadline = time.monotonic() + 5
    while len(items) < count:
        assert time.monotonic() < deadline, f"only {items} arrived"
        items.extend(reader.drain())
        time.sleep(0.005)
    return items


def test_stdin_reader_delivers_lines_in_order_then_eof():
    stream = io.StringIO(
        "\n".join([_line(id=1, cmd="run"), "", "garbage", _line(id=2, cmd="step", cursor=3)]) + "\n"
    )
    reader = StdinReader(stream)
    assert reader.drain() == []
    reader.start()
    items = _drain_until(reader, 4)
    assert items[0] == Run(1)
    assert isinstance(items[1], Invalid) and items[1].id is None
    assert items[2] == Step(2, 3)
    assert items[3] == Eof()
    assert reader.drain() == []


# --------------------------------------------------------------------------- correction policy


@pytest.mark.parametrize("mode", ["baseline", "practice", "evaluate"])
def test_an_attempt_carries_its_correction_mode(mode):
    assert parse_command(_line(id=16, cmd="attempt", task="fold", mode=mode)).mode == mode


def test_an_attempt_without_a_mode_is_a_baseline():
    assert parse_command(_line(id=16, cmd="attempt", task="fold")) == Attempt(16, "fold", None, "baseline")


@pytest.mark.parametrize("mode", ["explore", "", None, 1])
def test_an_unknown_mode_is_refused(mode):
    with pytest.raises(ValueError, match="'mode' must be one of"):
        parse_command(_line(id=16, cmd="attempt", task="fold", mode=mode))


def test_the_correction_command():
    assert parse_command(
        _line(id=21, cmd="correction", points=2, bound=5.0, step=0.75, reset=False)
    ) == Correction(21, 2, 5.0, 0.75, False)
    assert parse_command(_line(id=21, cmd="correction", points=1, bound=8, step=1.5)) == Correction(
        21, 1, 8.0, 1.5, False
    )
    assert parse_command(_line(id=21, cmd="correction", points=1, bound=1, step=0.25, reset=True)).reset


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"points": 3, "bound": 5, "step": 1}, "'points' must be 1 or 2"),
        ({"points": True, "bound": 5, "step": 1}, "'points' must be 1 or 2"),
        ({"points": 1, "bound": 0.5, "step": 1}, "'bound' must be in [1, 8]"),
        ({"points": 1, "bound": 9, "step": 1}, "'bound' must be in [1, 8]"),
        ({"points": 1, "bound": 5, "step": 2}, "'step' must be in [0.25, 1.5]"),
        ({"points": 1, "bound": "5", "step": 1}, "'bound' must be a number"),
        ({"points": 1, "bound": 5}, "'step' must be a number"),
        ({"points": 1, "bound": 5, "step": 1, "reset": "yes"}, "'reset' must be a boolean"),
    ],
)
def test_correction_settings_out_of_range_are_refused(fields, error):
    with pytest.raises(ValueError) as e:
        parse_command(_line(id=21, cmd="correction", **fields))
    assert error in str(e.value)


def test_the_correction_status_object():
    pod = {
        "v": 1,
        "state": "learning",
        "writable": True,
        "attempts": 12,
        "updates": 340,
        "buffer_rows": 5120,
        "last_learning": {"updates": 84, "seconds": 0.9},
        "points": 1,
        "bounds": {"max": 5.0, "step": 0.75},
        "loop": None,
    }
    assert format_correction(pod, applied_max=0.4234, at_limit_pct=12, seq=88) == {
        "state": "learning",
        "writable": True,
        "attempts": 12,
        "updates": 340,
        "buffer_rows": 5120,
        "last_learning": {"updates": 84, "seconds": 0.9},
        "applied_max": 0.42,
        "at_limit_pct": 12,
        "seq": 88,
        "points": 1,
        "bound": 5.0,
        "step": 0.75,
    }
    off = format_correction(
        {"state": "unreachable", "error": "no answer", "refused": "x"}, applied_max=0, at_limit_pct=0, seq=0
    )
    assert (off["state"], off["writable"], off["bound"], off["error"], off["refused"]) == (
        "unreachable",
        False,
        None,
        "no answer",
        "x",
    )


def test_the_correction_reports_what_was_learned_and_storage_trouble_when_the_pod_does():
    pod = {"state": "loading", "learned_attempts": 11, "storage_error": "Storing an attempt failed"}
    out = format_correction(pod, applied_max=0, at_limit_pct=0, seq=0)
    assert (out["learned_attempts"], out["storage_error"]) == (11, "Storing an attempt failed")
    old = format_correction({"state": "ready"}, applied_max=0, at_limit_pct=0, seq=0)
    assert "learned_attempts" not in old and "storage_error" not in old


def test_the_status_line_ends_with_the_correction():
    line = format_status("paused", "ready", 1, 0, 0, correction={"state": None})
    payload = json.loads(line[len(STATUS_PREFIX) :])
    assert list(payload)[-1] == "correction" and payload["correction"] == {"state": None}
    assert "correction" not in json.loads(format_status("paused", "ready", 1, 0, 0)[len(STATUS_PREFIX) :])
