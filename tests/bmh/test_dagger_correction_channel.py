"""`CorrectionChannel`: the correction endpoints on their own thread, against a fake client."""

import threading
import time

import pytest

zmq = pytest.importorskip("zmq")

from bmh.dagger.correction_channel import CorrectionChannel  # noqa: E402

STATUS = {
    "v": 1,
    "state": "ready",
    "writable": True,
    "attempts": 3,
    "updates": 40,
    "buffer_rows": 120,
    "last_learning": None,
    "points": 1,
    "bounds": {"max": 5.0, "step": 0.75},
    "loop": None,
}


class _Client:
    """Answers like the pod; `script` maps an endpoint to a reply or an exception to raise."""

    def __init__(self, endpoint, log: list, script: dict):
        self.endpoint = endpoint
        self.log = log
        self.script = script
        self.closed_on: str | None = None

    def call_endpoint(self, endpoint, data=None, requires_input=True):
        self.log.append((self.endpoint.where, endpoint, data, threading.current_thread().name))
        reply = self.script.get(endpoint, STATUS)
        if isinstance(reply, BaseException):
            raise reply
        return dict(reply)

    def close(self) -> None:
        self.closed_on = threading.current_thread().name


class _Factory:
    def __init__(self, script: dict | None = None):
        self.script = script if script is not None else {}
        self.log: list = []
        self.clients: list[_Client] = []

    def __call__(self, endpoint, timeout_ms):
        client = _Client(endpoint, self.log, self.script)
        self.clients.append(client)
        return client


def _wait(predicate, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.fixture
def channel_factory():
    channels: list[CorrectionChannel] = []

    def make(script: dict | None = None, poll_s: float = 0.05):
        factory = _Factory(script)
        channel = CorrectionChannel(make_client=factory, poll_s=poll_s)
        channels.append(channel)
        return channel, factory

    yield make
    for channel in channels:
        channel.close()


def test_the_state_is_unknown_until_the_first_answer(channel_factory):
    channel, factory = channel_factory()
    assert channel.state is None and factory.log == []
    channel.set_endpoint("pod", 5555, "tok", "put the cube in the bowl")
    _wait(lambda: channel.state == "ready")
    endpoint, name, data, thread = factory.log[0]
    assert (endpoint, name, data) == ("pod:5555", "correction_status", {"prompt": "put the cube in the bowl"})
    assert thread == "bmh-dagger-correction"
    assert channel.snapshot()["attempts"] == 3


def test_jobs_run_in_order_and_polling_continues(channel_factory):
    channel, factory = channel_factory(poll_s=10.0)
    channel.set_endpoint("pod", 5555, "tok", "p")
    channel.attempt_end("s-1", "success", {"refetchAfter": 10}, 41)
    channel.configure(2, 6.0, 1.0, False)

    def names() -> list[str]:
        return [e[1] for e in factory.log]

    # The jobs in order, then a status poll after them (although the poll interval is 10 s).
    _wait(lambda: "correction_configure" in names())
    _wait(lambda: "correction_status" in names()[names().index("correction_configure") :])
    assert names().index("correction_attempt_end") < names().index("correction_configure")
    end = next(e for e in factory.log if e[1] == "correction_attempt_end")
    assert end[2] == {"attempt_id": "s-1", "outcome": "success", "loop": {"refetchAfter": 10}, "seq": 41}
    configure = next(e for e in factory.log if e[1] == "correction_configure")
    assert configure[2] == {"prompt": "p", "points": 2, "bound": 6.0, "step": 1.0, "reset": False}
    assert len(factory.clients) == 1  # one client for every call


def test_an_unknown_endpoint_means_unsupported_and_stops_polling(channel_factory):
    old_pod = RuntimeError("Server error: Unknown endpoint: correction_status")
    channel, factory = channel_factory({"correction_status": old_pod})
    channel.set_endpoint("old", 5555, "", "p")
    _wait(lambda: channel.state == "unsupported")
    calls = len(factory.log)
    assert not channel.offered
    channel.attempt_end("s-1", "discard", None, 0)  # nothing goes to an old pod
    time.sleep(0.3)
    assert len(factory.log) == calls == 1


def test_a_timeout_keeps_the_thread_alive(channel_factory):
    script: dict = {"correction_status": zmq.error.Again()}
    channel, factory = channel_factory(script)
    channel.set_endpoint("pod", 5555, "tok", "p")
    _wait(lambda: channel.state == "unreachable")
    assert "no answer" in channel.snapshot()["error"]
    script.pop("correction_status")  # the pod answers again
    _wait(lambda: channel.state == "ready")


def test_an_endpoint_change_closes_the_old_client_on_the_channel_thread(channel_factory):
    channel, factory = channel_factory(
        {"correction_status": RuntimeError("Server error: Unknown endpoint: x")}
    )
    channel.set_endpoint("old", 5555, "", "p")
    _wait(lambda: channel.state == "unsupported")
    factory.script.clear()
    channel.set_endpoint("new", 5556, "tok", "p")
    _wait(lambda: channel.state == "ready")
    old, new = factory.clients
    assert old.closed_on == "bmh-dagger-correction" and new.closed_on is None
    assert factory.log[-1][0] == "new:5556"


def test_a_refused_configure_stays_until_the_next_one(channel_factory):
    refused = {**STATUS, "refused": "Send it again with reset to do that."}
    channel, factory = channel_factory({"correction_configure": refused})
    channel.set_endpoint("pod", 5555, "tok", "p")
    channel.configure(1, 3.0, 0.75, False)
    _wait(lambda: channel.snapshot().get("refused"))
    time.sleep(0.2)  # status polls in between keep it
    assert channel.snapshot()["refused"].startswith("Send it again")
    factory.script["correction_configure"] = STATUS
    channel.configure(1, 3.0, 0.75, True)
    _wait(lambda: "refused" not in channel.snapshot())
    # An attempt start clears it too.
    factory.script["correction_configure"] = refused
    channel.configure(1, 3.0, 0.75, False)
    _wait(lambda: channel.snapshot().get("refused"))
    channel.clear_refused()
    assert "refused" not in channel.snapshot()


def test_close_runs_a_queued_attempt_end_first():
    factory = _Factory()
    channel = CorrectionChannel(make_client=factory, poll_s=10.0)
    channel.set_endpoint("pod", 5555, "tok", "p")
    channel.attempt_end("s-9", "discard", None, 0)
    channel.close()
    assert any(e[1] == "correction_attempt_end" for e in factory.log)
    assert factory.clients[0].closed_on == "bmh-dagger-correction"


def _ends(factory) -> list[str]:
    return [data["attempt_id"] for _, name, data, _ in factory.log if name == "correction_attempt_end"]


def test_a_verdict_is_repeated_until_the_pod_answers(channel_factory):
    channel, factory = channel_factory({"correction_attempt_end": zmq.error.Again()})
    channel.set_endpoint("pod", 5555, "tok", "p")
    _wait(lambda: channel.state == "ready")
    channel.attempt_end("s-1", "success", None, 7)
    _wait(lambda: len(_ends(factory)) >= 3)
    assert channel.state == "unreachable"
    channel.attempt_end("s-2", "failure", None, 9)
    time.sleep(0.15)
    assert set(_ends(factory)) == {"s-1"}  # the second one waits behind the first
    factory.script.clear()
    _wait(lambda: channel.state == "ready" and "s-2" in _ends(factory))
    sent = _ends(factory)
    time.sleep(0.2)
    assert _ends(factory) == sent and sent.count("s-2") == 1  # answered: not sent again


def test_a_waiting_verdict_is_dropped_when_the_server_changes(channel_factory):
    channel, factory = channel_factory({"correction_attempt_end": zmq.error.Again()})
    channel.set_endpoint("pod", 5555, "tok", "p")
    channel.attempt_end("s-1", "success", None, 7)
    _wait(lambda: len(_ends(factory)) >= 1)
    channel.set_endpoint("other", 5555, "tok", "p")
    _wait(lambda: channel.state == "ready")
    time.sleep(0.15)
    assert all(where == "pod:5555" for where, name, _, _ in factory.log if name == "correction_attempt_end")


def test_a_missed_poll_keeps_the_last_status(channel_factory):
    pod = {**STATUS, "attempts": 137, "points": 2}
    channel, factory = channel_factory({"correction_status": pod})
    assert not channel.offered
    channel.set_endpoint("pod", 5555, "tok", "p")
    _wait(lambda: channel.state == "ready")
    factory.script["correction_status"] = zmq.error.Again()
    _wait(lambda: channel.state == "unreachable")
    status = channel.snapshot()
    assert (status["attempts"], status["points"], status["bounds"]) == (137, 2, STATUS["bounds"])
    assert channel.offered
    # Another prompt or server: nothing is known about it yet.
    channel.set_endpoint("pod", 5555, "tok", "another prompt")
    _wait(lambda: "attempts" not in channel.snapshot())
    assert channel.offered
    channel.set_endpoint("pod-2", 5555, "tok", "another prompt")
    _wait(lambda: not channel.offered)


def test_a_configure_without_an_answer_says_so_and_is_not_repeated(channel_factory):
    channel, factory = channel_factory({"correction_configure": zmq.error.Again()})
    channel.set_endpoint("pod", 5555, "tok", "p")
    channel.configure(2, 6.0, 1.0, True)
    _wait(lambda: channel.snapshot().get("refused"))
    _wait(lambda: channel.state == "ready")
    time.sleep(0.15)
    assert "did not confirm" in channel.snapshot()["refused"]
    assert sum(name == "correction_configure" for _, name, _, _ in factory.log) == 1


def test_close_tries_a_waiting_verdict_once_more():
    factory = _Factory({"correction_attempt_end": zmq.error.Again()})
    channel = CorrectionChannel(make_client=factory, poll_s=10.0)
    channel.set_endpoint("pod", 5555, "tok", "p")
    channel.attempt_end("s-9", "success", None, 3)
    _wait(lambda: len(_ends(factory)) == 1)
    channel.close()
    assert _ends(factory) == ["s-9", "s-9"]
