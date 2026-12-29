"""The session's second line to the pod: correction status, attempt ends and settings.

The correction policy's endpoints (``correction_status``, ``correction_attempt_end``,
``correction_configure``; platform ``bmh-runner-common/PROTOCOL.md``, "Correction (v1)")
must not wait behind a policy request, and a ZMQ REQ socket is single-threaded. So
`CorrectionChannel` owns a second `PolicyClient` (its own ``zmq.Context``) on one daemon
thread: created, used and closed there only. Every public method returns at once and
queues a job; the thread runs the jobs in order and polls ``correction_status`` for the
current prompt every second and after each job.

A verdict (``correction_attempt_end``) that gets no answer is kept and sent again with every
poll until the pod answers or the endpoint changes; the pod stores an attempt once, however
often its verdict arrives. Nothing overtakes a waiting verdict.

`snapshot()` is the pod's last status plus ``state``:

- ``None`` until the first answer for the current server and prompt,
- the pod's state (``unavailable``, ``loading``, ``ready``, ``learning``, ``read_only``),
- ``unreachable`` when a call timed out or failed; the rest stays what the pod said last,
- ``unsupported`` when the server does not know the endpoint (a pod from before
  BMHAPP-32); polling stops until the endpoint changes.

A refused ``correction_configure``, or one that got no answer (it is not repeated), leaves a
``refused`` text in the snapshot until the next configure or `clear_refused`.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

STATUS = "correction_status"
ATTEMPT_END = "correction_attempt_end"
CONFIGURE = "correction_configure"

UNREACHABLE = "unreachable"
UNSUPPORTED = "unsupported"
# States in which the robot offers no correction (no practice / evaluate attempt starts).
OFF_STATES = frozenset({None, UNREACHABLE, UNSUPPORTED, "unavailable"})


@dataclass(frozen=True)
class _Endpoint:
    host: str
    port: int
    token: str

    @property
    def where(self) -> str:
        return f"{self.host}:{self.port}"


def _default_client(endpoint: _Endpoint, timeout_ms: int) -> Any:
    from bmh.policy_client import PolicyClient

    return PolicyClient(
        host=endpoint.host, port=endpoint.port, timeout_ms=timeout_ms, api_token=endpoint.token or None
    )


class CorrectionChannel:
    """One thread, one `PolicyClient`, a job queue; never blocks the control loop."""

    def __init__(
        self,
        *,
        timeout_ms: int = 2000,
        poll_s: float = 1.0,
        make_client: Callable[[_Endpoint, int], Any] = _default_client,
        clock: Callable[[], float] = time.monotonic,
    ):
        """Start the thread; nothing is sent before `set_endpoint`.

        Args:
            timeout_ms: Send / receive timeout of every call.
            poll_s: Seconds between two ``correction_status`` polls.
            make_client: Opens the client for an endpoint (tests pass a fake).
            clock: Monotonic clock in seconds.
        """
        self._timeout_ms = timeout_ms
        self._poll_s = poll_s
        self._make_client = make_client
        self._clock = clock
        self._jobs: queue.Queue[tuple[str, Any] | None] = queue.Queue()
        self._lock = threading.Lock()
        self._snapshot: dict[str, Any] = {"state": None}
        self._offered = False
        # Used on the channel's thread only.
        self._client: Any = None
        self._endpoint: _Endpoint | None = None
        self._prompt = ""
        self._unsupported = False
        self._ends: deque[dict[str, Any]] = deque()  # verdicts without an answer, oldest first
        self._thread = threading.Thread(target=self._run, name="bmh-dagger-correction", daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- public

    def set_endpoint(self, host: str, port: int, token: str, prompt: str) -> None:
        """The policy server and instruction in use (from the session's ``policy`` command)."""
        self._jobs.put(("endpoint", (_Endpoint(host, int(port), token or ""), prompt)))

    def attempt_end(self, attempt_id: str, outcome: str, loop: dict[str, Any] | None, seq: int) -> None:
        """Report an attempt's verdict (``success``, ``very_good``, ``failure``, ``discard``).

        ``seq`` is the pod's seq of the plan the robot adopted last in the attempt (0 for none).
        """
        data = {"attempt_id": attempt_id, "outcome": outcome, "loop": loop, "seq": seq}
        self._jobs.put(("attempt_end", data))

    def configure(self, points: int, bound: float, step: float, reset: bool) -> None:
        """Change the correction's settings for the current instruction."""
        self._jobs.put(("configure", {"points": points, "bound": bound, "step": step, "reset": reset}))

    def clear_refused(self) -> None:
        """Forget the last refusal (a new attempt started)."""
        with self._lock:
            self._snapshot.pop("refused", None)

    def snapshot(self) -> dict[str, Any]:
        """The pod's last status plus ``state`` (and ``refused`` / ``error`` when set)."""
        with self._lock:
            return dict(self._snapshot)

    @property
    def state(self) -> str | None:
        """``snapshot()["state"]``."""
        with self._lock:
            return self._snapshot.get("state")

    @property
    def offered(self) -> bool:
        """Whether the current server has answered with a correction.

        A request to it may then carry a block, also while the channel gets no answer.
        """
        with self._lock:
            return self._offered

    def close(self, timeout_s: float | None = None) -> None:
        """Runs the queued jobs (an attempt end must still reach the pod), then stops.

        The default waits long enough for a poll in flight, a verdict and its last retry to
        time out.
        """
        if timeout_s is None:
            timeout_s = 3 * self._timeout_ms / 1000 + 1.0
        self._jobs.put(None)
        self._thread.join(timeout=timeout_s)
        if self._thread.is_alive():
            logger.warning("correction channel did not stop within %.1f s", timeout_s)

    # ---------------------------------------------------------------- thread

    def _run(self) -> None:
        next_poll = 0.0
        try:
            while True:
                polling = self._endpoint is not None and not self._unsupported
                timeout = max(0.0, next_poll - self._clock()) if polling else None
                try:
                    job = self._jobs.get(timeout=timeout)
                except queue.Empty:
                    job = ("poll", None)
                if job is None:
                    self._send_ends()
                    if self._ends:
                        logger.warning("correction: %d verdict(s) never reached the pod", len(self._ends))
                    return
                kind, payload = job
                if kind == "endpoint":
                    self._use(*payload)
                    next_poll = 0.0
                    continue
                if self._endpoint is None or self._unsupported:
                    continue
                if kind == "attempt_end":
                    self._ends.append(payload)
                    next_poll = 0.0 if self._send_ends() else self._clock() + self._poll_s
                elif kind == "configure":
                    data = {"prompt": self._prompt, **payload}
                    # A verdict still under way counts as an open attempt on the pod.
                    if not (self._send_ends() and self._call(CONFIGURE, data)):
                        self._refuse("The policy server did not confirm the correction settings. Check them.")
                    next_poll = 0.0
                elif self._clock() >= next_poll:
                    if self._send_ends():
                        self._call(STATUS, {"prompt": self._prompt})
                    next_poll = self._clock() + self._poll_s
        except Exception:  # noqa: BLE001 — the channel must never take the session down
            logger.exception("correction channel crashed")
            self._unreachable("the correction channel crashed")
        finally:
            self._drop_client()

    def _use(self, endpoint: _Endpoint, prompt: str) -> None:
        """Talk to this server about this prompt from now on."""
        if endpoint != self._endpoint:
            if self._ends:
                logger.warning(
                    "correction: %d verdict(s) for the previous server are lost: it did not answer",
                    len(self._ends),
                )
                self._ends.clear()
            self._drop_client()
            self._endpoint, self._unsupported = endpoint, False
            self._set({"state": None}, offered=False)
        elif prompt != self._prompt and not self._unsupported:
            self._set({"state": None})  # the last status is the other prompt's
        self._prompt = prompt

    def _send_ends(self) -> bool:
        """Send the waiting verdicts in order; ``False`` when one got no answer (it stays first)."""
        while self._ends and not self._unsupported:
            if not self._call(ATTEMPT_END, self._ends[0]):
                return False
            self._ends.popleft()
        return True

    def _call(self, name: str, data: dict[str, Any]) -> bool:
        """One call; the status it returns becomes the snapshot.

        Returns:
            Whether the server answered, be it with an error. Without an answer the call may
            or may not have reached it.
        """
        import zmq

        endpoint = self._endpoint
        if endpoint is None:
            raise RuntimeError("no endpoint")
        try:
            if self._client is None:
                self._client = self._make_client(endpoint, self._timeout_ms)
            reply = self._client.call_endpoint(name, data)
        except zmq.error.Again:
            self._unreachable(f"no answer from {endpoint.where}")
            return False
        except RuntimeError as e:
            if "Unknown endpoint" in str(e):
                logger.info(
                    "correction: %s does not serve corrections (a pod from before BMHAPP-32)", endpoint.where
                )
                self._unsupported = True
                self._ends.clear()
                self._set({"state": UNSUPPORTED}, offered=False)
                return True
            logger.warning("correction: %s: %s", name, e)
            self._unreachable(str(e))
            if name == CONFIGURE:
                self._refuse(f"The correction settings were not changed: {e}")
            return True
        except Exception as e:  # noqa: BLE001 — a broken socket: recreate it next time
            logger.warning("correction: %s failed: %s", name, e)
            self._drop_client()
            self._unreachable(f"{type(e).__name__}: {e}")
            return False
        if not isinstance(reply, dict) or not isinstance(reply.get("state"), str):
            self._unreachable(f"unexpected {name} reply")
            return name != CONFIGURE
        if name == ATTEMPT_END:
            return True  # its status may be the previous prompt's; the poll that follows has ours
        status = dict(reply)
        refused = status.pop("refused", None)
        self._set(status, offered=status["state"] != "unavailable")
        if name == CONFIGURE:  # replaces (or clears) the last refusal
            if refused:
                logger.warning("correction settings refused: %s", refused)
            self._refuse(refused)
        return True

    def _set(self, status: dict[str, Any], *, offered: bool | None = None) -> None:
        """Replace the status; a refusal stays."""
        with self._lock:
            refused = self._snapshot.get("refused")
            self._snapshot = {**status, **({"refused": refused} if refused else {})}
            if offered is not None:
                self._offered = offered

    def _unreachable(self, error: str) -> None:
        """Keep what the pod said last, but say that it does not answer now."""
        with self._lock:
            self._snapshot = {**self._snapshot, "state": UNREACHABLE, "error": error}

    def _refuse(self, text: str | None) -> None:
        with self._lock:
            self._snapshot.pop("refused", None)
            if text:
                self._snapshot["refused"] = text

    def _drop_client(self) -> None:
        if self._client is not None:
            self._close(self._client)
            self._client = None

    @staticmethod
    def _close(client: Any) -> None:
        try:
            client.close()
        except Exception as e:  # noqa: BLE001
            logger.warning("correction: closing the client failed: %s", e)
