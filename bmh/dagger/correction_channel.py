"""The session's second line to the pod: correction status, attempt ends and settings.

The correction policy's endpoints (``correction_status``, ``correction_attempt_end``,
``correction_configure``; platform ``bmh-runner-common/PROTOCOL.md``, "Correction (v1)")
must not wait behind a policy request, and a ZMQ REQ socket is single-threaded. So
`CorrectionChannel` owns a second `PolicyClient` (its own ``zmq.Context``) on one daemon
thread: created, used and closed there only. Every public method returns at once and
queues a job; the thread runs the jobs in order and polls ``correction_status`` for the
current prompt every second and after each job.

`snapshot()` is the pod's last status plus ``state``:

- ``None`` until the first answer (the session sends no block before one),
- the pod's state (``unavailable``, ``loading``, ``ready``, ``learning``, ``read_only``),
- ``unreachable`` when a call timed out or failed,
- ``unsupported`` when the server does not know the endpoint (a pod from before
  BMHAPP-32); polling stops until the endpoint changes.

A refused ``correction_configure`` leaves its ``refused`` text in the snapshot until the
next configure or `clear_refused`.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

STATUS = "correction_status"
ATTEMPT_END = "correction_attempt_end"
CONFIGURE = "correction_configure"

UNREACHABLE = "unreachable"
UNSUPPORTED = "unsupported"
# States in which the robot sends no block and offers no correction.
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
        self._thread = threading.Thread(target=self._run, name="bmh-dagger-correction", daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- public

    def set_endpoint(self, host: str, port: int, token: str, prompt: str) -> None:
        """The policy server and instruction in use (from the session's ``policy`` command)."""
        self._jobs.put(("endpoint", (_Endpoint(host, int(port), token or ""), prompt)))

    def attempt_end(self, attempt_id: str, outcome: str, loop: dict[str, Any] | None) -> None:
        """Report an attempt's verdict (``success``, ``very_good``, ``failure``, ``discard``)."""
        self._jobs.put(("call", (ATTEMPT_END, {"attempt_id": attempt_id, "outcome": outcome, "loop": loop})))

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

    def close(self, timeout_s: float = 3.0) -> None:
        """Runs the queued jobs (an attempt end must still reach the pod), then stops."""
        self._jobs.put(None)
        self._thread.join(timeout=timeout_s)
        if self._thread.is_alive():
            logger.warning("correction channel did not stop within %.1f s", timeout_s)

    # ---------------------------------------------------------------- thread

    def _run(self) -> None:
        client: Any = None
        endpoint: _Endpoint | None = None
        prompt = ""
        unsupported = False
        next_poll = 0.0
        try:
            while True:
                polling = endpoint is not None and not unsupported
                timeout = max(0.0, next_poll - self._clock()) if polling else None
                try:
                    job = self._jobs.get(timeout=timeout)
                except queue.Empty:
                    job = ("poll", None)
                if job is None:
                    return
                kind, payload = job
                if kind == "endpoint":
                    new, prompt = payload
                    if new != endpoint:
                        if client is not None:
                            self._close(client)
                            client = None
                        endpoint, unsupported = new, False
                        self._set({"state": None})
                    next_poll = 0.0
                    continue
                if endpoint is None or unsupported:
                    continue
                if kind == "call":
                    name, data = payload
                    client, unsupported = self._call(client, endpoint, name, data, unsupported)
                    next_poll = 0.0
                elif kind == "configure":
                    client, unsupported = self._call(
                        client,
                        endpoint,
                        CONFIGURE,
                        {"prompt": prompt, **payload},
                        unsupported,
                        configure=True,
                    )
                    next_poll = 0.0
                elif self._clock() >= next_poll:
                    client, unsupported = self._call(
                        client, endpoint, STATUS, {"prompt": prompt}, unsupported
                    )
                    next_poll = self._clock() + self._poll_s
        except Exception:  # noqa: BLE001 — the channel must never take the session down
            logger.exception("correction channel crashed")
            self._set({"state": UNREACHABLE, "error": "the correction channel crashed"})
        finally:
            if client is not None:
                self._close(client)

    def _call(
        self,
        client: Any,
        endpoint: _Endpoint,
        name: str,
        data: dict[str, Any],
        unsupported: bool,
        *,
        configure: bool = False,
    ) -> tuple[Any, bool]:
        import zmq

        try:
            if client is None:
                client = self._make_client(endpoint, self._timeout_ms)
            reply = client.call_endpoint(name, data)
        except zmq.error.Again:
            self._set({"state": UNREACHABLE, "error": f"no answer from {endpoint.where}"}, keep_refused=True)
            return client, unsupported
        except RuntimeError as e:
            if "Unknown endpoint" in str(e):
                logger.info(
                    "correction: %s does not serve corrections (a pod from before BMHAPP-32)", endpoint.where
                )
                self._set({"state": UNSUPPORTED})
                return client, True
            self._set({"state": UNREACHABLE, "error": str(e)}, keep_refused=True)
            return client, unsupported
        except Exception as e:  # noqa: BLE001 — a broken socket: recreate it next time
            logger.warning("correction: %s failed: %s", name, e)
            if client is not None:
                self._close(client)
            self._set({"state": UNREACHABLE, "error": f"{type(e).__name__}: {e}"}, keep_refused=True)
            return None, unsupported
        if not isinstance(reply, dict) or not isinstance(reply.get("state"), str):
            self._set({"state": UNREACHABLE, "error": f"unexpected {name} reply"}, keep_refused=True)
            return client, unsupported
        status = dict(reply)
        if configure:
            refused = status.get("refused")
            if refused:
                logger.warning("correction settings refused: %s", refused)
            self._set(status)  # a new configure replaces (or clears) the refusal
        else:
            status.pop("refused", None)
            self._set(status, keep_refused=True)
        return client, unsupported

    def _set(self, status: dict[str, Any], *, keep_refused: bool = False) -> None:
        with self._lock:
            refused = self._snapshot.get("refused") if keep_refused else None
            self._snapshot = dict(status)
            if refused and "refused" not in self._snapshot:
                self._snapshot["refused"] = refused

    @staticmethod
    def _close(client: Any) -> None:
        try:
            client.close()
        except Exception as e:  # noqa: BLE001
            logger.warning("correction: closing the client failed: %s", e)
