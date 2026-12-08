# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

"""
BMH: rate-limited JPEG preview writer, tapped from a camera's background read thread.

Lets an external process (the BMH controller-app) show a live view of a camera that
`lerobot-record` already holds open exclusively, without opening the device a second time.
"""

import contextlib
import logging
import os
import threading
import time
from typing import Any

import cv2
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# On-demand mode: the reader keeps ``path + WANT_SUFFIX`` fresh while somebody watches the preview.
WANT_SUFFIX = ".want"
# A marker older than this (by mtime) means nobody watches any more. Needs no cleanup by the reader.
WANT_MAX_AGE_S = 3.0
# How often the read thread may stat the marker; the answer is cached in between.
WANT_CHECK_INTERVAL_S = 0.25
# How early a frame may arrive and still count for its write slot (capped at a quarter interval).
# Without it, a preview running at the camera's own rate loses every frame that arrives a fraction
# of a millisecond early, i.e. about a third of them.
_EARLY_TOLERANCE_S = 0.010


class FramePreviewWriter:
    """Rate-limited JPEG snapshot writer.

    Called from a camera's read thread with the raw BGR frame on every capture. Writes are kept on a
    fixed ``1 / fps`` grid: a frame that arrives in a free slot (up to 10 ms, at most a quarter
    interval, early) is handed to a worker thread, all others cost a single ``perf_counter``
    comparison. The worker (optionally) rotates the frame, downscales it to ``width`` pixels wide,
    JPEG-encodes it and writes it atomically (``path + ".tmp"`` then ``os.replace``) so readers never
    see a partial file.

    The read thread never encodes: it only swaps a reference to the newest frame into a one-slot
    holder. If the worker is slower than the camera, frames are skipped for the preview only. The
    frame is not copied; both sides only read it.

    With ``on_demand``, frames are handed over only while the marker file ``path + ".want"`` was
    modified in the last ``WANT_MAX_AGE_S`` seconds, so nothing is encoded while nobody watches.

    Any failure is logged once and otherwise swallowed: a preview problem must never
    interrupt recording.
    """

    def __init__(
        self,
        path: str,
        fps: float,
        width: int,
        quality: int,
        rotation: int | None = None,
        on_demand: bool = False,
    ) -> None:
        """
        Args:
            path: Destination JPEG path (ideally on tmpfs, e.g. ``/dev/shm/...``).
            fps: Maximum number of snapshots written per second.
            width: Target width in pixels; frames wider than this are downscaled (aspect kept).
            quality: JPEG quality 1–100.
            rotation: Optional ``cv2.ROTATE_*`` constant applied before encoding so the preview
                matches the recorded orientation.
            on_demand: Write only while the marker ``path + ".want"`` is fresh (see the class doc).
        """
        self._path = path
        self._tmp_path = path + ".tmp"
        self._want_path = path + WANT_SUFFIX
        self._interval = 1.0 / fps
        self._tolerance = min(_EARLY_TOLERANCE_S, self._interval / 4)
        self._width = width
        self._quality = quality
        self._rotation = rotation
        self._on_demand = on_demand
        self._due = 0.0  # perf_counter of the next write slot; 0 → write on the first frame
        self._want_checked_at = -float("inf")
        self._want_cached = False
        self._dir_ready = False
        self._warned = False

        # Hand-over to the worker: the newest frame not yet encoded, under ``_lock``.
        self._lock = threading.Lock()
        self._pending: NDArray[Any] | None = None
        self._wake = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._thread: threading.Thread | None = None
        self._stop: threading.Event | None = None

    def maybe_write(self, frame_bgr: NDArray[Any]) -> None:
        """Hands ``frame_bgr`` to the worker if a write slot is free; cheap, never raises."""
        now = time.perf_counter()
        if now < self._due - self._tolerance:
            return
        # Next slot: stay on the grid, unless a slot was missed altogether (camera gap, not watched).
        # Bumped before doing any work so a failing encode/write does not retry at full camera rate.
        self._due = self._due + self._interval if now < self._due + self._interval else now + self._interval

        try:
            if self._on_demand and not self._wanted(now):
                return
            with self._lock:
                self._pending = frame_bgr
                self._idle.clear()
                if self._thread is None or not self._thread.is_alive():
                    self._start_worker()
                self._wake.set()
        except Exception as e:
            self._warn(e)

    def wait_idle(self, timeout: float) -> bool:
        """Blocks until every handed-over frame is written (or skipped); for tests. True if idle."""
        return self._idle.wait(timeout)

    def close(self) -> None:
        """Stops the worker, then removes the preview file and its tmp sibling (best effort).

        The marker file is left alone: it belongs to the reader. The writer can be used again after
        this (a camera that reconnects); the next hand-over starts a new worker.
        """
        with self._lock:
            thread, stop = self._thread, self._stop
            self._thread = self._stop = None
            self._pending = None
            self._idle.set()
        if stop is not None:
            stop.set()
            self._wake.set()
        if thread is not None:
            thread.join(timeout=1.0)
            if thread.is_alive():  # pragma: no cover
                logger.warning(f"Preview worker for {self._path} did not stop within 1 s.")

        self._dir_ready = False
        self._want_checked_at = -float("inf")
        for p in (self._tmp_path, self._path):
            with contextlib.suppress(OSError):
                os.remove(p)

    def _wanted(self, now: float) -> bool:
        """Whether the on-demand marker is fresh; stats the file at most every 0.25 s."""
        if now - self._want_checked_at < WANT_CHECK_INTERVAL_S:
            return self._want_cached
        self._want_checked_at = now
        try:
            age = time.time() - os.stat(self._want_path).st_mtime
        except OSError:
            self._want_cached = False  # missing marker: nobody watches
        else:
            self._want_cached = age < WANT_MAX_AGE_S
        return self._want_cached

    def _start_worker(self) -> None:
        """Starts the encode thread; caller holds ``_lock``."""
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            args=(self._stop,),
            name=f"preview-{os.path.basename(self._path)}",
            daemon=True,
        )
        self._thread.start()

    def _run(self, stop: threading.Event) -> None:
        while True:
            self._wake.wait()
            with self._lock:
                self._wake.clear()
                # Checked after the clear: ``close()`` sets ``stop`` and then ``_wake`` outside the
                # lock, so either this sees ``stop`` or ``_wake`` is set again for the next wait.
                if stop.is_set():
                    if self._pending is not None:
                        self._wake.set()  # a frame for the worker that replaced this one
                    return
                frame, self._pending = self._pending, None
            if frame is not None:
                self._write(frame)
            with self._lock:
                if self._pending is None:
                    self._idle.set()

    def _write(self, frame_bgr: NDArray[Any]) -> None:
        try:
            frame = frame_bgr
            if self._rotation is not None:
                frame = cv2.rotate(frame, self._rotation)

            h, w = frame.shape[:2]
            if w > self._width:
                new_h = max(1, round(h * self._width / w))
                frame = cv2.resize(frame, (self._width, new_h), interpolation=cv2.INTER_AREA)

            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality])
            if not ok:
                return

            if not self._dir_ready:
                parent = os.path.dirname(self._path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                self._dir_ready = True

            with open(self._tmp_path, "wb") as f:
                f.write(buf.tobytes())
            os.replace(self._tmp_path, self._path)
        except Exception as e:
            self._warn(e)

    def _warn(self, e: Exception) -> None:
        if not self._warned:
            self._warned = True
            logger.warning(f"Preview write to {self._path} failed (further failures are silent): {e}")
