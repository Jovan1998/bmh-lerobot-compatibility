#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

"""BMH: JPEG preview tapped from an OpenCV camera's read thread.

The controller-app shows a live view of cameras that `lerobot-record` holds open exclusively by
reading the JPEG snapshots the camera's preview writer puts on tmpfs. The read thread only hands
the frame over; a worker thread encodes it, and in on-demand mode only while a marker file is fresh.
"""

import logging
import os
import threading
import time
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from lerobot.cameras.configs import Cv2Rotation
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.cameras.preview import WANT_MAX_AGE_S, WANT_SUFFIX, FramePreviewWriter

IDLE_TIMEOUT_S = 5.0


def _bgr(h: int = 48, w: int = 64) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def _write(writer: FramePreviewWriter, frame: np.ndarray) -> None:
    """Hands a frame over and waits until the worker has written it."""
    writer.maybe_write(frame)
    assert writer.wait_idle(IDLE_TIMEOUT_S)


def _touch_marker(path, age_s: float = 0.0) -> None:
    marker = str(path) + WANT_SUFFIX
    with open(marker, "w"):
        pass
    t = time.time() - age_s
    os.utime(marker, (t, t))


class _Clock:
    """Stand-in for `time.perf_counter` inside the preview module."""

    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock():
    c = _Clock()
    with patch("lerobot.cameras.preview.time.perf_counter", c):
        yield c


@pytest.fixture
def writers():
    """Closes every writer a test creates, so no worker thread outlives its test."""
    made: list[FramePreviewWriter] = []

    def _make(*args, **kwargs) -> FramePreviewWriter:
        w = FramePreviewWriter(*args, **kwargs)
        made.append(w)
        return w

    yield _make
    for w in made:
        w.close()


# --- FramePreviewWriter ------------------------------------------------------------------


def test_first_frame_is_written_as_jpeg_at_preview_width(tmp_path, writers):
    path = tmp_path / "preview.jpg"
    writer = writers(str(path), fps=3, width=32, quality=60)

    _write(writer, _bgr(48, 64))

    img = cv2.imread(str(path))
    assert img is not None
    assert path.read_bytes()[:2] == b"\xff\xd8"  # JPEG SOI marker
    assert img.shape[1] == 32
    assert img.shape[0] == 24  # aspect kept


def test_always_on_writer_needs_no_marker(tmp_path, writers):
    # The Physical Agent's photos: no on-demand flag, nobody refreshes a marker.
    path = tmp_path / "agent-front.jpg"
    _write(writers(str(path), fps=2, width=640, quality=80), _bgr())
    assert not os.path.exists(str(path) + WANT_SUFFIX)
    assert cv2.imread(str(path)) is not None


def test_narrow_frames_are_not_upscaled(tmp_path, writers):
    path = tmp_path / "preview.jpg"
    _write(writers(str(path), fps=3, width=320, quality=60), _bgr(48, 64))
    assert cv2.imread(str(path)).shape[:2] == (48, 64)


def test_rotation_is_applied_before_encoding(tmp_path, writers):
    path = tmp_path / "preview.jpg"
    writer = writers(str(path), fps=3, width=320, quality=60, rotation=cv2.ROTATE_90_CLOCKWISE)
    _write(writer, _bgr(48, 64))
    assert cv2.imread(str(path)).shape[:2] == (64, 48)


def test_writes_at_most_fps_snapshots_per_second(tmp_path, clock, writers):
    path = tmp_path / "preview.jpg"
    writer = writers(str(path), fps=4, width=64, quality=60)

    with patch("lerobot.cameras.preview.os.replace", wraps=os.replace) as replace:
        # 30 fps camera for one second → 4 snapshots (one per 0.25 s slot).
        for i in range(30):
            clock.t = 1000.0 + i / 30
            _write(writer, _bgr())
        assert replace.call_count == 4

        # Inside the interval: nothing; at the interval: one more.
        clock.t = 1000.0 + 29 / 30 + 0.01
        _write(writer, _bgr())
        assert replace.call_count == 4
        clock.t += 0.25
        _write(writer, _bgr())
        assert replace.call_count == 5


def test_preview_at_camera_rate_keeps_every_frame_despite_jitter(tmp_path, clock, writers):
    # A frame that comes a few ms early still gets its slot. With a plain "1 / fps since the last
    # write" check, a 30 fps preview of a 30 fps camera would drop about a third of the frames.
    path = tmp_path / "preview.jpg"
    writer = writers(str(path), fps=30, width=64, quality=60)
    jitter = np.random.default_rng(1).uniform(-0.004, 0.004, size=90)

    with patch("lerobot.cameras.preview.os.replace", wraps=os.replace) as replace:
        for i in range(90):
            clock.t = 1000.0 + i / 30 + jitter[i]
            _write(writer, _bgr())
        assert replace.call_count == 90

        # Still a cap: a second frame inside the same slot is skipped.
        clock.t += 0.005
        _write(writer, _bgr())
        assert replace.call_count == 90


def test_file_is_replaced_atomically(tmp_path, clock, writers):
    path = tmp_path / "preview.jpg"
    path.write_bytes(b"previous snapshot")
    writer = writers(str(path), fps=3, width=64, quality=60)
    seen: dict = {}
    real_replace = os.replace

    def _checking_replace(src, dst):
        # At the moment of the swap the reader still sees the old, complete file and the new
        # snapshot is fully written next to it.
        with open(dst, "rb") as f:
            seen["dst_before"] = f.read()
        seen["src_is_jpeg"] = cv2.imread(str(src)) is not None
        seen["src"], seen["dst"] = str(src), str(dst)
        real_replace(src, dst)

    with patch("lerobot.cameras.preview.os.replace", side_effect=_checking_replace):
        _write(writer, _bgr())

    assert seen["dst_before"] == b"previous snapshot"
    assert seen["src_is_jpeg"]
    assert seen["dst"] == str(path)
    assert seen["src"] != seen["dst"]
    assert not os.path.exists(seen["src"])  # tmp file consumed by the rename
    assert cv2.imread(str(path)) is not None


def test_close_stops_the_worker_removes_the_file_and_recreates_dir_on_next_write(tmp_path, clock, writers):
    path = tmp_path / "sub" / "preview.jpg"
    writer = writers(str(path), fps=3, width=64, quality=60)
    _write(writer, _bgr())
    assert path.exists()
    worker = writer._thread
    assert worker is not None and worker.is_alive()
    assert worker.name == "preview-preview.jpg"

    writer.close()
    assert not path.exists()
    assert not worker.is_alive()
    writer.close()  # idempotent

    # A camera that reconnects: the folder is re-created and a new worker starts.
    (tmp_path / "sub").rmdir()
    clock.t += 1.0
    _write(writer, _bgr())
    assert path.exists()
    assert writer._thread is not None and writer._thread is not worker


def test_close_landing_between_wake_up_and_lock_still_stops_the_worker(tmp_path):
    """close() that runs completely after the worker woke up, but before it took the lock.

    The worker then clears the wake-up event under the lock; that must not swallow the stop.
    """
    writer = FramePreviewWriter(str(tmp_path / "preview.jpg"), fps=3, width=64, quality=60)
    stop = threading.Event()
    real_lock = writer._lock
    raced = False

    class _CloseBeforeFirstAcquire:
        def __enter__(self):
            nonlocal raced
            if not raced:
                raced = True
                stop.set()  # what close() does, outside the lock
                writer._wake.set()
            return real_lock.__enter__()

        def __exit__(self, *exc):
            return real_lock.__exit__(*exc)

    writer._lock = _CloseBeforeFirstAcquire()  # type: ignore[assignment]
    writer._wake.set()  # the read thread's last hand-over woke the worker
    worker = threading.Thread(target=writer._run, args=(stop,), daemon=True)
    worker.start()
    worker.join(timeout=1.0)

    assert not worker.is_alive()


def test_close_leaves_the_marker_to_the_reader(tmp_path, clock, writers):
    path = tmp_path / "preview.jpg"
    writer = writers(str(path), fps=3, width=64, quality=60, on_demand=True)
    _touch_marker(path)
    _write(writer, _bgr())
    assert path.exists()

    writer.close()

    assert not path.exists()
    assert os.path.exists(str(path) + WANT_SUFFIX)


def test_write_failure_is_swallowed_and_logged_once(tmp_path, clock, writers, caplog):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")
    writer = writers(str(blocker / "preview.jpg"), fps=3, width=64, quality=60)

    with caplog.at_level(logging.WARNING, logger="lerobot.cameras.preview"):
        for _ in range(3):
            clock.t += 1.0
            _write(writer, _bgr())  # must not raise — preview never interrupts recording

    assert caplog.text.count("Preview write") == 1


# --- On demand ---------------------------------------------------------------------------


def test_on_demand_without_marker_writes_nothing(tmp_path, clock, writers):
    path = tmp_path / "preview.jpg"
    writer = writers(str(path), fps=30, width=640, quality=80, on_demand=True)

    with patch("lerobot.cameras.preview.cv2.imencode") as imencode:
        for _ in range(10):
            clock.t += 0.3
            _write(writer, _bgr())

    imencode.assert_not_called()
    assert writer._thread is None  # nothing was ever handed over
    assert not path.exists()


def test_on_demand_with_fresh_marker_writes_at_full_size(tmp_path, clock, writers):
    path = tmp_path / "preview-left-wrist.jpg"
    writer = writers(str(path), fps=30, width=640, quality=80, on_demand=True)
    _touch_marker(path)

    _write(writer, _bgr(480, 640))

    assert cv2.imread(str(path)).shape[:2] == (480, 640)  # width == frame width: no downscale


def test_on_demand_with_stale_marker_writes_nothing(tmp_path, clock, writers):
    path = tmp_path / "preview.jpg"
    writer = writers(str(path), fps=30, width=640, quality=80, on_demand=True)
    _touch_marker(path, age_s=WANT_MAX_AGE_S + 0.5)

    _write(writer, _bgr())

    assert not path.exists()


def test_on_demand_marker_is_checked_at_most_four_times_a_second(tmp_path, clock, writers):
    path = tmp_path / "preview.jpg"
    writer = writers(str(path), fps=30, width=640, quality=80, on_demand=True)

    real_stat = os.stat
    marker_stats: list[str] = []

    def _stat(p, *args, **kwargs):
        if str(p).endswith(WANT_SUFFIX):
            marker_stats.append(str(p))
        return real_stat(p, *args, **kwargs)

    with patch("lerobot.cameras.preview.os.stat", side_effect=_stat):
        _write(writer, _bgr())  # t = 1000.0: stat, no marker
        assert len(marker_stats) == 1
        _touch_marker(path)
        for i in range(1, 7):  # six frames in the next 0.2 s: cached "not wanted"
            clock.t = 1000.0 + i / 30
            _write(writer, _bgr())
        assert len(marker_stats) == 1
        assert not path.exists()

        clock.t = 1000.25  # check interval over: the fresh marker is seen
        _write(writer, _bgr())
        assert len(marker_stats) == 2
        assert path.exists()

    # Viewer gone (marker ages out): writing stops after the next check.
    path.unlink()
    _touch_marker(path, age_s=WANT_MAX_AGE_S + 0.1)
    clock.t = 1000.5
    _write(writer, _bgr())
    assert not path.exists()


def test_read_thread_never_waits_for_the_encoder_and_only_the_newest_frame_is_kept(tmp_path, clock, writers):
    path = tmp_path / "preview.jpg"
    writer = writers(str(path), fps=30, width=64, quality=60)
    gate = threading.Event()
    encoding = threading.Event()
    encoded: list[int] = []
    real_imencode = cv2.imencode

    def _slow_imencode(ext, frame, params):
        encoded.append(int(frame[0, 0, 0]))
        encoding.set()
        assert gate.wait(IDLE_TIMEOUT_S)
        return real_imencode(ext, frame, params)

    frames = [np.full((48, 64, 3), i, dtype=np.uint8) for i in range(6)]
    with patch("lerobot.cameras.preview.cv2.imencode", side_effect=_slow_imencode):
        writer.maybe_write(frames[0])
        assert encoding.wait(IDLE_TIMEOUT_S)  # the worker is now stuck in the encode

        durations = []
        for i in range(1, 6):
            clock.t += 1 / 30
            start = time.monotonic()
            writer.maybe_write(frames[i])
            durations.append(time.monotonic() - start)
        # Returns at once although the encode is blocked; it would hang for seconds otherwise.
        assert sorted(durations)[2] < 0.001
        assert max(durations) < 0.05
        assert writer._pending is frames[5]  # one slot, newest frame, not a copy

        gate.set()
        assert writer.wait_idle(IDLE_TIMEOUT_S)

    assert encoded == [0, 5]
    assert int(cv2.imread(str(path))[0, 0, 0]) in range(3, 8)  # frame 5 (JPEG is lossy)


# --- OpenCVCameraConfig ------------------------------------------------------------------


def test_preview_disabled_by_default():
    cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=0, width=64, height=48, fps=30))
    assert cam._preview is None


def test_preview_on_demand_is_off_by_default_and_reaches_the_writer(tmp_path):
    cfg = OpenCVCameraConfig(index_or_path=0, preview_path=str(tmp_path / "p.jpg"))
    assert cfg.preview_on_demand is False
    assert OpenCVCamera(cfg)._preview._on_demand is False

    cfg = OpenCVCameraConfig(index_or_path=0, preview_path=str(tmp_path / "p.jpg"), preview_on_demand=True)
    assert OpenCVCamera(cfg)._preview._on_demand is True


@pytest.mark.parametrize(
    "kwargs", [{"preview_fps": 0}, {"preview_quality": 0}, {"preview_quality": 101}, {"preview_width": 0}]
)
def test_invalid_preview_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        OpenCVCameraConfig(index_or_path=0, preview_path="/tmp/x.jpg", **kwargs)


# --- OpenCVCamera read loop tap ----------------------------------------------------------


def test_read_loop_feeds_raw_frames_to_preview_and_disconnect_closes_it(tmp_path):
    path = tmp_path / "preview-front.jpg"
    cfg = OpenCVCameraConfig(
        index_or_path=0,
        width=64,
        height=48,
        fps=30,
        rotation=Cv2Rotation.NO_ROTATION,
        preview_path=str(path),
        preview_fps=30,
        preview_width=32,
    )
    cam = OpenCVCamera(cfg)
    assert isinstance(cam._preview, FramePreviewWriter)
    raw = _bgr(48, 64)

    with (
        patch.object(cam, "_read_from_hardware", return_value=raw),
        patch.object(cam._preview, "maybe_write", wraps=cam._preview.maybe_write) as maybe_write,
        patch.object(cam._preview, "close", wraps=cam._preview.close) as close,
    ):
        cam._start_read_thread()
        assert cam.new_frame_event.wait(timeout=2.0)
        assert maybe_write.call_count >= 1
        # The preview gets the raw BGR frame (what cv2.imencode expects), not the RGB-converted one.
        assert maybe_write.call_args.args[0] is raw
        deadline = time.monotonic() + IDLE_TIMEOUT_S
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert path.exists()
        worker = cam._preview._thread

        cam.disconnect()

    close.assert_called_once()
    assert not path.exists()
    assert cam.thread is None
    assert worker is not None and not worker.is_alive()
