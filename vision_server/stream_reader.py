"""Low-latency threaded frame reader for ESP32-CAM MJPEG streams and local webcams.

OpenCV's VideoCapture buffers frames internally, which introduces multi-second lag
if inference is slower than the camera FPS. This reader continuously drains the
capture in a background thread and keeps only the freshest frame.
"""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class LatestFrameReader:
    def __init__(self, source: str, width: int = 320, height: int = 240) -> None:
        self.source = source
        self.width = width
        self.height = height

        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._frame_id: int = 0
        self._connected: bool = False
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None

    def _parse_source(self) -> int | str:
        s = str(self.source).strip()
        if s.isdigit():
            return int(s)
        return s

    def start(self) -> "LatestFrameReader":
        if self._running:
            return self
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="frame-reader", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._connected = False

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        parsed = self._parse_source()
        if isinstance(parsed, int):
            cap = cv2.VideoCapture(parsed, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(parsed)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            cap = cv2.VideoCapture(parsed)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if cap.isOpened():
            return cap
        cap.release()
        return None

    def _loop(self) -> None:
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                self._connected = False
                self._cap = self._open_capture()
                if self._cap is None:
                    time.sleep(1.0)
                    continue
                self._connected = True

            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._connected = False
                self._cap.release()
                self._cap = None
                time.sleep(0.5)
                continue

            if self.width > 0 and self.height > 0:
                h, w = frame.shape[:2]
                if w != self.width or h != self.height:
                    frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)

            now = time.perf_counter()
            with self._lock:
                self._latest_frame = frame
                self._latest_ts = now
                self._frame_id += 1
                self._connected = True

    def read_latest(self, last_frame_id: int = -1) -> Tuple[Optional[np.ndarray], int, float]:
        """Return (frame_copy, frame_id, timestamp). Returns None if no new frame yet."""
        with self._lock:
            if self._latest_frame is None or self._frame_id == last_frame_id:
                return None, last_frame_id, self._latest_ts
            return self._latest_frame.copy(), self._frame_id, self._latest_ts

    @property
    def connected(self) -> bool:
        return self._connected
