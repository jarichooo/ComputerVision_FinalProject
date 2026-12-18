"""Low-latency threaded frame reader for ESP32-CAM MJPEG streams and local webcams.

Why native HTTP MJPEG parsing for http:// streams?
OpenCV's FFmpeg backend frequently hits '[mjpeg] overread 8' and 30-second freezes
on ESP32-CAM's HTTP/1.1 chunked multipart streams. Reading the HTTP response bytes
directly in Python with a short socket timeout and decoding each JPEG via
cv2.imdecode() eliminates FFmpeg stalls and reconnects in <1 second.
"""

from __future__ import annotations

import threading
import time
import urllib.error
import urllib.request
from typing import Optional, Tuple

import cv2
import numpy as np

_JPEG_SOI = b"\xff\xd8"
_JPEG_EOI = b"\xff\xd9"


class LatestFrameReader:
    def __init__(
        self,
        source: str,
        width: int = 320,
        height: int = 240,
        http_timeout: float = 4.0,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.http_timeout = float(http_timeout)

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

    def _is_http_source(self) -> bool:
        s = str(self.source).strip().lower()
        return s.startswith("http://") or s.startswith("https://")

    def start(self) -> "LatestFrameReader":
        if self._running:
            return self
        self._running = True
        target = self._http_mjpeg_loop if self._is_http_source() else self._opencv_loop
        self._thread = threading.Thread(target=target, name="frame-reader", daemon=True)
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

    def _store_frame(self, frame: np.ndarray) -> None:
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

    def _http_mjpeg_loop(self) -> None:
        """Read ESP32-CAM MJPEG HTTP stream directly without FFmpeg's 30s timeout bugs."""
        url = str(self.source).strip()
        last_warn_ts = 0.0

        while self._running:
            resp = None
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "RobotVisionServer/2.0",
                        "Connection": "keep-alive",
                    },
                )
                resp = urllib.request.urlopen(req, timeout=self.http_timeout)
                buf = bytearray()
                got_first = False

                while self._running:
                    chunk = resp.read(4096)
                    if not chunk:
                        break
                    buf.extend(chunk)

                    # Extract the newest complete JPEG frame(s); drop stale backlog if any
                    last_valid_jpeg: Optional[bytes] = None
                    while True:
                        start = buf.find(_JPEG_SOI)
                        if start < 0:
                            # Keep last byte in case 0xFF split across chunks
                            if len(buf) > 1:
                                del buf[:-1]
                            break
                        end = buf.find(_JPEG_EOI, start + 2)
                        if end < 0:
                            if start > 0:
                                del buf[:start]
                            # Guard against runaway buffer on corrupted data
                            if len(buf) > 512 * 1024:
                                buf.clear()
                            break

                        last_valid_jpeg = bytes(buf[start : end + 2])
                        del buf[: end + 2]

                    if last_valid_jpeg is not None:
                        arr = np.frombuffer(last_valid_jpeg, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if frame is not None:
                            if not got_first:
                                got_first = True
                                print(
                                    f"[StreamReader] Connected to {url} "
                                    f"({frame.shape[1]}x{frame.shape[0]})"
                                )
                            self._store_frame(frame)
            except Exception as exc:
                now = time.perf_counter()
                if now - last_warn_ts >= 5.0:
                    print(f"[StreamReader] Waiting for {url} ({exc})")
                    last_warn_ts = now
            finally:
                self._connected = False
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
                if self._running:
                    time.sleep(0.5)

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

    def _opencv_loop(self) -> None:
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

            self._store_frame(frame)

    def read_latest(self, last_frame_id: int = -1) -> Tuple[Optional[np.ndarray], int, float]:
        """Return (frame_copy, frame_id, timestamp). Returns None if no new frame yet."""
        with self._lock:
            if self._latest_frame is None or self._frame_id == last_frame_id:
                return None, last_frame_id, self._latest_ts
            return self._latest_frame.copy(), self._frame_id, self._latest_ts

    @property
    def connected(self) -> bool:
        return self._connected
