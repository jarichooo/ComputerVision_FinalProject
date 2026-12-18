"""ESP32-CAM / Webcam dataset image capture utility for YOLOv8n transfer learning.

Captures labeled-ready JPEG frames from the robot's actual camera perspective
(low-angle ESP32-CAM MJPEG stream or laptop webcam) so you can annotate bounding
boxes in Roboflow, CVAT, or LabelImg and train on Google Colab.

Examples:
  # Interactive capture from ESP32-CAM (press SPACE to save, A to toggle auto-capture, Q to quit)
  python capture_dataset.py --source http://192.168.4.1:81/stream --out datasets/raw_captures --prefix obstacle

  # Quick test with laptop webcam (auto-capture every 1.0s up to 50 images)
  python capture_dataset.py --source 0 --out datasets/raw_captures --interval 1.0 --count 50

  # Headless auto-capture (no OpenCV GUI window)
  python capture_dataset.py --source http://192.168.4.1:81/stream --out datasets/raw_captures --interval 1.5 --count 40 --headless
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np


def parse_source(source: str) -> Union[int, str]:
    cleaned = str(source).strip()
    if not cleaned:
        raise ValueError("Video source must not be empty")
    if cleaned.isdigit():
        return int(cleaned)
    return cleaned


def sanitize_prefix(prefix: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in prefix.strip())
    return cleaned or "frame"


def next_image_path(out_dir: Path, prefix: str, index: int) -> Path:
    safe_prefix = sanitize_prefix(prefix)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = out_dir / f"{safe_prefix}_{stamp}_{index:04d}.jpg"
    suffix = 1
    while candidate.exists():
        candidate = out_dir / f"{safe_prefix}_{stamp}_{index:04d}_{suffix}.jpg"
        suffix += 1
    return candidate


def save_capture_frame(
    frame_bgr: np.ndarray,
    out_dir: Path,
    prefix: str,
    index: int,
    quality: int = 92,
    resize: Optional[Tuple[int, int]] = None,
) -> Path:
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Cannot save an empty frame")

    out_dir.mkdir(parents=True, exist_ok=True)
    to_save = frame_bgr
    if resize is not None:
        w, h = resize
        if w > 0 and h > 0 and (frame_bgr.shape[1] != w or frame_bgr.shape[0] != h):
            to_save = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)

    q = int(np.clip(quality, 50, 100))
    path = next_image_path(out_dir, prefix, index)
    ok = cv2.imwrite(str(path), to_save, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise OSError(f"Failed to write image to {path}")
    return path


def open_capture(source: Union[int, str], width: int, height: int) -> cv2.VideoCapture:
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
        if width > 0 and height > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    else:
        cap = cv2.VideoCapture(source)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Capture training images from ESP32-CAM or webcam for YOLOv8n transfer learning"
    )
    p.add_argument(
        "--source",
        default="http://192.168.4.1:81/stream",
        help="ESP32-CAM MJPEG URL or webcam index (e.g. 0)",
    )
    p.add_argument(
        "--out",
        default="datasets/raw_captures",
        help="Directory where captured .jpg frames will be saved",
    )
    p.add_argument("--prefix", default="esp32", help="Filename prefix (e.g. chair, bottle, hallway)")
    p.add_argument("--width", type=int, default=0, help="Optional resize width (0 = keep native camera width)")
    p.add_argument("--height", type=int, default=0, help="Optional resize height (0 = keep native camera height)")
    p.add_argument(
        "--interval",
        type=float,
        default=0.0,
        help="Auto-capture interval in seconds (0 = manual capture via SPACE key)",
    )
    p.add_argument(
        "--count",
        type=int,
        default=0,
        help="Stop automatically after saving N frames (0 = unlimited until Q/Ctrl+C)",
    )
    p.add_argument("--quality", type=int, default=92, help="JPEG quality 50-100 (default: 92)")
    p.add_argument("--headless", action="store_true", help="Run without OpenCV preview window (requires --interval > 0)")
    p.add_argument(
        "--connect-timeout",
        type=float,
        default=10.0,
        help="Seconds to wait for the first frame before failing (default: 10.0)",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if args.interval < 0:
        print("[Capture] Error: --interval must be >= 0", file=sys.stderr)
        return 2
    if args.count < 0:
        print("[Capture] Error: --count must be >= 0", file=sys.stderr)
        return 2
    if args.headless and args.interval <= 0:
        print("[Capture] Error: --headless mode requires --interval > 0 (e.g. --interval 1.0)", file=sys.stderr)
        return 2
    if args.width < 0 or args.height < 0:
        print("[Capture] Error: --width and --height must be >= 0", file=sys.stderr)
        return 2
    if (args.width > 0) != (args.height > 0):
        print("[Capture] Error: specify both --width and --height, or leave both 0", file=sys.stderr)
        return 2

    resize = (args.width, args.height) if (args.width > 0 and args.height > 0) else None
    out_dir = Path(args.out)
    try:
        parsed_source = parse_source(args.source)
    except ValueError as exc:
        print(f"[Capture] Error: {exc}", file=sys.stderr)
        return 2

    print(f"[Capture] Connecting to {args.source} ...")
    cap = open_capture(parsed_source, args.width, args.height)
    if not cap.isOpened():
        print(f"[Capture] Failed to open video source: {args.source}", file=sys.stderr)
        return 1

    saved_files: List[str] = []
    auto_enabled = args.interval > 0
    interval_sec = args.interval if args.interval > 0 else 1.0
    last_save_ts = 0.0
    first_frame_deadline = time.perf_counter() + max(1.0, args.connect_timeout)
    got_first_frame = False
    consecutive_read_failures = 0
    native_size: Optional[Tuple[int, int]] = None

    if not args.headless:
        print("[Capture] Controls: [SPACE] Save frame | [A] Toggle auto-capture | [Q / ESC] Quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if not got_first_frame and time.perf_counter() > first_frame_deadline:
                    print("[Capture] Timed out waiting for frames from source.", file=sys.stderr)
                    return 1
                if not args.headless:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                if got_first_frame:
                    consecutive_read_failures += 1
                    if consecutive_read_failures >= 40:
                        print("[Capture] Stream interrupted; attempting to reconnect...", file=sys.stderr)
                        cap.release()
                        cap = open_capture(parsed_source, args.width, args.height)
                        consecutive_read_failures = 0
                time.sleep(0.05)
                continue

            consecutive_read_failures = 0

            if not got_first_frame:
                got_first_frame = True
                native_size = (frame.shape[1], frame.shape[0])
                print(f"[Capture] Stream active ({native_size[0]}x{native_size[1]}). Saving to {out_dir.resolve()}")

            now = time.perf_counter()
            should_save = False

            if auto_enabled and (now - last_save_ts >= interval_sec):
                should_save = True

            if not args.headless:
                preview = frame.copy()
                status_txt = (
                    f"Saved: {len(saved_files)}"
                    + (f"/{args.count}" if args.count > 0 else "")
                    + f" | Auto: {'ON' if auto_enabled else 'OFF'} ({interval_sec:.1f}s)"
                )
                cv2.rectangle(preview, (0, 0), (preview.shape[1], 28), (15, 23, 42), -1)
                cv2.putText(
                    preview,
                    status_txt,
                    (8, 19),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (120, 235, 140) if auto_enabled else (230, 235, 245),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow("ESP32-CAM Dataset Capture (SPACE=Save, A=Auto, Q=Quit)", preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    should_save = True
                elif key == ord("a"):
                    auto_enabled = not auto_enabled
                    print(f"[Capture] Auto-capture {'ENABLED' if auto_enabled else 'DISABLED'} ({interval_sec:.1f}s)")

            if should_save:
                saved_path = save_capture_frame(
                    frame_bgr=frame,
                    out_dir=out_dir,
                    prefix=args.prefix,
                    index=len(saved_files) + 1,
                    quality=args.quality,
                    resize=resize,
                )
                saved_files.append(saved_path.name)
                last_save_ts = now
                print(f"[Capture] Saved ({len(saved_files)}): {saved_path}")

                if args.count > 0 and len(saved_files) >= args.count:
                    print(f"[Capture] Reached target count ({args.count}).")
                    break
    except KeyboardInterrupt:
        print("\n[Capture] Stopped by user.")
    finally:
        cap.release()
        if not args.headless:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    if saved_files:
        manifest_path = out_dir / "capture_session_log.json"
        session_entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source": args.source,
            "prefix": sanitize_prefix(args.prefix),
            "native_resolution": list(native_size) if native_size else None,
            "saved_resolution": list(resize) if resize else (list(native_size) if native_size else None),
            "count": len(saved_files),
            "files": saved_files,
        }
        existing: List[dict] = []
        if manifest_path.exists():
            try:
                loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    existing = loaded
            except json.JSONDecodeError:
                existing = []
        existing.append(session_entry)
        manifest_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"[Capture] Done! Saved {len(saved_files)} images. Session log: {manifest_path}")
        print("[Capture] Next step: upload these images to Roboflow (or LabelImg/CVAT) to draw bounding boxes,")
        print("          export in 'YOLOv8' format, and train with training/YOLOv8n_Transfer_Learning_Colab.ipynb.")
    else:
        print("[Capture] Done! No frames were saved.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
